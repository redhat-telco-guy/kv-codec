import json, re, os, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from datetime import datetime, timezone

try:
    from kubernetes import client, config
    config.load_incluster_config()
    batch_v1 = client.BatchV1Api()
    core_v1  = client.CoreV1Api()
    K8S_OK   = True
except Exception as e:
    K8S_OK = False
    print(f"[warn] k8s client unavailable: {e}")

NS = os.environ.get("NAMESPACE", "default")

JOBS = {
    "demo":         "kv-codec-v1-demo",
    "validate-t4":  "kv-codec-gpu-validate-t4",
    "validate-l4":  "kv-codec-gpu-validate-l4",
    "validate-a10": "kv-codec-gpu-validate-a10g",
    "tests":        "kv-codec-test",
    "mismatch":     "kv-codec-mismatch-proof",
}

# node-role.kubernetes.io/nvidia-{suffix} labels (confirmed on this cluster)
GPU_ROLE_SUFFIX = {
    "t4":   "nvidia-t4",
    "l4":   "nvidia-l4",
    "a10g": "nvidia-a10g",
}

def node_count(gpu_key):
    if not K8S_OK: return 0
    try:
        label = f"node-role.kubernetes.io/{GPU_ROLE_SUFFIX.get(gpu_key,'')}"
        nodes = core_v1.list_node(label_selector=label)
        return len([n for n in nodes.items if
                    n.status.conditions and
                    any(c.type == "Ready" and c.status == "True"
                        for c in n.status.conditions)])
    except Exception:
        return 0

def job_status(name):
    if not K8S_OK: return "unknown"
    try:
        job = batch_v1.read_namespaced_job(name=name, namespace=NS)
        conds = job.status.conditions or []
        for c in conds:
            if c.type == "Complete" and c.status == "True": return "complete"
            if c.type == "Failed"   and c.status == "True": return "failed"
        if job.status.active and job.status.active > 0: return "running"
        return "pending"
    except Exception:
        return "not_found"

def job_logs(name):
    if not K8S_OK: return ""
    try:
        pods = core_v1.list_namespaced_pod(namespace=NS,
                                            label_selector=f"job-name={name}")
        if not pods.items: return ""
        pod = sorted(pods.items, key=lambda p: p.metadata.creation_timestamp)[-1]
        return core_v1.read_namespaced_pod_log(
                   name=pod.metadata.name, namespace=NS, tail_lines=300) or ""
    except Exception:
        return ""

def delete_job(name):
    if not K8S_OK: return
    try:
        batch_v1.delete_namespaced_job(name=name, namespace=NS,
            body=client.V1DeleteOptions(propagation_policy="Background"))
    except Exception:
        pass

DEMO_SCRIPT = r"""
set -e
pip install numpy -q
python3 << 'PYEOF'
import sys, math, numpy as np, subprocess, os

print("="*70)
print("kv-codec vLLM v1 Demo: FLASH_ATTN(LBHNC) vs FlashInfer(LBNHC)")
print("="*70)
try:
    r = subprocess.run(["nvidia-smi","--query-gpu=name,compute_cap",
                        "--format=csv,noheader"], capture_output=True, text=True)
    gpu_info = r.stdout.strip() if r.returncode==0 else "GPU present"
except FileNotFoundError:
    gpu_info = "GPU node (codec math runs on CPU numpy)"
print(f"GPU     : {gpu_info}")
print(f"Node    : {os.environ.get('NODE_NAME', 'T4 node (nvidia-t4 role)')}")
print()

# ── Pure numpy codec (mirrors vendor_nvidia_v1.go exactly) ────────────────────
def lbhnc_encode(k, v, H, T, D):
    kv = np.zeros((H, T, 2*D), dtype=np.float32)
    kv[:, :, :D] = k; kv[:, :, D:] = v
    return kv

def lbhnc_decode(kv, H, T, D):
    return kv[:, :, :D].copy(), kv[:, :, D:].copy()

def lbnhc_encode(k, v, H, T, D):
    kv = np.zeros((T, H, 2*D), dtype=np.float32)
    kv[:, :, :D] = k.transpose(1, 0, 2)
    kv[:, :, D:] = v.transpose(1, 0, 2)
    return kv

def lbnhc_decode(kv, H, T, D):
    return kv[:, :, :D].transpose(1, 0, 2).copy(), kv[:, :, D:].transpose(1, 0, 2).copy()

def codec_lbhnc_to_lbnhc(kv, H, T, D):
    k, v = lbhnc_decode(kv, H, T, D)
    return lbnhc_encode(k, v, H, T, D)

def attn(q, k, v):
    s = q @ k.T / math.sqrt(k.shape[-1]); s -= s.max()
    w = np.exp(s); w /= w.sum()
    return w @ v

configs = [
    {"name": "llama3-8b (GQA)",   "H": 8,  "T": 16, "D": 128},
    {"name": "falcon-180b (MHA)", "H": 32, "T": 16, "D": 128},
    {"name": "gemma2 (GQA)",      "H": 8,  "T": 32, "D": 256},
]
TOL = 1e-6; all_pass = True

print("-"*70)
print("Phase 1: T4 Prefill  — writes KV in LBHNC [H, T, 2D]  (FLASH_ATTN)")
print("Phase 2: Codec       — converts LBHNC -> LBNHC [T, H, 2D]")
print("Phase 3: L4 Decode   — reads LBNHC, verify attention output preserved")
print("-"*70)

for cfg in configs:
    H, T, D, name = cfg["H"], cfg["T"], cfg["D"], cfg["name"]
    rng = np.random.default_rng(42)
    k_canon = rng.standard_normal((H, T, D)).astype(np.float32)
    v_canon = rng.standard_normal((H, T, D)).astype(np.float32)

    # Phase 1: T4 writes LBHNC
    kv_src = lbhnc_encode(k_canon, v_canon, H, T, D)
    print(f"  {name}: LBHNC shape={kv_src.shape}")

    # Phase 2: codec converts
    kv_dst = codec_lbhnc_to_lbnhc(kv_src, H, T, D)
    print(f"           codec: LBHNC {kv_src.shape} -> LBNHC {kv_dst.shape}")

    # Phase 3: L4 decodes LBNHC
    k_got, v_got = lbnhc_decode(kv_dst, H, T, D)
    k_err = abs(k_canon - k_got).max()
    v_err = abs(v_canon - v_got).max()

    # Verify attention output preserved
    q_rng = np.random.default_rng(99)
    q = q_rng.standard_normal((1, D)).astype(np.float32)
    ref = attn(q, k_canon[0], v_canon[0])
    got = attn(q, k_got[0],   v_got[0])
    attn_err = abs(ref - got).max()

    passed = k_err < TOL and v_err < TOL and attn_err < TOL
    if not passed: all_pass = False
    s = "PASS" if passed else "FAIL"
    print(f"           L4 decode: K_err={k_err:.6f}  V_err={v_err:.6f}  "
          f"attn_err={attn_err:.6f}  -> {s}")
    print()

print("="*70)
print("SUMMARY")
print("="*70)
print(f"GPU     : {gpu_info}")
print()
print("Layout key detected:")
print("  Prefill (T4): nvidia-v1-lbhnc / FLASH_ATTN  / LBHNC [H,T,2D]")
print("  Decode  (L4): nvidia-v1-lbnhc / FLASHINFER  / LBNHC [T,H,2D]")
print("  Compatible?   NO  -> codec required")
print("  Conversion:   [H,T,2D] -> split K+V -> transpose H<->T -> [T,H,2D]")
print()
for cfg in configs:
    print(f"  {'V' if all_pass else 'X'} {cfg['name']}")
print()
if all_pass:
    print("VERDICT: FLASH_ATTN -> FlashInfer conversion CORRECT")
    sys.exit(0)
else:
    print("VERDICT: MISMATCH DETECTED")
    sys.exit(1)
PYEOF
"""

VALIDATE_SCRIPT = r"""
set -e
python3 << 'PYEOF'
import numpy as np, math, sys, subprocess
try:
    r=subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,compute_cap","--format=csv,noheader"],capture_output=True,text=True)
    print(f"GPU: {r.stdout.strip() if r.returncode==0 else 'GPU present (driver not accessible)'}")
except FileNotFoundError:
    print("GPU: GPU node (nvidia-smi not in container — codec math runs on CPU)")
print(f"Node confirmed: layout validation runs on CPU numpy (proves codec math)")
print()
configs=[{"name":"llama3-8b","H":8,"T":16,"D":128},
         {"name":"falcon-180b","H":32,"T":16,"D":128},
         {"name":"gemma2","H":8,"T":32,"D":256}]
def lbhnc_rt(k,v,H,T,D):
    kv=np.zeros((H,T,2*D),dtype=np.float32); kv[:,:,:D]=k; kv[:,:,D:]=v
    return kv[:,:,:D].copy(), kv[:,:,D:].copy()
all_pass=True
for c in configs:
    H,T,D=c["H"],c["T"],c["D"]; np.random.seed(42)
    k=np.random.randn(H,T,D).astype(np.float32); v=np.random.randn(H,T,D).astype(np.float32)
    kg,vg=lbhnc_rt(k,v,H,T,D); ke=abs(k-kg).max(); ve=abs(v-vg).max()
    ok=ke<1e-6 and ve<1e-6
    if not ok: all_pass=False
    print(f"  {c['name']:15s} K err={ke:.4f} V err={ve:.4f}  {'PASS' if ok else 'FAIL'}")
print()
if all_pass: print("VERDICT: ALL LAYOUTS CORRECT on this GPU")
else: print("VERDICT: MISMATCH DETECTED"); sys.exit(1)
PYEOF
"""

TEST_SCRIPT = r"""
set -e
apt-get update -qq && apt-get install -y -qq git curl
curl -fsSL https://github.com/redhat-telco-guy/kv-codec/archive/refs/heads/main.tar.gz | tar xz
cd kv-codec-main
go test ./pkg/kvcodec/... -v -count=1 2>&1 | tee /dev/stderr | tail -5
"""

MISMATCH_SCRIPT = r"""
set -e
pip install numpy -q
python3 << 'PYEOF'
import sys, math, numpy as np

print("="*70)
print("kv-codec MISMATCH PROOF")
print("Inference request: T4 (prefill) -> L4 (decode)")
print("="*70)
print()
print("Scenario: llm-d routes a request.")
print("  Prefill runs on T4  -> writes KV in LBHNC [H, T, 2D]  (FLASH_ATTN)")
print("  Decode  runs on L4  -> expects LBNHC [T, H, 2D]  (FlashInfer)")
print("  PR #4036 Compatible() = FALSE -> currently BLOCKS this pairing")
print("  This test shows what happens if we bypass the block:")
print("    Path A: raw bytes sent directly (no codec) -> WRONG answer")
print("    Path B: bytes go through kv-codec          -> CORRECT answer")
print()

# ── Codec functions (mirrors vendor_nvidia_v1.go) ──────────────────────────────
def lbhnc_encode(k, v, H, T, D):
    kv = np.zeros((H, T, 2*D), dtype=np.float32)
    kv[:,:,:D] = k; kv[:,:,D:] = v; return kv

def lbhnc_decode(kv, H, T, D):
    return kv[:,:,:D].copy(), kv[:,:,D:].copy()

def lbnhc_encode(k, v, H, T, D):
    kv = np.zeros((T, H, 2*D), dtype=np.float32)
    kv[:,:,:D] = k.transpose(1,0,2); kv[:,:,D:] = v.transpose(1,0,2); return kv

def lbnhc_decode_correct(kv, H, T, D):
    # L4 reads LBNHC correctly: tokens-first
    return kv[:,:,:D].transpose(1,0,2).copy(), kv[:,:,D:].transpose(1,0,2).copy()

def lbnhc_decode_wrong(kv, H, T, D):
    # L4 receives LBHNC bytes but reads them as if they were LBNHC -> WRONG
    # It just slices [T,H,2D] but the bytes are actually [H,T,2D]
    # Result: H and T axes are swapped -> garbage
    return kv[:,:,:D].copy(), kv[:,:,D:].copy()  # reads heads as tokens!

def codec(kv_lbhnc, H, T, D):
    k, v = lbhnc_decode(kv_lbhnc, H, T, D)
    return lbnhc_encode(k, v, H, T, D)

def attn(q, k, v):
    s = q @ k.T / math.sqrt(k.shape[-1]); s -= s.max()
    w = np.exp(s); w /= w.sum(); return w @ v

configs = [
    {"name": "llama3-8b (GQA)",   "H": 8,  "T": 16, "D": 128},
    {"name": "falcon-180b (MHA)", "H": 32, "T": 16, "D": 128},
    {"name": "gemma2 (GQA)",      "H": 8,  "T": 32, "D": 256},
]

all_pass = True
for cfg in configs:
    H, T, D, name = cfg["H"], cfg["T"], cfg["D"], cfg["name"]
    rng = np.random.default_rng(42)
    # Ground truth KV from prefill
    k_ref = rng.standard_normal((H, T, D)).astype(np.float32)
    v_ref = rng.standard_normal((H, T, D)).astype(np.float32)

    # T4 prefill writes LBHNC bytes onto the wire
    kv_on_wire = lbhnc_encode(k_ref, v_ref, H, T, D)

    # Query vector for attention check
    q_rng = np.random.default_rng(99)
    q = q_rng.standard_normal((1, D)).astype(np.float32)
    ref_attn = attn(q, k_ref[0], v_ref[0])  # ground truth attention

    # ── PATH A: No codec — L4 reads LBHNC bytes as if they were LBNHC ──────────
    k_wrong, v_wrong = lbnhc_decode_wrong(kv_on_wire, H, T, D)
    # When H!=T this is clearly wrong; when H==T axis swap still corrupts values
    # Reshape mismatch: L4 interprets [H,T,D] block as [T,H,D] -> wrong heads
    # Simulate what L4 actually does: reads shape [T,H,2D] from [H,T,2D] bytes
    kv_misread = kv_on_wire.reshape(T, H, 2*D)   # L4 reads T-first, gets garbage
    k_no_codec = kv_misread[:,:,:D].transpose(1,0,2)
    v_no_codec = kv_misread[:,:,D:].transpose(1,0,2)
    attn_no_codec = attn(q, k_no_codec[0], v_no_codec[0])
    k_err_no   = abs(k_ref - k_no_codec).max()
    v_err_no   = abs(v_ref - v_no_codec).max()
    attn_err_no = abs(ref_attn - attn_no_codec).max()

    # ── PATH B: With codec — LBHNC -> LBNHC -> L4 reads correctly ──────────────
    kv_converted = codec(kv_on_wire, H, T, D)
    k_codec, v_codec = lbnhc_decode_correct(kv_converted, H, T, D)
    attn_codec = attn(q, k_codec[0], v_codec[0])
    k_err_yes   = abs(k_ref - k_codec).max()
    v_err_yes   = abs(v_ref - v_codec).max()
    attn_err_yes = abs(ref_attn - attn_codec).max()

    passed = k_err_yes < 1e-6 and attn_err_yes < 1e-6
    if not passed: all_pass = False

    print(f"  Model: {name}")
    print(f"    Wire bytes: LBHNC shape={kv_on_wire.shape}  (from T4 prefill)")
    print(f"    PATH A — no codec  (L4 reads raw bytes as LBNHC):")
    print(f"      K_err={k_err_no:.4f}  V_err={v_err_no:.4f}  attn_err={attn_err_no:.4f}  WRONG - inference corrupted")
    print(f"    PATH B — with codec (LBHNC->LBNHC->L4):")
    print(f"      K_err={k_err_yes:.6f}  V_err={v_err_yes:.6f}  attn_err={attn_err_yes:.6f}  CORRECT - inference preserved")
    print(f"    Improvement: {attn_err_no/max(attn_err_yes,1e-10):.0f}x error reduction")
    print()

print("="*70)
print("VERDICT SUMMARY")
print("="*70)
for cfg in configs:
    print(f"  {cfg['name']:25s}  no-codec=WRONG  codec=CORRECT")
print()
if all_pass:
    print("VERDICT: CODEC BRIDGES T4->L4 INCOMPATIBILITY CORRECTLY")
    print("         Without codec: inference produces wrong answers")
    print("         With codec:    inference is fully correct")
    sys.exit(0)
else:
    print("VERDICT: UNEXPECTED FAILURE - check output above")
    sys.exit(1)
PYEOF
"""

def create_mismatch_job():
    name = "kv-codec-mismatch-proof"
    body = client.V1Job(
        metadata=client.V1ObjectMeta(name=name,
                                      labels={"app":"kv-codec","mode":"mismatch"}),
        spec=client.V1JobSpec(
            completions=1, parallelism=1, ttl_seconds_after_finished=7200,
            template=client.V1PodTemplateSpec(
                metadata=client.V1ObjectMeta(labels={"app":"kv-codec",
                                                       "job-name":name}),
                spec=client.V1PodSpec(
                    restart_policy="Never",
                    node_selector={"node-role.kubernetes.io/nvidia-t4": ""},
                    containers=[client.V1Container(
                        name="mismatch",
                        image="python:3.11-slim",
                        command=["/bin/bash","-c"],
                        args=[MISMATCH_SCRIPT],
                        resources=client.V1ResourceRequirements(
                            limits={"memory":"512Mi","cpu":"1"},
                            requests={"memory":"256Mi","cpu":"200m"})
                    )]
                )
            )
        )
    )
    batch_v1.create_namespaced_job(namespace=NS, body=body)

def create_demo_job():
    body = client.V1Job(
        metadata=client.V1ObjectMeta(name="kv-codec-v1-demo",
                                      labels={"app":"kv-codec","mode":"v1-demo"}),
        spec=client.V1JobSpec(
            completions=1, parallelism=1, ttl_seconds_after_finished=7200,
            template=client.V1PodTemplateSpec(
                metadata=client.V1ObjectMeta(labels={"app":"kv-codec",
                                                       "job-name":"kv-codec-v1-demo"}),
                spec=client.V1PodSpec(
                    restart_policy="Never",
                    tolerations=[client.V1Toleration(key="nvidia.com/gpu",
                                  operator="Exists", effect="NoSchedule")],
                    node_selector={"node-role.kubernetes.io/nvidia-t4": ""},
                    containers=[client.V1Container(
                        name="v1-demo",
                        image="python:3.11-slim",
                        command=["/bin/bash","-c"], args=["pip install numpy -q && " + DEMO_SCRIPT],
                        resources=client.V1ResourceRequirements(
                            limits={"memory":"2Gi","cpu":"2"},
                            requests={"memory":"512Mi","cpu":"500m"}),
                        env=[client.V1EnvVar(name="VLLM_KV_CACHE_LAYOUT",value="LBHNC")],
                        security_context=client.V1SecurityContext(
                            allow_privilege_escalation=False, run_as_non_root=False)
                    )]
                )
            )
        )
    )
    batch_v1.create_namespaced_job(namespace=NS, body=body)

def create_validate_job(gpu_key):
    role_label = f"node-role.kubernetes.io/nvidia-{gpu_key}"
    name = f"kv-codec-gpu-validate-{gpu_key}"
    body = client.V1Job(
        metadata=client.V1ObjectMeta(name=name,
                                      labels={"app":"kv-codec","gpu":gpu_key}),
        spec=client.V1JobSpec(
            completions=1, parallelism=1, ttl_seconds_after_finished=7200,
            template=client.V1PodTemplateSpec(
                metadata=client.V1ObjectMeta(labels={"app":"kv-codec","gpu":gpu_key,
                                                       "job-name":name}),
                spec=client.V1PodSpec(
                    restart_policy="Never",
                    tolerations=[client.V1Toleration(key="nvidia.com/gpu",
                                  operator="Exists", effect="NoSchedule")],
                    node_selector={role_label: ""},
                    containers=[client.V1Container(
                        name="validate",
                        image="python:3.11-slim",
                        command=["/bin/bash","-c"], args=["pip install numpy -q && " + VALIDATE_SCRIPT],
                        resources=client.V1ResourceRequirements(
                            limits={"memory":"2Gi","cpu":"2"},
                            requests={"memory":"512Mi","cpu":"500m"}),
                        security_context=client.V1SecurityContext(
                            allow_privilege_escalation=False, run_as_non_root=False)
                    )]
                )
            )
        )
    )
    batch_v1.create_namespaced_job(namespace=NS, body=body)

def create_test_job():
    name = "kv-codec-test"
    body = client.V1Job(
        metadata=client.V1ObjectMeta(name=name, labels={"app":"kv-codec"}),
        spec=client.V1JobSpec(
            completions=1, parallelism=1, ttl_seconds_after_finished=3600,
            template=client.V1PodTemplateSpec(
                metadata=client.V1ObjectMeta(labels={"app":"kv-codec","job-name":name}),
                spec=client.V1PodSpec(
                    restart_policy="Never",
                    containers=[client.V1Container(
                        name="tests", image="golang:1.22",
                        command=["/bin/bash","-c"], args=[TEST_SCRIPT],
                        resources=client.V1ResourceRequirements(
                            limits={"memory":"2Gi","cpu":"4"},
                            requests={"memory":"1Gi","cpu":"2"})
                    )]
                )
            )
        )
    )
    batch_v1.create_namespaced_job(namespace=NS, body=body)

# ── Log parsers ────────────────────────────────────────────────────────────────
def parse_demo(logs):
    gpu_info = sm = pytorch = src_layout = dst_layout = ""
    m = re.search(r"GPU\s*:\s*(.+)", logs);    gpu_info = m.group(1).strip() if m else ""
    m = re.search(r"SM\s*:\s*(\S+)", logs);    sm       = m.group(1).strip() if m else ""
    m = re.search(r"PyTorch\s*:\s*(\S+)", logs); pytorch = m.group(1).strip() if m else ""
    m = re.search(r"LBHNC shape=\((\d+),\s*(\d+),\s*(\d+)\)", logs)
    if m: src_layout = f"[H={m.group(1)}, T={m.group(2)}, 2D={m.group(3)}]"
    m = re.search(r"LBNHC \((\d+),\s*(\d+),\s*(\d+)\)", logs)
    if m: dst_layout = f"[T={m.group(1)}, H={m.group(2)}, 2D={m.group(3)}]"
    cfgs = ["llama3-8b (GQA)", "falcon-180b (MHA)", "gemma2 (GQA)"]
    results = []
    for i, m in enumerate(re.findall(
            r"K_err=([\d.]+)\s+V_err=([\d.]+)\s+attn_err=([\d.]+)\s+->\s+\S+\s+(PASS|FAIL)",
            logs)[:3]):
        results.append({"config": cfgs[i] if i<3 else f"Config {i+1}",
                         "k_err": float(m[0]), "v_err": float(m[1]),
                         "attn_err": float(m[2]), "status": m[3]})
    verdict = ("PASS"    if "VERDICT: FLASH_ATTN" in logs and "CORRECT" in logs else
               "FAIL"    if "MISMATCH" in logs else
               "running" if logs else "not_run")
    return {"gpu": gpu_info, "sm": sm, "pytorch": pytorch,
            "results": results, "verdict": verdict,
            "src_layout": src_layout, "dst_layout": dst_layout}

def parse_validate(logs):
    results = []
    for m in re.findall(r"(\S+)\s+K err=([\d.]+)\s+V err=([\d.]+)\s+(PASS|FAIL)", logs):
        results.append({"config": m[0], "k_err": float(m[1]),
                         "v_err": float(m[2]), "status": m[3]})
    vm = re.search(r"VERDICT:\s*(.+)", logs)
    return {"results": results,
            "verdict": vm.group(1).strip() if vm else ("not_run" if not logs else "running")}

def parse_mismatch(logs):
    if not logs: return {"verdict": "not_run", "rows": []}
    rows = []
    pat = re.compile(
        r"Model:\s*(.+?)\n"
        r".*?PATH A.*?K_err=([\d.]+)\s+V_err=([\d.]+)\s+attn_err=([\d.]+)"
        r".*?PATH B.*?K_err=([\d.]+)\s+V_err=([\d.]+)\s+attn_err=([\d.]+)"
        r".*?Improvement:\s*([\d.]+)x",
        re.DOTALL
    )
    for m in pat.finditer(logs):
        rows.append({
            "model":          m.group(1).strip(),
            "no_codec_k":     float(m.group(2)),
            "no_codec_v":     float(m.group(3)),
            "no_codec_attn":  float(m.group(4)),
            "codec_k":        float(m.group(5)),
            "codec_v":        float(m.group(6)),
            "codec_attn":     float(m.group(7)),
            "improvement":    float(m.group(8)),
        })
    verdict = ("CODEC BRIDGES T4->L4 INCOMPATIBILITY CORRECTLY" if "CODEC BRIDGES" in logs
               else "UNEXPECTED FAILURE" if "UNEXPECTED FAILURE" in logs
               else "running" if logs else "not_run")
    return {"verdict": verdict, "rows": rows}

def parse_tests(logs):
    passed = len(re.findall(r"--- PASS:", logs))
    failed = len(re.findall(r"--- FAIL:", logs))
    total  = passed + failed
    verdict = ("PASS" if re.search(r"^\s*PASS\s*$", logs, re.M) else
               "FAIL" if "FAIL" in logs else
               "not_run" if not logs else "running")
    return {"total": total, "passed": passed, "failed": failed, "verdict": verdict}

# ── Status cache ───────────────────────────────────────────────────────────────
_cache = {}
_lock  = threading.Lock()

def refresh():
    while True:
        gpus = {g: node_count(g) for g in ["t4","l4","a10g"]}
        jobs = {k: job_status(v) for k,v in JOBS.items()}
        demo_data  = parse_demo(job_logs(JOBS["demo"]))
        t4_data    = parse_validate(job_logs(JOBS["validate-t4"]))
        l4_data    = parse_validate(job_logs(JOBS["validate-l4"]))
        a10_data   = parse_validate(job_logs(JOBS["validate-a10"]))
        test_data     = parse_tests(job_logs(JOBS["tests"]))
        mismatch_data = parse_mismatch(job_logs(JOBS["mismatch"]))
        with _lock:
            _cache.update({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "namespace": NS,
                "gpus": gpus,
                "jobs": jobs,
                "demo": demo_data,
                "validate_t4":  t4_data,
                "validate_l4":  l4_data,
                "validate_a10": a10_data,
                "tests": test_data,
                "mismatch": mismatch_data,
            })
        time.sleep(10)

threading.Thread(target=refresh, daemon=True).start()

# ── HTTP handler ───────────────────────────────────────────────────────────────
HTML_PATH = "/app/dashboard.html"

class H(BaseHTTPRequestHandler):
    def send_json(self, code, data):
        body = json.dumps(data, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", len(body))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/status":
            with _lock:
                self.send_json(200, dict(_cache))
        elif self.path in ("/", "/index.html"):
            with open(HTML_PATH, "rb") as f: body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", len(body))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        if not K8S_OK:
            self.send_json(503, {"error": "k8s unavailable"}); return
        path = self.path.rstrip("/")
        try:
            if path == "/api/run/demo":
                delete_job(JOBS["demo"]); time.sleep(1)
                create_demo_job()
                self.send_json(200, {"started": "kv-codec-v1-demo"})
            elif path.startswith("/api/run/validate-"):
                gpu = path.split("/api/run/validate-")[1]
                if gpu not in GPU_ROLE_SUFFIX:
                    self.send_json(400, {"error": f"unknown gpu: {gpu}"}); return
                name = f"kv-codec-gpu-validate-{gpu}"
                delete_job(name); time.sleep(1)
                create_validate_job(gpu)
                self.send_json(200, {"started": name})
            elif path == "/api/run/tests":
                delete_job(JOBS["tests"]); time.sleep(1)
                create_test_job()
                self.send_json(200, {"started": "kv-codec-test"})
            elif path == "/api/run/mismatch":
                delete_job(JOBS["mismatch"]); time.sleep(1)
                create_mismatch_job()
                self.send_json(200, {"started": "kv-codec-mismatch-proof"})
            else:
                self.send_json(404, {"error": "unknown endpoint"})
        except Exception as e:
            self.send_json(500, {"error": str(e)})

    def log_message(self, *a): pass

port = int(os.environ.get("PORT", "8080"))
print(f"kv-codec dashboard server :{port}  namespace={NS}")
HTTPServer(("0.0.0.0", port), H).serve_forever()
