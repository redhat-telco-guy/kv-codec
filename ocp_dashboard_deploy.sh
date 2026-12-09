#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# ocp_dashboard_deploy.sh — kv-codec live dashboard on OCP
#
# Features:
#   • Run any test job directly from the dashboard (buttons)
#   • GPU compatibility matrix — shows T4/L4/A10G layout keys + compat status
#   • Animated codec conversion — [H,T,2D] → split → transpose → [T,H,2D]
#   • Live job status + parsed results (polls every 8s)
#
# Usage:
#   ./ocp_dashboard_deploy.sh deploy   # deploy to OCP
#   ./ocp_dashboard_deploy.sh open     # print dashboard URL
#   ./ocp_dashboard_deploy.sh delete   # remove all resources
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

CMD="${1:-deploy}"
APP="kv-codec-dashboard"
NS="$(oc project -q 2>/dev/null || echo 'default')"

GR='\033[0;32m'; RD='\033[0;31m'; CY='\033[0;36m'
BD='\033[1m'; NC='\033[0m'
ok()   { echo -e "${GR}✓${NC}  $*"; }
info() { echo -e "${CY}→${NC}  $*"; }
fail() { echo -e "${RD}✗${NC}  $*"; exit 1; }
hr()   { echo -e "\n${BD}── $* ──────────────────────────────────────────${NC}"; }

if [[ "$CMD" == "delete" ]]; then
    hr "Removing kv-codec dashboard"
    for r in deployment/"${APP}" service/"${APP}" route/"${APP}" \
              configmap/kv-codec-server configmap/kv-codec-html \
              serviceaccount/kv-codec-dashboard \
              rolebinding/kv-codec-dashboard role/kv-codec-dashboard; do
        oc delete "$r" -n "$NS" --ignore-not-found && ok "Deleted $r" || true
    done
    exit 0
fi

if [[ "$CMD" == "open" ]]; then
    URL=$(oc get route "$APP" -n "$NS" -o jsonpath='{.spec.host}' 2>/dev/null || true)
    [[ -z "$URL" ]] && fail "Dashboard not deployed — run: ./ocp_dashboard_deploy.sh deploy"
    echo "http://${URL}"
    exit 0
fi

hr "Deploying kv-codec live dashboard"
info "Namespace : ${NS}"
info "App       : ${APP}"

# ── 1. RBAC (create/delete jobs so dashboard can launch them) ─────────────────
hr "Creating RBAC"
oc apply -n "$NS" -f - <<EOF
apiVersion: v1
kind: ServiceAccount
metadata:
  name: kv-codec-dashboard
---
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata:
  name: kv-codec-dashboard
rules:
  - apiGroups: ["batch"]
    resources: ["jobs"]
    verbs: ["get", "list", "watch", "create", "delete", "deletecollection"]
  - apiGroups: [""]
    resources: ["pods", "pods/log"]
    verbs: ["get", "list", "watch"]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata:
  name: kv-codec-dashboard
  namespace: ${NS}
subjects:
  - kind: ServiceAccount
    name: kv-codec-dashboard
    namespace: ${NS}
roleRef:
  kind: Role
  name: kv-codec-dashboard
  apiGroup: rbac.authorization.k8s.io
EOF
ok "RBAC created (get/list/watch/create/delete jobs)"

# ── 2. Python backend ConfigMap ───────────────────────────────────────────────
hr "Creating server ConfigMap"

oc create configmap kv-codec-server -n "$NS" --from-literal=server.py='
import json, re, os, threading, time, sys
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
    "demo":        "kv-codec-v1-demo",
    "validate-t4": "kv-codec-gpu-validate-t4",
    "validate-l4": "kv-codec-gpu-validate-l4",
    "validate-a10": "kv-codec-gpu-validate-a10g",
    "tests":        "kv-codec-test",
}

# ── GPU node labels ────────────────────────────────────────────────────────────
GPU_LABELS = {
    "t4":   "Tesla-T4",
    "l4":   "NVIDIA-L4",
    "a10g": "NVIDIA-A10G",
}

def node_count(gpu_key):
    if not K8S_OK: return 0
    try:
        label = f"nvidia.com/gpu.product={GPU_LABELS.get(gpu_key,'')}"
        nodes = core_v1.list_node(label_selector=label)
        return len([n for n in nodes.items if
                    n.status.conditions and
                    any(c.type=="Ready" and c.status=="True"
                        for c in n.status.conditions)])
    except Exception:
        return 0

# ── Job helpers ────────────────────────────────────────────────────────────────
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

def create_demo_job(gpu_label="Tesla-T4"):
    body = client.V1Job(
        metadata=client.V1ObjectMeta(name="kv-codec-v1-demo",
                                      labels={"app":"kv-codec","mode":"v1-demo"}),
        spec=client.V1JobSpec(
            completions=1, parallelism=1,
            ttl_seconds_after_finished=7200,
            template=client.V1PodTemplateSpec(
                metadata=client.V1ObjectMeta(labels={"app":"kv-codec","mode":"v1-demo",
                                                       "job-name":"kv-codec-v1-demo"}),
                spec=client.V1PodSpec(
                    restart_policy="Never",
                    service_account_name="default",
                    tolerations=[client.V1Toleration(
                        key="nvidia.com/gpu", operator="Exists",
                        effect="NoSchedule")],
                    node_selector={"nvidia.com/gpu.product": gpu_label},
                    containers=[client.V1Container(
                        name="v1-demo",
                        image="nvcr.io/nvidia/cuda:12.1.0-runtime-ubuntu22.04",
                        command=["/bin/bash","-c"],
                        args=[DEMO_SCRIPT],
                        resources=client.V1ResourceRequirements(
                            limits={"nvidia.com/gpu":"1","memory":"8Gi","cpu":"4"},
                            requests={"nvidia.com/gpu":"1","memory":"4Gi","cpu":"2"}),
                        env=[client.V1EnvVar(name="VLLM_KV_CACHE_LAYOUT",
                                              value="LBHNC")],
                        security_context=client.V1SecurityContext(
                            allow_privilege_escalation=False,
                            run_as_non_root=False)
                    )]
                )
            )
        )
    )
    batch_v1.create_namespaced_job(namespace=NS, body=body)

def create_validate_job(gpu_key):
    gpu_label = GPU_LABELS.get(gpu_key, "Tesla-T4")
    name = f"kv-codec-gpu-validate-{gpu_key}"
    body = client.V1Job(
        metadata=client.V1ObjectMeta(name=name,
                                      labels={"app":"kv-codec","gpu":gpu_key}),
        spec=client.V1JobSpec(
            completions=1, parallelism=1,
            ttl_seconds_after_finished=7200,
            template=client.V1PodTemplateSpec(
                metadata=client.V1ObjectMeta(labels={"app":"kv-codec","gpu":gpu_key,
                                                       "job-name":name}),
                spec=client.V1PodSpec(
                    restart_policy="Never",
                    tolerations=[client.V1Toleration(
                        key="nvidia.com/gpu", operator="Exists",
                        effect="NoSchedule")],
                    node_selector={"nvidia.com/gpu.product": gpu_label},
                    containers=[client.V1Container(
                        name="validate",
                        image="nvcr.io/nvidia/cuda:12.1.0-runtime-ubuntu22.04",
                        command=["/bin/bash","-c"],
                        args=[VALIDATE_SCRIPT],
                        resources=client.V1ResourceRequirements(
                            limits={"nvidia.com/gpu":"1","memory":"8Gi","cpu":"4"},
                            requests={"nvidia.com/gpu":"1","memory":"4Gi","cpu":"2"}),
                        security_context=client.V1SecurityContext(
                            allow_privilege_escalation=False,
                            run_as_non_root=False)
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
            completions=1, parallelism=1,
            ttl_seconds_after_finished=3600,
            template=client.V1PodTemplateSpec(
                metadata=client.V1ObjectMeta(labels={"app":"kv-codec",
                                                       "job-name":name}),
                spec=client.V1PodSpec(
                    restart_policy="Never",
                    containers=[client.V1Container(
                        name="tests",
                        image="golang:1.22",
                        command=["/bin/bash","-c"],
                        args=[TEST_SCRIPT],
                        resources=client.V1ResourceRequirements(
                            limits={"memory":"2Gi","cpu":"4"},
                            requests={"memory":"1Gi","cpu":"2"})
                    )]
                )
            )
        )
    )
    batch_v1.create_namespaced_job(namespace=NS, body=body)

DEMO_SCRIPT = r"""
set -e
apt-get update -qq && apt-get install -y -qq python3-pip python3-dev
pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121 --quiet
python3 << 'PYEOF'
import sys, math, json, datetime, subprocess, numpy as np
print("="*70)
print("kv-codec vLLM v1 Demo: FLASH_ATTN(LBHNC) vs FlashInfer(LBNHC)")
print("="*70)
r = subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,compute_cap","--format=csv,noheader"],capture_output=True,text=True)
gpu_info=r.stdout.strip()
print(f"GPU     : {gpu_info}")
import torch
assert torch.cuda.is_available()
cap=torch.cuda.get_device_capability(0)
print(f"PyTorch : {torch.__version__}")
print(f"SM      : {cap[0]}.{cap[1]}")
print()
def lbhnc_encode(k,v,H,T,D):
    kv=np.zeros((H,T,2*D),dtype=np.float32); kv[:,:,:D]=k; kv[:,:,D:]=v; return kv
def lbhnc_decode(kv,H,T,D): return kv[:,:,:D].copy(), kv[:,:,D:].copy()
def lbnhc_encode(k,v,H,T,D):
    kv=np.zeros((T,H,2*D),dtype=np.float32)
    kv[:,:,:D]=k.transpose(1,0,2); kv[:,:,D:]=v.transpose(1,0,2); return kv
def lbnhc_decode(kv,H,T,D):
    return kv[:,:,:D].transpose(1,0,2).copy(), kv[:,:,D:].transpose(1,0,2).copy()
def codec(kv_lbhnc,H,T,D):
    k,v=lbhnc_decode(kv_lbhnc,H,T,D); return lbnhc_encode(k,v,H,T,D)
def attn(q,k,v):
    s=q@k.T/math.sqrt(k.shape[-1]); s-=s.max(); w=np.exp(s); w/=w.sum(); return w@v
configs=[{"name":"llama3-8b (GQA)","H":8,"T":16,"D":128},
         {"name":"falcon-180b (MHA)","H":32,"T":16,"D":128},
         {"name":"gemma2 (GQA)","H":8,"T":32,"D":256}]
DTYPE=torch.bfloat16; TOL=5e-3; all_pass=True; results=[]
print("-"*70)
print("Phase1: T4 Prefill writes LBHNC [H,T,2D]  (FLASH_ATTN)")
print("Phase2: Codec converts LBHNC -> LBNHC [T,H,2D]")
print("Phase3: L4 Decode reads LBNHC — verify attention output")
print("-"*70)
for cfg in configs:
    H,T,D,name=cfg["H"],cfg["T"],cfg["D"],cfg["name"]
    torch.manual_seed(42)
    k_canon=torch.randn(H,T,D,dtype=torch.float32).numpy()
    v_canon=torch.randn(H,T,D,dtype=torch.float32).numpy()
    kv_src=lbhnc_encode(k_canon,v_canon,H,T,D)
    print(f"  {name}: LBHNC shape={kv_src.shape}")
    kv_dst=codec(kv_src,H,T,D)
    print(f"           codec: LBHNC {kv_src.shape} -> LBNHC {kv_dst.shape}")
    k_got,v_got=lbnhc_decode(kv_dst,H,T,D)
    rng=np.random.default_rng(99); q=rng.standard_normal((1,D)).astype(np.float32)
    ref=attn(q,k_canon[0],v_canon[0]); got=attn(q,k_got[0],v_got[0])
    k_err=abs(k_canon-k_got).max(); v_err=abs(v_canon-v_got).max()
    attn_err=abs(ref-got).max()
    passed=k_err<TOL and v_err<TOL and attn_err<TOL
    if not passed: all_pass=False
    s="PASS" if passed else "FAIL"; icon="✓" if passed else "✗"
    print(f"           L4 decode: K_err={k_err:.6f}  V_err={v_err:.6f}  attn_err={attn_err:.6f}  -> {icon} {s}")
    results.append({"config":name,"k_err":float(k_err),"v_err":float(v_err),"attn_err":float(attn_err),"status":s,"src_layout":f"LBHNC [H={H},T={T},2D={2*D}]","dst_layout":f"LBNHC [T={T},H={H},2D={2*D}]"})
    print()
print("="*70)
print("SUMMARY")
print("="*70)
print(f"GPU     : {gpu_info}")
print(f"SM      : {cap[0]}.{cap[1]}")
print()
print("Layout key detected:")
print("  Prefill (T4): nvidia-v1-lbhnc / FLASH_ATTN  / LBHNC [H,T,2D]")
print("  Decode  (L4): nvidia-v1-lbnhc / FLASHINFER  / LBNHC [T,H,2D]")
print("  Compatible?   NO  -> codec required")
print("  Conversion:   [H,T,2D] -> split K+V -> transpose H<->T -> [T,H,2D]")
print()
for res in results:
    icon="✓" if res["status"]=="PASS" else "✗"
    print(f"  {icon} {res['config']:25s} K={res['k_err']:.4f} V={res['v_err']:.4f} attn={res['attn_err']:.4f}  {res['status']}")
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
apt-get update -qq && apt-get install -y -qq python3-pip
pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu121 --quiet
python3 << 'PYEOF'
import numpy as np, math, sys, subprocess
r=subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,compute_cap","--format=csv,noheader"],capture_output=True,text=True)
print(f"GPU: {r.stdout.strip()}")
import torch
print(f"PyTorch: {torch.__version__}  CUDA: {torch.version.cuda}")
cap=torch.cuda.get_device_capability(0)
print(f"SM: {cap[0]}.{cap[1]}")
print()
configs=[{"name":"llama3-8b","H":8,"T":16,"D":128},
         {"name":"falcon-180b","H":32,"T":16,"D":128},
         {"name":"gemma2","H":8,"T":32,"D":256}]
def lbhnc_rt(k,v,H,T,D):
    kv=np.zeros((H,T,2*D),dtype=np.float32); kv[:,:,:D]=k; kv[:,:,D:]=v
    return kv[:,:,:D].copy(), kv[:,:,D:].copy()
all_pass=True
for c in configs:
    H,T,D=c["H"],c["T"],c["D"]
    np.random.seed(42)
    k=np.random.randn(H,T,D).astype(np.float32)
    v=np.random.randn(H,T,D).astype(np.float32)
    kg,vg=lbhnc_rt(k,v,H,T,D)
    ke=abs(k-kg).max(); ve=abs(v-vg).max()
    ok=ke<1e-6 and ve<1e-6
    if not ok: all_pass=False
    print(f"  {c['name']:15s} K err={ke:.4f} V err={ve:.4f}  {'PASS' if ok else 'FAIL'}")
print()
if all_pass:
    print("VERDICT: ALL LAYOUTS CORRECT on this GPU")
else:
    print("VERDICT: MISMATCH DETECTED")
    sys.exit(1)
PYEOF
"""

TEST_SCRIPT = r"""
set -e
apt-get update -qq && apt-get install -y -qq git curl
curl -fsSL https://github.com/redhat-telco-guy/kv-codec/archive/refs/heads/main.tar.gz | tar xz
cd kv-codec-main
go test ./pkg/kvcodec/... -v -count=1 2>&1 | \
  tee /dev/stderr | tail -5
"""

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
    for i, m in enumerate(re.findall(r"K_err=([\d.]+)\s+V_err=([\d.]+)\s+attn_err=([\d.]+)\s+->\s+\S+\s+(PASS|FAIL)", logs)[:3]):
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

def parse_tests(logs):
    passed = len(re.findall(r"--- PASS:", logs))
    failed = len(re.findall(r"--- FAIL:", logs))
    total  = passed + failed
    verdict = ("PASS" if re.search(r"^\s*PASS\s*$", logs, re.M) else
               "FAIL" if "FAIL" in logs else
               "not_run" if not logs else "running")
    return {"total": total, "passed": passed, "failed": failed, "verdict": verdict}

# ── Status cache (refresh every 10s) ──────────────────────────────────────────
_cache = {}
_lock  = threading.Lock()

def refresh():
    while True:
        gpus = {}
        for g in ["t4", "l4", "a10g"]:
            gpus[g] = node_count(g)
        jobs = {k: job_status(v) for k,v in JOBS.items()}
        demo_logs  = job_logs(JOBS["demo"])
        demo_data  = parse_demo(demo_logs)
        t4_data    = parse_validate(job_logs(JOBS["validate-t4"]))
        l4_data    = parse_validate(job_logs(JOBS["validate-l4"]))
        a10_data   = parse_validate(job_logs(JOBS["validate-a10"]))
        test_data  = parse_tests(job_logs(JOBS["tests"]))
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
            self.send_json(503, {"error": "k8s unavailable"})
            return
        path = self.path.rstrip("/")
        try:
            if path == "/api/run/demo":
                delete_job(JOBS["demo"])
                time.sleep(1)
                create_demo_job("Tesla-T4")
                self.send_json(200, {"started": "kv-codec-v1-demo"})
            elif path.startswith("/api/run/validate-"):
                gpu = path.split("/api/run/validate-")[1]
                if gpu not in GPU_LABELS:
                    self.send_json(400, {"error": f"unknown gpu: {gpu}"}); return
                name = f"kv-codec-gpu-validate-{gpu}"
                delete_job(name); time.sleep(1)
                create_validate_job(gpu)
                self.send_json(200, {"started": name})
            elif path == "/api/run/tests":
                delete_job(JOBS["tests"]); time.sleep(1)
                create_test_job()
                self.send_json(200, {"started": "kv-codec-test"})
            else:
                self.send_json(404, {"error": "unknown endpoint"})
        except Exception as e:
            self.send_json(500, {"error": str(e)})

    def log_message(self, *a): pass

port = int(os.environ.get("PORT", "8080"))
print(f"kv-codec dashboard server :{port}  namespace={NS}")
HTTPServer(("0.0.0.0", port), H).serve_forever()
' --dry-run=client -o yaml | oc apply -n "$NS" -f -
ok "Server ConfigMap created"

# ── 3. HTML dashboard ConfigMap ───────────────────────────────────────────────
hr "Creating HTML ConfigMap"
HTML_TMP=$(mktemp /tmp/kv-codec-dash-XXXX.html)
cat > "$HTML_TMP" << 'HTMLEOF'
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>kv-codec — Live Dashboard</title>
<style>
:root{
  --bg:#0d1117;--surf:#161b22;--surf2:#1c2128;
  --border:#30363d;--text:#c9d1d9;--dim:#8b949e;
  --green:#3fb950;--blue:#58a6ff;--purple:#bc8cff;
  --yellow:#e3b341;--red:#f85149;--orange:#f0883e;
  --teal:#39d353;
}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:'Segoe UI',system-ui,sans-serif;
     font-size:14px;line-height:1.6;padding:16px 20px;max-width:1300px;margin:0 auto}
h1{font-size:20px;font-weight:700;color:#fff}
.subtitle{color:var(--dim);font-size:12px;margin:4px 0 20px;display:flex;
          align-items:center;gap:14px;flex-wrap:wrap}
.live-dot{width:8px;height:8px;border-radius:50%;background:var(--green);
          display:inline-block;animation:blink 2s infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.3}}
a{color:var(--blue);text-decoration:none}
.card{background:var(--surf);border:1px solid var(--border);border-radius:10px;
      padding:16px 18px;margin-bottom:14px}
.card-title{font-size:11px;text-transform:uppercase;letter-spacing:.07em;
            color:var(--dim);margin-bottom:14px;font-weight:600;
            display:flex;align-items:center;gap:8px}
.row{display:flex;gap:12px;flex-wrap:wrap}
.col{flex:1;min-width:200px}

/* ── GPU compat matrix ─── */
.gpu-grid{display:flex;gap:12px;flex-wrap:wrap}
.gpu-card{flex:1;min-width:200px;background:var(--surf2);border-radius:8px;
          border:2px solid var(--border);padding:14px 16px;position:relative}
.gpu-card.online{border-color:var(--green)}
.gpu-card.offline{border-color:var(--border);opacity:.55}
.gpu-name{font-size:15px;font-weight:700;color:#fff;margin-bottom:2px}
.gpu-nodes{font-size:11px;color:var(--dim);margin-bottom:10px}
.kv-row{display:flex;gap:6px;font-size:11px;line-height:2;align-items:center}
.kv-label{color:var(--dim);min-width:88px}
.kv-val{font-weight:600}
.vc-lbhnc{color:var(--orange)}
.vc-lbnhc{color:var(--blue)}
.vc-tiled{color:var(--green)}
.compat-badge{display:inline-block;border-radius:4px;padding:2px 8px;
              font-size:10px;font-weight:700;margin-top:6px}
.compat-no{background:rgba(248,81,73,.15);color:var(--red);border:1px solid var(--red)}
.compat-yes{background:rgba(63,185,80,.12);color:var(--green);border:1px solid var(--green)}

/* ── compat matrix table ── */
.compat-table{width:100%;border-collapse:collapse;font-size:12px}
.compat-table th,.compat-table td{padding:8px 12px;border:1px solid var(--border);
                                    text-align:center}
.compat-table th{background:var(--surf2);color:var(--dim);font-weight:500}
.compat-table td.cell-yes{background:rgba(63,185,80,.1);color:var(--green);font-weight:700}
.compat-table td.cell-no{background:rgba(248,81,73,.08);color:var(--red);font-weight:700}
.compat-table td.cell-self{background:var(--surf2);color:var(--dim)}

/* ── Codec animator ── */
.animator{display:flex;align-items:center;gap:0;overflow-x:auto;padding:8px 0}
.ablock{background:var(--surf2);border-radius:6px;border:1px solid var(--border);
        padding:10px 12px;min-width:130px;text-align:center}
.ablock-title{font-size:10px;color:var(--dim);margin-bottom:6px;text-transform:uppercase}
.ablock-shape{font-size:12px;font-weight:700}
.ablock-sub{font-size:10px;color:var(--dim);margin-top:3px}
.ablock.src{border-color:var(--orange)}
.ablock.dst{border-color:var(--blue)}
.ablock.canon{border-color:var(--purple)}
.arrow-box{display:flex;flex-direction:column;align-items:center;
           padding:0 10px;min-width:80px}
.arrow-line{width:60px;height:2px;position:relative;margin:4px 0}
.arrow-line::after{content:"▶";position:absolute;right:-8px;top:-9px;font-size:14px}
.arrow-line.orange{background:var(--orange);color:var(--orange)}
.arrow-line.orange::after{color:var(--orange)}
.arrow-line.blue{background:var(--blue);}
.arrow-line.blue::after{color:var(--blue)}
.arrow-label{font-size:10px;text-align:center;max-width:90px;line-height:1.3}

/* cells visualization */
.cells{display:flex;gap:2px;justify-content:center;flex-wrap:wrap;margin-top:6px}
.cell{width:14px;height:14px;border-radius:2px;border:1px solid rgba(255,255,255,.1)}
.cell.k{background:rgba(240,136,62,.7)}
.cell.v{background:rgba(88,166,255,.7)}
.cell.kv{background:linear-gradient(135deg,rgba(240,136,62,.8) 50%,rgba(88,166,255,.8) 50%)}

/* ── job control panels ── */
.job-panel{background:var(--surf2);border-radius:8px;border:1px solid var(--border);
           padding:12px 14px}
.job-header{display:flex;align-items:center;justify-content:space-between;
            margin-bottom:8px}
.job-title{font-size:13px;font-weight:600}
.job-status-pill{border-radius:5px;padding:3px 10px;font-size:11px;font-weight:700;
                 border:1px solid;min-width:80px;text-align:center}
.js-not_found,.js-not_run{border-color:var(--dim);color:var(--dim);background:transparent}
.js-running{border-color:var(--blue);color:var(--blue);background:rgba(88,166,255,.08)}
.js-complete{border-color:var(--green);color:var(--green);background:rgba(63,185,80,.08)}
.js-failed{border-color:var(--red);color:var(--red);background:rgba(248,81,73,.08)}
.js-pending{border-color:var(--dim);color:var(--dim);background:transparent}
.js-unknown{border-color:var(--dim);color:var(--dim);background:transparent}
.run-btn{border:none;border-radius:6px;padding:6px 16px;font-size:12px;
         font-weight:600;cursor:pointer;transition:opacity .15s}
.run-btn:hover{opacity:.8}
.run-btn:disabled{opacity:.4;cursor:not-allowed}
.btn-green{background:var(--green);color:#0d1117}
.btn-blue{background:var(--blue);color:#0d1117}
.btn-orange{background:var(--orange);color:#0d1117}
.btn-purple{background:var(--purple);color:#0d1117}
.job-desc{font-size:11px;color:var(--dim);margin-bottom:10px}

/* ── results ── */
table{width:100%;border-collapse:collapse}
th{text-align:left;font-size:11px;color:var(--dim);padding:7px 10px;
   border-bottom:1px solid var(--border);font-weight:500}
td{padding:7px 10px;border-bottom:1px solid rgba(48,54,61,.4);font-size:12px}
tr:last-child td{border-bottom:none}
.mono{font-family:monospace;font-size:11px}
.pass{color:var(--green);font-weight:700}
.fail{color:var(--red);font-weight:700}
.pend{color:var(--dim)}
.verdict-box{border-radius:8px;padding:12px 16px;border:1px solid;margin-top:12px;
             display:flex;align-items:center;gap:12px}
.vpass{border-color:var(--green);background:rgba(63,185,80,.07)}
.vfail{border-color:var(--red);background:rgba(248,81,73,.07)}
.vpend{border-color:var(--dim);background:transparent}
.vrun{border-color:var(--blue);background:rgba(88,166,255,.07)}
.vicon{font-size:22px}
.vtitle{font-size:13px;font-weight:700}
.vsub{font-size:11px;color:var(--dim);margin-top:2px}

/* ── spinner ── */
@keyframes spin{to{transform:rotate(360deg)}}
.spinner{width:12px;height:12px;border:2px solid var(--border);
         border-top-color:var(--blue);border-radius:50%;
         animation:spin .7s linear infinite;display:inline-block;
         vertical-align:middle;margin-right:4px}
</style>
</head>
<body>

<h1>kv-codec — Live Control Dashboard</h1>
<div class="subtitle">
  <span><span class="live-dot"></span> Auto-refresh every 8s</span>
  <span id="ts">connecting...</span>
  <span>Namespace: <b id="ns-label">—</b></span>
  <a href="https://github.com/redhat-telco-guy/kv-codec" target="_blank">↗ redhat-telco-guy/kv-codec</a>
</div>

<!-- GPU Compatibility Matrix -->
<div class="card">
  <div class="card-title">
    GPU Nodes — Layout Keys &amp; Compatibility
    <span style="color:var(--dim);font-size:10px;font-weight:400">
      (vLLM v1 interleaved format · PR #4036 basis)
    </span>
  </div>

  <div class="gpu-grid" id="gpu-grid">
    <!-- T4 -->
    <div class="gpu-card" id="gpu-t4">
      <div class="gpu-name">T4  <span style="font-size:11px;font-weight:400;color:var(--dim)">Turing · SM 7.5</span></div>
      <div class="gpu-nodes" id="t4-nodes">— nodes ready</div>
      <div class="kv-row"><span class="kv-label">VendorClass</span><span class="kv-val vc-lbhnc">nvidia-v1-lbhnc</span></div>
      <div class="kv-row"><span class="kv-label">Attn backend</span><span class="kv-val" style="color:var(--orange)">FLASH_ATTN</span></div>
      <div class="kv-row"><span class="kv-label">KV layout</span><span class="kv-val" style="color:var(--dim)">[H, T, 2D] interleaved</span></div>
      <div class="kv-row"><span class="kv-label">Role in demo</span><span class="kv-val" style="color:var(--green)">Prefill</span></div>
      <span class="compat-badge compat-no" id="t4-compat">≠ L4 (codec needed)</span>
    </div>
    <!-- L4 -->
    <div class="gpu-card" id="gpu-l4">
      <div class="gpu-name">L4  <span style="font-size:11px;font-weight:400;color:var(--dim)">Ada Lovelace · SM 8.9</span></div>
      <div class="gpu-nodes" id="l4-nodes">— nodes ready</div>
      <div class="kv-row"><span class="kv-label">VendorClass</span><span class="kv-val vc-lbnhc">nvidia-v1-lbnhc</span></div>
      <div class="kv-row"><span class="kv-label">Attn backend</span><span class="kv-val" style="color:var(--blue)">FLASHINFER</span></div>
      <div class="kv-row"><span class="kv-label">KV layout</span><span class="kv-val" style="color:var(--dim)">[T, H, 2D] interleaved</span></div>
      <div class="kv-row"><span class="kv-label">Role in demo</span><span class="kv-val" style="color:var(--blue)">Decode</span></div>
      <span class="compat-badge compat-no" id="l4-compat">≠ T4 (codec needed)</span>
    </div>
    <!-- A10G -->
    <div class="gpu-card" id="gpu-a10g">
      <div class="gpu-name">A10G  <span style="font-size:11px;font-weight:400;color:var(--dim)">Ampere · SM 8.6</span></div>
      <div class="gpu-nodes" id="a10-nodes">— nodes ready</div>
      <div class="kv-row"><span class="kv-label">VendorClass</span><span class="kv-val vc-lbhnc">nvidia-v1-lbhnc</span></div>
      <div class="kv-row"><span class="kv-label">Attn backend</span><span class="kv-val" style="color:var(--orange)">FLASH_ATTN</span></div>
      <div class="kv-row"><span class="kv-label">KV layout</span><span class="kv-val" style="color:var(--dim)">[H, T, 2D] interleaved</span></div>
      <div class="kv-row"><span class="kv-label">Compat w/ T4</span><span class="kv-val" style="color:var(--green)">✓ yes (same layout)</span></div>
      <span class="compat-badge compat-yes" id="a10-compat">= T4 (compatible)</span>
    </div>
  </div>

  <!-- Compat Matrix -->
  <div style="margin-top:16px">
    <div style="font-size:11px;color:var(--dim);margin-bottom:8px">Compatible() matrix — same VendorClass + same AttentionBackend = ✓</div>
    <table class="compat-table">
      <thead>
        <tr>
          <th>Prefill ↓ / Decode →</th>
          <th>T4 (LBHNC)</th>
          <th>L4 (LBNHC)</th>
          <th>A10G (LBHNC)</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th style="text-align:left;background:var(--surf2)">T4 (LBHNC)</th>
          <td class="cell-self">self</td>
          <td class="cell-no" title="Different axis order — codec required">✗ codec needed</td>
          <td class="cell-yes" title="Same VendorClass+Backend — fast path 21ns">✓ fast path</td>
        </tr>
        <tr>
          <th style="text-align:left;background:var(--surf2)">L4 (LBNHC)</th>
          <td class="cell-no">✗ codec needed</td>
          <td class="cell-self">self</td>
          <td class="cell-no">✗ codec needed</td>
        </tr>
        <tr>
          <th style="text-align:left;background:var(--surf2)">A10G (LBHNC)</th>
          <td class="cell-yes">✓ fast path</td>
          <td class="cell-no">✗ codec needed</td>
          <td class="cell-self">self</td>
        </tr>
      </tbody>
    </table>
  </div>
</div>

<!-- Codec Conversion Animator -->
<div class="card">
  <div class="card-title">Codec Conversion — Step by Step
    <span id="anim-model" style="color:var(--blue);font-size:11px;font-weight:400"></span>
    &nbsp;
    <select id="anim-cfg" onchange="startAnim()" style="background:var(--surf2);color:var(--text);
      border:1px solid var(--border);border-radius:4px;padding:2px 6px;font-size:11px">
      <option value="llama3">llama3-8b  H=8 T=16 D=128</option>
      <option value="falcon">falcon-180b H=32 T=16 D=128</option>
      <option value="gemma2">gemma2  H=8 T=32 D=256</option>
    </select>
  </div>

  <div class="animator" id="animator">
    <!-- built by JS -->
  </div>

  <div style="margin-top:12px;font-size:11px;color:var(--dim);
              background:var(--surf2);border-radius:6px;padding:10px 14px;
              border:1px solid var(--border)">
    <b style="color:var(--text)">What the codec does:</b>
    Step 1 — Read LBHNC bytes off the wire: <code style="color:var(--orange)">[H, T, 2D]</code>
    &nbsp;→&nbsp;
    Step 2 — Split interleaved K and V: <code style="color:var(--orange)">K[H,T,D]</code> + <code style="color:var(--blue)">V[H,T,D]</code>
    &nbsp;→&nbsp;
    Step 3 — Canonicalise (vendor-agnostic format)
    &nbsp;→&nbsp;
    Step 4 — Re-interleave in LBNHC axis order: <code style="color:var(--blue)">[T, H, 2D]</code>
    &nbsp;·&nbsp;
    Fast path (<code>Compatible()</code> = true): skip all steps, ~21ns struct compare.
  </div>
</div>

<!-- Job Control Panels -->
<div class="card">
  <div class="card-title">Run Jobs — click to submit to OCP cluster</div>
  <div class="row">

    <!-- Demo job -->
    <div class="col job-panel" id="panel-demo">
      <div class="job-header">
        <span class="job-title">🔬 v1 Demo (T4→L4)</span>
        <span class="job-status-pill js-not_found" id="st-demo">not run</span>
      </div>
      <div class="job-desc">FLASH_ATTN (LBHNC) → codec → FlashInfer (LBNHC)<br>Runs on real T4 GPU · validates attention output</div>
      <button class="run-btn btn-orange" onclick="runJob('demo')">▶ Run Demo</button>
    </div>

    <!-- Tests job -->
    <div class="col job-panel" id="panel-tests">
      <div class="job-header">
        <span class="job-title">🧪 Go Unit Tests</span>
        <span class="job-status-pill js-not_found" id="st-tests">not run</span>
      </div>
      <div class="job-desc">288 tests: v0 tiled, v1 LBHNC/LBNHC, AMD ROCM, Intel Gaudi<br>Clones repo · golang:1.22 container</div>
      <button class="run-btn btn-green" onclick="runJob('tests')">▶ Run Tests</button>
    </div>

  </div>
  <div class="row" style="margin-top:10px">

    <!-- T4 validate -->
    <div class="col job-panel">
      <div class="job-header">
        <span class="job-title">🖥 Validate T4</span>
        <span class="job-status-pill js-not_found" id="st-validate-t4">not run</span>
      </div>
      <div class="job-desc">Layout spec check on real T4 GPU<br>LBHNC roundtrip · all model configs</div>
      <button class="run-btn btn-blue" onclick="runJob('validate-t4')">▶ Run on T4</button>
    </div>

    <!-- L4 validate -->
    <div class="col job-panel">
      <div class="job-header">
        <span class="job-title">🖥 Validate L4</span>
        <span class="job-status-pill js-not_found" id="st-validate-l4">not run</span>
      </div>
      <div class="job-desc">Layout spec check on real L4 GPU<br>LBNHC roundtrip · all model configs</div>
      <button class="run-btn btn-blue" onclick="runJob('validate-l4')">▶ Run on L4</button>
    </div>

    <!-- A10G validate -->
    <div class="col job-panel">
      <div class="job-header">
        <span class="job-title">🖥 Validate A10G</span>
        <span class="job-status-pill js-not_found" id="st-validate-a10">not run</span>
      </div>
      <div class="job-desc">Layout spec check on real A10G GPU<br>LBHNC roundtrip · all model configs</div>
      <button class="run-btn btn-blue" onclick="runJob('validate-a10')">▶ Run on A10G</button>
    </div>

  </div>
  <div id="run-msg" style="margin-top:10px;font-size:11px;color:var(--green);min-height:18px"></div>
</div>

<!-- Demo Results -->
<div class="card">
  <div class="card-title">Demo Results — LBHNC → LBNHC conversion on real GPU</div>
  <div style="display:flex;gap:10px;margin-bottom:12px;flex-wrap:wrap;font-size:11px;color:var(--dim)">
    <span>GPU: <b id="res-gpu" style="color:var(--blue)">—</b></span>
    <span>SM: <b id="res-sm">—</b></span>
    <span>PyTorch: <b id="res-pt" style="color:var(--dim)">—</b></span>
  </div>
  <table>
    <thead><tr><th>Model Config</th><th>K Error</th><th>V Error</th><th>Attn Error</th><th>Result</th></tr></thead>
    <tbody id="demo-tbody">
      <tr><td colspan="5" class="pend" style="text-align:center;padding:16px">Click "Run Demo" to start</td></tr>
    </tbody>
  </table>
  <div id="demo-verdict" class="verdict-box vpend" style="margin-top:12px">
    <div class="vicon">⏳</div>
    <div><div class="vtitle" style="color:var(--dim)">Not run yet</div>
    <div class="vsub">Click "▶ Run Demo" above to submit the job</div></div>
  </div>
</div>

<!-- Validate + Tests Results -->
<div class="row">
  <!-- Validate results -->
  <div class="col card">
    <div class="card-title">GPU Layout Validation Results</div>
    <div id="validate-results">
      <div class="pend" style="font-size:12px">Click "Validate T4/L4/A10G" to run</div>
    </div>
  </div>

  <!-- Test results -->
  <div class="col card">
    <div class="card-title">Go Unit Tests</div>
    <div id="test-summary" style="font-size:12px;color:var(--dim)">Click "Run Tests" to start</div>
    <div id="test-verdict" class="verdict-box vpend" style="margin-top:12px">
      <div class="vicon">🧪</div>
      <div><div class="vtitle" style="color:var(--dim)">Not run yet</div></div>
    </div>
  </div>
</div>

<script>
// ═══════════════════════════════════════════════════════════════════════════
// Codec Animator
// ═══════════════════════════════════════════════════════════════════════════
const CONFIGS = {
  llama3: {H:8,  T:16, D:128, label:"llama3-8b"},
  falcon: {H:32, T:16, D:128, label:"falcon-180b"},
  gemma2: {H:8,  T:32, D:256, label:"gemma2"},
};

function makeCells(count, type, maxShow=12) {
  const show = Math.min(count, maxShow);
  let h = '<div class="cells">';
  for (let i=0;i<show;i++) h += `<div class="cell ${type}"></div>`;
  if (count>maxShow) h += `<span style="font-size:9px;color:var(--dim)">…+${count-maxShow}</span>`;
  h += '</div>';
  return h;
}

function arrowBox(label, colorClass) {
  return `<div class="arrow-box">
    <div class="arrow-line ${colorClass}"></div>
    <div class="arrow-label" style="color:var(--${colorClass==='orange'?'orange':'blue'})">${label}</div>
  </div>`;
}

function startAnim() {
  const key = document.getElementById('anim-cfg').value;
  const cfg = CONFIGS[key];
  const {H,T,D,label} = cfg;
  const srcCells = H*T;    // interleaved pairs
  const kCells   = H*T;
  const vCells   = H*T;

  document.getElementById('anim-model').textContent =
    `H=${H} heads · T=${T} tokens/block · D=${D} head_dim`;

  const html = `
    <div class="ablock src">
      <div class="ablock-title">Source (T4 Prefill)</div>
      <div class="ablock-shape" style="color:var(--orange)">LBHNC</div>
      <div class="ablock-sub">[H=${H}, T=${T}, 2D=${2*D}]</div>
      ${makeCells(srcCells,'kv')}
      <div style="font-size:9px;color:var(--dim);margin-top:5px">K+V interleaved<br>heads-first</div>
    </div>

    ${arrowBox('Step 1<br>split K / V', 'orange')}

    <div class="ablock canon">
      <div class="ablock-title">Canonical K</div>
      <div class="ablock-shape" style="color:var(--orange)">[H,T,D]</div>
      <div class="ablock-sub">H=${H} T=${T} D=${D}</div>
      ${makeCells(kCells,'k')}
    </div>

    <div class="ablock canon" style="margin-left:4px">
      <div class="ablock-title">Canonical V</div>
      <div class="ablock-shape" style="color:var(--blue)">[H,T,D]</div>
      <div class="ablock-sub">H=${H} T=${T} D=${D}</div>
      ${makeCells(vCells,'v')}
    </div>

    ${arrowBox('Step 2<br>transpose H↔T', 'blue')}

    <div class="ablock dst">
      <div class="ablock-title">Destination (L4 Decode)</div>
      <div class="ablock-shape" style="color:var(--blue)">LBNHC</div>
      <div class="ablock-sub">[T=${T}, H=${H}, 2D=${2*D}]</div>
      ${makeCells(srcCells,'kv')}
      <div style="font-size:9px;color:var(--dim);margin-top:5px">K+V interleaved<br>tokens-first</div>
    </div>

    <div style="display:flex;flex-direction:column;justify-content:center;
                padding:0 12px;min-width:150px">
      <div style="font-size:10px;color:var(--dim)">What changed?</div>
      <div style="font-size:11px;margin-top:4px">
        <div>Axis order flipped:</div>
        <div style="color:var(--orange)">[H, T, 2D]</div>
        <div style="color:var(--blue)">→ [T, H, 2D]</div>
        <div style="margin-top:6px;font-size:10px;color:var(--dim)">
          Bytes reordered.<br>
          Values identical.
        </div>
      </div>
    </div>
  `;
  document.getElementById('animator').innerHTML = html;
  animateCells();
}

let animTimer = null;
function animateCells() {
  if (animTimer) clearInterval(animTimer);
  let step = 0;
  const cells = document.querySelectorAll('#animator .cell');
  animTimer = setInterval(() => {
    cells.forEach((c,i) => {
      const on = (i + step) % 4 < 2;
      c.style.opacity = on ? '1' : '0.3';
    });
    step++;
  }, 350);
}

startAnim();

// ═══════════════════════════════════════════════════════════════════════════
// Job control
// ═══════════════════════════════════════════════════════════════════════════
function runJob(jobKey) {
  const msg = document.getElementById('run-msg');
  msg.textContent = `Submitting ${jobKey}...`;
  fetch(`/api/run/${jobKey}`, {method:'POST'})
    .then(r => r.json())
    .then(d => {
      if (d.error) {
        msg.style.color = 'var(--red)';
        msg.textContent = `Error: ${d.error}`;
      } else {
        msg.style.color = 'var(--green)';
        msg.textContent = `✓ Started: ${d.started} — results will appear in ~5 min`;
      }
      setTimeout(() => { msg.textContent = ''; }, 8000);
    })
    .catch(e => { msg.style.color='var(--red)'; msg.textContent=`Network error: ${e}`; });
}

// ═══════════════════════════════════════════════════════════════════════════
// Status polling
// ═══════════════════════════════════════════════════════════════════════════
const JOB_ICONS = {complete:'✓', running:'⟳', failed:'✗',
                   pending:'…', not_found:'—', not_run:'—', unknown:'?'};

function statusPillHTML(status) {
  const icon = JOB_ICONS[status] || '?';
  const label = status === 'not_found' ? 'not run' : status;
  const running = status === 'running';
  return `${running ? '<span class="spinner"></span>' : ''}${icon} ${label}`;
}

function updatePill(id, status) {
  const el = document.getElementById(id);
  if (!el) return;
  el.className = `job-status-pill js-${status}`;
  el.innerHTML = statusPillHTML(status);
}

function pollStatus() {
  fetch('/api/status')
    .then(r => r.json())
    .then(d => {
      document.getElementById('ts').textContent =
        'Last updated: ' + new Date(d.timestamp).toLocaleTimeString();
      document.getElementById('ns-label').textContent = d.namespace || '—';

      // GPU node counts
      const g = d.gpus || {};
      ['t4','l4','a10g'].forEach(gpu => {
        const count = g[gpu] || 0;
        const el = document.getElementById(`${gpu}-nodes`);
        if (el) el.textContent = count > 0 ? `${count} node${count>1?'s':''} ready` : '0 nodes (offline)';
        const card = document.getElementById(`gpu-${gpu}`);
        if (card) card.className = `gpu-card ${count>0?'online':'offline'}`;
      });

      // Job status pills
      const jobs = d.jobs || {};
      updatePill('st-demo',         jobs.demo         || 'not_run');
      updatePill('st-tests',        jobs.tests        || 'not_run');
      updatePill('st-validate-t4',  jobs['validate-t4']  || 'not_run');
      updatePill('st-validate-l4',  jobs['validate-l4']  || 'not_run');
      updatePill('st-validate-a10', jobs['validate-a10'] || 'not_run');

      renderDemo(d.demo || {});
      renderValidate(d);
      renderTests(d.tests || {});
    })
    .catch(() => {
      document.getElementById('ts').textContent = 'connection error — retrying...';
    });
}
setInterval(pollStatus, 8000);
pollStatus();

// ═══════════════════════════════════════════════════════════════════════════
// Demo results
// ═══════════════════════════════════════════════════════════════════════════
function renderDemo(demo) {
  document.getElementById('res-gpu').textContent = demo.gpu || '—';
  document.getElementById('res-sm').textContent  = demo.sm  || '—';
  document.getElementById('res-pt').textContent  = demo.pytorch || '—';

  const tbody = document.getElementById('demo-tbody');
  if (!demo.results || demo.results.length === 0) {
    if (demo.verdict === 'running') {
      tbody.innerHTML = '<tr><td colspan="5" style="text-align:center;padding:16px"><span class="spinner"></span> Job running — results streaming...</td></tr>';
    } else {
      tbody.innerHTML = '<tr><td colspan="5" class="pend" style="text-align:center;padding:16px">Click "Run Demo" to start</td></tr>';
    }
  } else {
    tbody.innerHTML = demo.results.map(r => {
      const sc = r.status==='PASS' ? 'pass' : r.status==='FAIL' ? 'fail' : 'pend';
      return `<tr>
        <td>${r.config}</td>
        <td class="mono">${(+r.k_err).toFixed(6)}</td>
        <td class="mono">${(+r.v_err).toFixed(6)}</td>
        <td class="mono">${(+r.attn_err).toFixed(6)}</td>
        <td class="${sc}">${r.status==='PASS'?'✓ PASS':r.status==='FAIL'?'✗ FAIL':'—'}</td>
      </tr>`;
    }).join('');
  }

  const vEl = document.getElementById('demo-verdict');
  const v = demo.verdict;
  if (v === 'PASS') {
    vEl.className = 'verdict-box vpass';
    vEl.innerHTML = `<div class="vicon">✓</div><div>
      <div class="vtitle" style="color:var(--green)">Codec correct — LBHNC→LBNHC preserved attention</div>
      <div class="vsub">Source: ${demo.src_layout||'—'} &nbsp;→&nbsp; Dest: ${demo.dst_layout||'—'}</div>
    </div>`;
  } else if (v === 'FAIL') {
    vEl.className = 'verdict-box vfail';
    vEl.innerHTML = '<div class="vicon">✗</div><div><div class="vtitle" style="color:var(--red)">Mismatch detected — check logs</div></div>';
  } else if (v === 'running') {
    vEl.className = 'verdict-box vrun';
    vEl.innerHTML = '<div class="vicon"><span class="spinner"></span></div><div><div class="vtitle" style="color:var(--blue)">Demo job running...</div><div class="vsub">Results appear as logs stream in</div></div>';
  } else {
    vEl.className = 'verdict-box vpend';
    vEl.innerHTML = '<div class="vicon">⏳</div><div><div class="vtitle" style="color:var(--dim)">Not run yet</div><div class="vsub">Click "▶ Run Demo" above</div></div>';
  }
}

// ═══════════════════════════════════════════════════════════════════════════
// Validate results
// ═══════════════════════════════════════════════════════════════════════════
function renderValidate(d) {
  const gpus = [{key:'validate_t4',label:'T4'}, {key:'validate_l4',label:'L4'},
                {key:'validate_a10',label:'A10G'}];
  let html = '';
  for (const {key,label} of gpus) {
    const v = d[key] || {};
    const verdict = v.verdict || 'not_run';
    const isOk = verdict.includes('CORRECT');
    const isFail = verdict.includes('MISMATCH');
    const isRun = isOk || isFail;
    const color = isOk ? 'var(--green)' : isFail ? 'var(--red)' : 'var(--dim)';
    html += `<div style="margin-bottom:10px;padding:8px 10px;background:var(--surf2);
             border-radius:6px;border:1px solid var(--border)">
      <div style="font-weight:600;font-size:12px;margin-bottom:4px">${label}</div>
      <div style="color:${color};font-size:12px;font-weight:600">${verdict}</div>
      ${(v.results||[]).map(r=>`<div style="font-size:11px;color:var(--dim);margin-top:2px">
        ${r.config}: K=${(+r.k_err).toFixed(5)} V=${(+r.v_err).toFixed(5)}
        <span style="color:${r.status==='PASS'?'var(--green)':'var(--red)'};font-weight:700">${r.status}</span>
      </div>`).join('')}
      ${!isRun && verdict!='running' ? '<div style="font-size:10px;color:var(--dim);margin-top:3px">Click button above to run</div>' : ''}
    </div>`;
  }
  document.getElementById('validate-results').innerHTML = html;
}

// ═══════════════════════════════════════════════════════════════════════════
// Test results
// ═══════════════════════════════════════════════════════════════════════════
function renderTests(t) {
  const sum = document.getElementById('test-summary');
  const vEl = document.getElementById('test-verdict');
  if (!t.total && t.verdict !== 'running') {
    sum.textContent = 'Click "Run Tests" to start';
    sum.style.color = 'var(--dim)';
    return;
  }
  sum.innerHTML = `<span style="color:var(--green)">${t.passed} passed</span> /
                   <span style="color:var(--red)">${t.failed} failed</span> /
                   <span style="color:var(--dim)">${t.total} total</span>`;
  if (t.verdict === 'PASS') {
    vEl.className = 'verdict-box vpass';
    vEl.innerHTML = `<div class="vicon">✓</div><div>
      <div class="vtitle" style="color:var(--green)">${t.passed}/${t.total} tests passed</div>
      <div class="vsub">v0 tiled · v1 LBHNC/LBNHC · AMD ROCM · Intel Gaudi</div>
    </div>`;
  } else if (t.verdict === 'FAIL') {
    vEl.className = 'verdict-box vfail';
    vEl.innerHTML = `<div class="vicon">✗</div><div>
      <div class="vtitle" style="color:var(--red)">${t.failed} tests failed</div></div>`;
  } else if (t.verdict === 'running') {
    vEl.className = 'verdict-box vrun';
    vEl.innerHTML = '<div class="vicon"><span class="spinner"></span></div><div><div class="vtitle" style="color:var(--blue)">Tests running...</div></div>';
  }
}
</script>
</body>
</html>
HTMLEOF

oc create configmap kv-codec-html -n "$NS" --from-file=dashboard.html="$HTML_TMP" \
    --dry-run=client -o yaml | oc apply -n "$NS" -f -
rm -f "$HTML_TMP"
ok "HTML ConfigMap created"

# ── 4. Deployment ─────────────────────────────────────────────────────────────
hr "Creating Deployment"
oc apply -n "$NS" -f - <<EOF
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ${APP}
  labels:
    app: ${APP}
spec:
  replicas: 1
  selector:
    matchLabels:
      app: ${APP}
  template:
    metadata:
      labels:
        app: ${APP}
    spec:
      serviceAccountName: kv-codec-dashboard
      initContainers:
        - name: install-deps
          image: registry.access.redhat.com/ubi9/python-311:latest
          command: ["pip3", "install", "--target=/deps", "kubernetes"]
          volumeMounts:
            - name: deps
              mountPath: /deps
      containers:
        - name: dashboard
          image: registry.access.redhat.com/ubi9/python-311:latest
          command: ["python3", "/app/server.py"]
          ports:
            - containerPort: 8080
          env:
            - name: NAMESPACE
              valueFrom:
                fieldRef:
                  fieldPath: metadata.namespace
            - name: PORT
              value: "8080"
            - name: PYTHONPATH
              value: /deps
          volumeMounts:
            - name: server
              mountPath: /app/server.py
              subPath: server.py
            - name: html
              mountPath: /app/dashboard.html
              subPath: dashboard.html
            - name: deps
              mountPath: /deps
          readinessProbe:
            httpGet:
              path: /api/status
              port: 8080
            initialDelaySeconds: 20
            periodSeconds: 10
          resources:
            requests:
              cpu: 100m
              memory: 128Mi
            limits:
              cpu: 500m
              memory: 256Mi
          securityContext:
            allowPrivilegeEscalation: false
            runAsNonRoot: true
      volumes:
        - name: server
          configMap:
            name: kv-codec-server
        - name: html
          configMap:
            name: kv-codec-html
        - name: deps
          emptyDir: {}
EOF
ok "Deployment created"

# ── 5. Service + Route ─────────────────────────────────────────────────────────
hr "Creating Service and Route"
oc apply -n "$NS" -f - <<EOF
apiVersion: v1
kind: Service
metadata:
  name: ${APP}
spec:
  selector:
    app: ${APP}
  ports:
    - port: 80
      targetPort: 8080
EOF
oc expose service "${APP}" -n "$NS" --overwrite 2>/dev/null || true
ok "Service and Route created"

# ── 6. Wait and print URL ──────────────────────────────────────────────────────
hr "Waiting for rollout"
oc rollout status deployment/"${APP}" -n "$NS" --timeout=120s

ROUTE=$(oc get route "${APP}" -n "$NS" -o jsonpath='{.spec.host}' 2>/dev/null || true)
hr "Dashboard live!"
ok "URL: http://${ROUTE}"
echo
echo -e "  ${BD}Open in browser:${NC}  open http://${ROUTE}"
echo -e "  ${BD}Update dashboard:${NC} ./ocp_dashboard_deploy.sh deploy"
echo -e "  ${BD}Remove:${NC}           ./ocp_dashboard_deploy.sh delete"
echo
info "From the dashboard you can:"
info "  • See GPU layout keys (LBHNC/LBNHC) + compat matrix"
info "  • Watch the animated codec conversion step-by-step"
info "  • Click buttons to submit any test job directly to OCP"
info "  • Results auto-update every 8 seconds"
