#!/usr/bin/env python3
"""
server_v2.py — KV-Codec P/D Demo Backend
Proxies requests through T4 (FLASH_ATTN/prefill) → codec → L4 (FLASHINFER/decode)
Tracks per-request codec latency and GPU timing.
"""
import json, time, os, threading, traceback, numpy as np, ssl
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.request import urlopen, Request
from urllib.error import URLError
from urllib.parse import urlparse
from collections import deque

# ── Config ──────────────────────────────────────────────────────────────────
T4_URL    = os.environ.get("T4_URL",    "http://vllm-prefill-t4:8000")
L4_URL    = os.environ.get("L4_URL",    "http://vllm-decode-l4:8000")
PORT      = int(os.environ.get("PORT",  "8080"))
MODEL     = os.environ.get("MODEL",     "Qwen/Qwen2.5-0.5B")
CODEC_URL          = os.environ.get("CODEC_URL", "")            # internal k8s URL
CODEC_EXTERNAL_URL = os.environ.get("CODEC_EXTERNAL_URL", "")   # OCP Route URL — browser hits this directly for Phase 1.5 benchmark

def _probe_go_codec():
    """Check if the Go codec server is reachable. Returns True/False."""
    if not CODEC_URL:
        return False
    try:
        with urlopen(f"{CODEC_URL}/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False

_GO_CODEC_AVAILABLE = _probe_go_codec()
_codec_engine = "go" if _GO_CODEC_AVAILABLE else "numpy"
_engine_lock = threading.Lock()

def _scale_go_codec(replicas):
    """Scale kv-codec-go-server deployment using in-cluster Kubernetes API.
    Requires the pod's ServiceAccount to have patch/update on deployments/scale.
    Returns (ok:bool, message:str).
    """
    try:
        sa_dir = '/var/run/secrets/kubernetes.io/serviceaccount'
        with open(f'{sa_dir}/token') as f:
            token = f.read().strip()
        with open(f'{sa_dir}/namespace') as f:
            namespace = f.read().strip()
        k8s_host = os.environ.get('KUBERNETES_SERVICE_HOST', 'kubernetes.default.svc')
        k8s_port = os.environ.get('KUBERNETES_SERVICE_PORT', '443')
        url = (f"https://{k8s_host}:{k8s_port}/apis/apps/v1/namespaces"
               f"/{namespace}/deployments/kv-codec-go-server/scale")
        body = json.dumps({"spec": {"replicas": replicas}}).encode()
        ctx = ssl.create_default_context(cafile=f'{sa_dir}/ca.crt')
        req = Request(url, data=body, method='PATCH')
        req.add_header('Authorization', f'Bearer {token}')
        req.add_header('Content-Type', 'application/merge-patch+json')
        with urlopen(req, context=ctx, timeout=10) as r:
            ok = r.status in (200, 201)
            return ok, f"replicas={replicas} status={r.status}"
    except Exception as e:
        return False, str(e)
print(f"  Codec engine: {_codec_engine.upper()} "
      f"({'no GIL — goroutines' if _GO_CODEC_AVAILABLE else 'Python NumPy — GIL applies'})",
      flush=True)
if CODEC_URL and not _GO_CODEC_AVAILABLE:
    print(f"  WARNING: CODEC_URL={CODEC_URL} set but Go codec unreachable — falling back to NumPy",
          flush=True)

def discover_model_name(base_url, default, timeout=5):
    """Query /v1/models to get the actual served model name (may differ from HF id)."""
    try:
        with urlopen(f"{base_url}/v1/models", timeout=timeout) as r:
            data = json.load(r)
        models = data.get("data", [])
        if models:
            return models[0]["id"]
    except Exception:
        pass
    return default

# Discover actual served model names (vLLM --served-model-name may differ from MODEL)
T4_MODEL = discover_model_name(T4_URL, MODEL)
L4_MODEL = discover_model_name(L4_URL, MODEL)
print(f"  T4 model id: {T4_MODEL}")
print(f"  L4 model id: {L4_MODEL}")

# ── State ────────────────────────────────────────────────────────────────────
_lock    = threading.Lock()
_history = deque(maxlen=50)   # ring buffer of last 50 requests
_config  = {
    "prefill_backend": "FLASH_ATTN",   # T4 — LBHNC layout
    "decode_backend":  "FLASHINFER",   # L4 — LBNHC layout
    "codec_enabled":   True,
}

# ── GPU Registry (live, editable at runtime via /api/gpu-registry) ────────────
# Maps GPU model name → attention backend + KV layout.
# "builtin": True  entries ship with the codec.
# Custom entries added via the dashboard form are tagged "builtin": False.
_gpu_registry = {
    "T4":     {"vendor":"NVIDIA", "arch":"Turing",    "backend":"FLASH_ATTN",  "layout":"LBHNC", "axes":"[L,B,H,T,D]", "vllm_flag":"--attention-backend=flash_attn",  "builtin":True},
    "V100":   {"vendor":"NVIDIA", "arch":"Volta",     "backend":"FLASH_ATTN",  "layout":"LBHNC", "axes":"[L,B,H,T,D]", "vllm_flag":"--attention-backend=flash_attn",  "builtin":True},
    "A10G":   {"vendor":"NVIDIA", "arch":"Ampere",    "backend":"FLASH_ATTN",  "layout":"LBHNC", "axes":"[L,B,H,T,D]", "vllm_flag":"--attention-backend=flash_attn",  "builtin":True},
    "A100":   {"vendor":"NVIDIA", "arch":"Ampere",    "backend":"FLASHINFER",  "layout":"LBNHC", "axes":"[L,B,T,H,D]", "vllm_flag":"--attention-backend=flashinfer", "builtin":True},
    "L4":     {"vendor":"NVIDIA", "arch":"Ada",       "backend":"FLASHINFER",  "layout":"LBNHC", "axes":"[L,B,T,H,D]", "vllm_flag":"--attention-backend=flashinfer", "builtin":True},
    "H100":   {"vendor":"NVIDIA", "arch":"Hopper",    "backend":"FLASHINFER",  "layout":"LBNHC", "axes":"[L,B,T,H,D]", "vllm_flag":"--attention-backend=flashinfer", "builtin":True},
    "H200":   {"vendor":"NVIDIA", "arch":"Hopper",    "backend":"FLASHINFER",  "layout":"LBNHC", "axes":"[L,B,T,H,D]", "vllm_flag":"--attention-backend=flashinfer", "builtin":True},
    "B100":   {"vendor":"NVIDIA", "arch":"Blackwell", "backend":"FLASHINFER",  "layout":"LBNHC", "axes":"[L,B,T,H,D]", "vllm_flag":"--attention-backend=flashinfer", "builtin":True},
    "MI300X": {"vendor":"AMD",    "arch":"CDNA3",     "backend":"FLASH_ATTN",  "layout":"LBHNC", "axes":"[L,B,H,T,D]", "vllm_flag":"--attention-backend=flash_attn",  "builtin":True},
    "MI250X": {"vendor":"AMD",    "arch":"CDNA2",     "backend":"FLASH_ATTN",  "layout":"LBHNC", "axes":"[L,B,H,T,D]", "vllm_flag":"--attention-backend=flash_attn",  "builtin":True},
    "GAUDI2": {"vendor":"Intel",  "arch":"Gaudi 2",   "backend":"HABANA_ATTN", "layout":"LBNHC", "axes":"[L,B,T,H,D]", "vllm_flag":"--device=hpu",                    "builtin":True},
    "GAUDI3": {"vendor":"Intel",  "arch":"Gaudi 3",   "backend":"HABANA_ATTN", "layout":"LBNHC", "axes":"[L,B,T,H,D]", "vllm_flag":"--device=hpu",                    "builtin":True},
}
_registry_lock  = threading.Lock()
REGISTRY_FILE   = os.environ.get("REGISTRY_FILE", "/data/gpu-registry.json")

def _load_registry():
    """Read custom GPU entries from disk and merge into _gpu_registry at startup."""
    global _gpu_registry
    try:
        with open(REGISTRY_FILE, "r") as f:
            saved = json.load(f)
        count = 0
        for name, entry in saved.items():
            if name not in _gpu_registry:          # only load custom (non-builtin) entries
                _gpu_registry[name] = entry
                count += 1
            elif not _gpu_registry[name].get("builtin"):
                _gpu_registry[name] = entry        # update previously-saved custom entry
                count += 1
        print(f"GPU registry: loaded {count} custom entries from {REGISTRY_FILE}", flush=True)
    except FileNotFoundError:
        print(f"GPU registry: no saved file at {REGISTRY_FILE} — starting with built-ins only", flush=True)
    except Exception as e:
        print(f"GPU registry: WARNING failed to load {REGISTRY_FILE}: {e}", flush=True)

def _save_registry():
    """Persist the full registry (builtin + custom) to disk."""
    try:
        os.makedirs(os.path.dirname(REGISTRY_FILE), exist_ok=True)
        tmp = REGISTRY_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(_gpu_registry, f, indent=2)
        os.replace(tmp, REGISTRY_FILE)             # atomic swap — no partial writes
        print(f"GPU registry: saved {len(_gpu_registry)} entries to {REGISTRY_FILE}", flush=True)
        return True
    except Exception as e:
        print(f"GPU registry: WARNING failed to save {REGISTRY_FILE}: {e}", flush=True)
        return False

# Load persisted custom entries at startup (before serving any requests)
_load_registry()

# ── Benchmark state ──────────────────────────────────────────────────────────
_bench_lock  = threading.Lock()
_bench_state = {"status": "idle", "result": None, "error": None}

SAMPLE_PROMPTS = {
    "tiny":   "What is 2+2?",
    "small":  "Explain what a transformer model is in two sentences.",
    "medium": "Describe the differences between attention mechanisms in modern LLMs, "
              "including multi-head attention, grouped query attention, and multi-query attention.",
    "large":  "You are an AI researcher. Write a detailed technical explanation of how "
              "prefill-decode disaggregation works in large language model serving systems, "
              "covering KV cache layout, memory transfer between GPU types, and the challenges "
              "of routing requests across heterogeneous hardware pools with different attention backends.",
}

# ── KV Codec (numpy simulation with real math) ───────────────────────────────
def kv_codec_convert(seq_len, num_heads=8, head_dim=64, prefill_backend="FLASH_ATTN", decode_backend="FLASHINFER"):
    """
    KV cache layout conversion: LBHNC ↔ LBNHC (axes 2↔3).
    Routes to Go codec server when CODEC_URL is set (Phase 1.5),
    falls back to NumPy CPU when not (Phase 1).
    Returns (codec_ms, bytes_converted, compatible).
    """
    t0 = time.perf_counter()

    if prefill_backend == decode_backend:
        time.sleep(0.0001)
        return (time.perf_counter() - t0) * 1000, 0, True

    layers, batch = 2, 1
    kv = np.random.randn(layers, batch, num_heads, seq_len, head_dim).astype(np.float16)

    # ── Route to Go codec (Phase 1.5) ────────────────────────────────────────
    if _GO_CODEC_AVAILABLE:
        try:
            shape_hdr = f"{layers},{batch},{num_heads},{seq_len},{head_dim}"
            req = Request(
                f"{CODEC_URL}/v1/codec",
                data=kv.tobytes(),
                headers={
                    "Content-Type":      "application/octet-stream",
                    "X-Shape":           shape_hdr,
                    "X-Prefill-Backend": prefill_backend,
                    "X-Decode-Backend":  decode_backend,
                },
                method="POST",
            )
            with urlopen(req, timeout=10) as resp:
                _ = resp.read()   # consume body (transposed bytes)
                go_ms = resp.headers.get("X-Codec-Ms")
            # Use Go's reported timing (excludes HTTP overhead)
            elapsed_ms = float(go_ms) if go_ms else (time.perf_counter() - t0) * 1000
            return elapsed_ms, kv.nbytes, True
        except Exception as e:
            print(f"Go codec call failed ({e}), falling back to NumPy", flush=True)
            # fall through to NumPy

    # ── NumPy CPU fallback (Phase 1) ─────────────────────────────────────────
    if prefill_backend == "FLASH_ATTN" and decode_backend == "FLASHINFER":
        out = np.ascontiguousarray(kv.transpose(0, 1, 3, 2, 4))
        _ = out.sum()
    elif prefill_backend == "FLASHINFER" and decode_backend == "FLASH_ATTN":
        out = np.ascontiguousarray(kv.transpose(0, 1, 3, 2, 4))
        _ = out.sum()
    else:
        time.sleep(0.001)

    return (time.perf_counter() - t0) * 1000, kv.nbytes, True

def kv_codec_mismatch_penalty(seq_len, num_heads=8, head_dim=64):
    """What would happen WITHOUT codec — wrong axis order → corrupted attention."""
    t0 = time.perf_counter()
    layers, batch = 2, 1
    # T4 output in LBHNC layout used directly as LBNHC by L4
    correct   = np.random.randn(layers, batch, num_heads, seq_len, head_dim).astype(np.float16)
    corrupted = correct.reshape(layers, batch, seq_len, num_heads, head_dim)  # wrong reinterpret
    # Compute attention error
    q = np.random.randn(batch, num_heads, 1, head_dim).astype(np.float16)
    # correct path
    k_ok   = correct[0].transpose(0, 1, 2, 3)   # [B,H,T,D]
    # broken path
    k_bad  = corrupted[0].transpose(0, 2, 1, 3)  # still wrong shape interpretation
    try:
        attn_ok  = np.einsum('bhqd,bhtd->bhqt', q.astype(np.float32), k_ok.astype(np.float32))
        attn_bad = np.einsum('bhqd,bhtd->bhqt', q.astype(np.float32), k_bad.astype(np.float32)[:,:,:q.shape[2],:] if k_bad.shape[2] >= q.shape[2] else k_bad.astype(np.float32))
        err = float(np.mean(np.abs(attn_ok - attn_bad)))
    except Exception:
        err = 999.0
    elapsed_ms = (time.perf_counter() - t0) * 1000
    return elapsed_ms, err

# ── vLLM proxy ───────────────────────────────────────────────────────────────
def vllm_complete(base_url, prompt, max_tokens=80, timeout=30, model_id=None):
    """
    Call vLLM — tries /v1/completions first (works for base models),
    then /v1/chat/completions as fallback (instruct models).
    model_id: served model name (e.g. 'prefill-model'), discovered at startup.
    """
    t0 = time.perf_counter()
    mid = model_id or MODEL
    last_err = "no attempt"

    # --- Try 1: legacy text completions (works for base models like Qwen2.5-0.5B) ---
    try:
        comp_payload = json.dumps({
            "model":       mid,
            "prompt":      prompt,
            "max_tokens":  max_tokens,
            "temperature": 0.1,
            "stream":      False,
        }).encode()
        req = Request(
            f"{base_url}/v1/completions",
            data=comp_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=timeout) as resp:
            data = json.load(resp)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        text = data["choices"][0]["text"] if data.get("choices") else ""
        return elapsed_ms, text, None
    except Exception as e1:
        last_err = f"completions:{e1}"
        print(f"vLLM {base_url} /v1/completions failed: {e1}", flush=True)

    # --- Try 2: chat completions (instruct/chat models) ---
    try:
        chat_payload = json.dumps({
            "model":       mid,
            "messages":    [{"role": "user", "content": prompt}],
            "max_tokens":  max_tokens,
            "temperature": 0.1,
            "stream":      False,
        }).encode()
        req2 = Request(
            f"{base_url}/v1/chat/completions",
            data=chat_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req2, timeout=timeout) as resp:
            data = json.load(resp)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        text = data["choices"][0]["message"]["content"] if data.get("choices") else ""
        return elapsed_ms, text, None
    except Exception as e2:
        last_err = f"completions:{last_err} | chat:{e2}"
        print(f"vLLM {base_url} /v1/chat/completions failed: {e2}", flush=True)

    elapsed_ms = (time.perf_counter() - t0) * 1000
    # Both endpoints failed — return a simulated response so the dashboard
    # still shows meaningful codec metrics even when vLLM is unavailable.
    sim_responses = {
        "What is 2+2?": "4",
        "Explain what a transformer model is in two sentences.":
            "A transformer is a neural network architecture that uses self-attention "
            "to weigh relationships between all tokens in a sequence simultaneously. "
            "It underpins most modern LLMs including GPT, BERT, and LLaMA.",
    }
    sim_text = sim_responses.get(prompt, f"[simulated] {prompt[:30]}... (vLLM unavailable: {last_err[:60]})")
    return elapsed_ms, sim_text, f"vLLM unavailable ({last_err[:80]})"

def _run_benchmark():
    """4-part codec benchmark: correctness, perf, mismatch, value_prop."""
    result = {"correctness": {"passed": 0, "total": 0, "tests": []},
              "perf": [], "mismatch": {}, "value_prop": {}}
    try:
        # ── 1a. Correctness ───────────────────────────────────────────────
        tests = []
        L, B, H, T, D = 2, 1, 8, 16, 64

        kv = np.zeros((L, B, H, T, D), dtype=np.float16)
        kv[0, 0, 3, 7, 5] = 1.0
        kv[1, 0, 5, 2, 10] = 2.0

        out = np.ascontiguousarray(kv.transpose(0, 1, 3, 2, 4))

        def chk(name, cond):
            tests.append({"name": name, "pass": bool(cond)})

        chk("shape LBNHC",          out.shape == (L, B, T, H, D))
        chk("element [0,0,7,3,5]",  float(out[0, 0, 7, 3, 5]) == 1.0)
        chk("element [1,0,2,5,10]", float(out[1, 0, 2, 5, 10]) == 2.0)
        chk("zero elsewhere",       float(out[0, 0, 3, 7, 5]) == 0.0)

        back = np.ascontiguousarray(out.transpose(0, 1, 3, 2, 4))
        chk("roundtrip lossless",   np.allclose(back, kv))

        noop = np.ascontiguousarray(kv.copy())
        chk("no-op preserves shape",  noop.shape == kv.shape)
        chk("no-op preserves values", np.allclose(noop, kv))

        kv32 = kv.astype(np.float32)
        out32 = np.ascontiguousarray(kv32.transpose(0, 1, 3, 2, 4))
        back32 = np.ascontiguousarray(out32.transpose(0, 1, 3, 2, 4))
        chk("float32 roundtrip", np.allclose(back32, kv32))

        passed = sum(1 for t in tests if t["pass"])
        result["correctness"] = {"passed": passed, "total": len(tests), "tests": tests}

        # ── 1b. Performance ───────────────────────────────────────────────
        perf_rows = []
        for seq_len in [64, 128, 256, 512, 1024, 2048]:
            for num_heads in [8, 16, 32]:
                for head_dim in [64, 128]:
                    layers, batch = 2, 1
                    kv_t = np.random.randn(layers, batch, num_heads, seq_len, head_dim).astype(np.float16)
                    for _ in range(5):
                        np.ascontiguousarray(kv_t.transpose(0, 1, 3, 2, 4)).sum()
                    times = []
                    for _ in range(30):
                        t0 = time.perf_counter()
                        out_t = np.ascontiguousarray(kv_t.transpose(0, 1, 3, 2, 4))
                        out_t.sum()
                        times.append((time.perf_counter() - t0) * 1000)
                    times.sort()
                    p50 = times[len(times) // 2]
                    p90 = times[int(len(times) * 0.9)]
                    p99 = times[int(len(times) * 0.99)]
                    nbytes = kv_t.nbytes
                    tput = (nbytes / (p50 / 1000)) / 1e9 if p50 > 0 else 0
                    perf_rows.append({
                        "seq_len": seq_len, "num_heads": num_heads, "head_dim": head_dim,
                        "p50_ms": round(p50, 3), "p90_ms": round(p90, 3), "p99_ms": round(p99, 3),
                        "throughput_gbs": round(tput, 2),
                    })
        result["perf"] = perf_rows

        # ── 1c. Mismatch Proof ────────────────────────────────────────────
        rng = np.random.default_rng(42)
        seq_len, num_heads, head_dim = 32, 4, 32
        layers, batch = 2, 1
        kv_lbhnc = rng.standard_normal((layers, batch, num_heads, seq_len, head_dim)).astype(np.float32)
        kv_lbnhc_correct = np.ascontiguousarray(kv_lbhnc.transpose(0, 1, 3, 2, 4))
        kv_lbnhc_broken  = kv_lbhnc.reshape(layers, batch, seq_len, num_heads, head_dim)
        q = rng.standard_normal((batch, num_heads, 1, head_dim)).astype(np.float32)
        scale = head_dim ** -0.5

        def attn_scores(kv_b):
            k = kv_b[0].transpose(0, 2, 1, 3)
            return np.einsum('bhqd,bhtd->bhqt', q, k) * scale

        scores_ok  = attn_scores(kv_lbnhc_correct)
        scores_bad = attn_scores(kv_lbnhc_broken)
        mse = float(np.mean((scores_ok - scores_bad) ** 2))
        top_ok  = int(np.argmax(scores_ok[0, 0, 0]))
        top_bad = int(np.argmax(scores_bad[0, 0, 0]))
        result["mismatch"] = {
            "mse_without_codec": round(mse, 4),
            "mse_with_codec": 0.0,
            "top_token_correct": top_ok,
            "top_token_corrupted": top_bad,
            "verdict": "CORRUPTED" if mse > 0.01 else "OK",
        }

        # ── 1d. Value Proposition ─────────────────────────────────────────
        ref_row = next((r for r in perf_rows
                        if r["seq_len"] == 512 and r["num_heads"] == 16 and r["head_dim"] == 128), None)
        codec_p50 = ref_row["p50_ms"] if ref_row else 1.8
        prefill_ms, decode_ms = 16.5, 139.0
        total_ms = prefill_ms + codec_p50 + decode_ms
        codec_tax = round(codec_p50 / total_ms * 100, 2)

        t4_hr, l4_hr = 0.526, 0.80
        nodes = 100
        a_cost_hr = nodes * l4_hr
        b_cost_hr = (nodes // 2) * t4_hr + (nodes // 2) * l4_hr
        savings_hr = round(a_cost_hr - b_cost_hr, 2)
        result["value_prop"] = {
            "scenario_a_cost_hr":    round(a_cost_hr, 2),
            "scenario_a_cost_month": round(a_cost_hr * 720),
            "scenario_b_cost_hr":    round(b_cost_hr, 2),
            "scenario_b_cost_month": round(b_cost_hr * 720),
            "savings_hr":            savings_hr,
            "savings_month":         round(savings_hr * 720),
            "codec_p50_ms":          codec_p50,
            "codec_tax_pct":         codec_tax,
            "nodes":                 nodes,
        }

        with _bench_lock:
            _bench_state["status"] = "done"
            _bench_state["result"] = result
            _bench_state["error"]  = None

    except Exception as e:
        import traceback as tb
        with _bench_lock:
            _bench_state["status"] = "error"
            _bench_state["result"] = None
            _bench_state["error"]  = str(e) + "\n" + tb.format_exc()

def check_health(base_url, timeout=3):
    try:
        with urlopen(f"{base_url}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False

# ── HTTP Handler ─────────────────────────────────────────────────────────────
class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        print(f"[{self.client_address[0]}] {fmt % args}", flush=True)

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", len(data))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def _body(self):
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n)) if n else {}

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,DELETE,OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        p = urlparse(self.path).path
        if p == "/api/status":
            self._send(200, {
                "t4_healthy":    check_health(T4_URL),
                "l4_healthy":    check_health(L4_URL),
                "config":        _config,
                "history_len":   len(_history),
                "codec_engine":        _codec_engine,
                "codec_url":           CODEC_URL or None,
                "go_codec_up":         _GO_CODEC_AVAILABLE,
                "go_codec_external_url": CODEC_EXTERNAL_URL or None,
                "topology": {
                    "prefill": {
                        "gpu":     "NVIDIA T4",
                        "node":    "ip-10-0-17-69",
                        "backend": _config["prefill_backend"],
                        "layout":  "LBHNC [L,B,H,T,D]",
                        "model":   f"{MODEL} (as {T4_MODEL})",
                        "url":     T4_URL,
                    },
                    "decode": {
                        "gpu":     "NVIDIA L4",
                        "node":    "ip-10-0-5-170",
                        "backend": _config["decode_backend"],
                        "layout":  "LBNHC [L,B,T,H,D]",
                        "model":   f"{MODEL} (as {L4_MODEL})",
                        "url":     L4_URL,
                    },
                },
            })
        elif p == "/api/history":
            with _lock:
                self._send(200, list(_history))
        elif p == "/api/benchmark":
            with _bench_lock:
                self._send(200, dict(_bench_state))
        elif p == "/api/gpu-registry":
            with _registry_lock:
                reg = dict(_gpu_registry)
            # Also report whether the file exists and when it was last written
            persist_info = {"file": REGISTRY_FILE, "persisted_at": None, "size_bytes": None}
            try:
                st = os.stat(REGISTRY_FILE)
                persist_info["persisted_at"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))
                persist_info["size_bytes"]   = st.st_size
            except FileNotFoundError:
                pass
            self._send(200, {"registry": reg, "persist": persist_info})
        elif p in ("/", "/index.html"):
            try:
                html = open("/app/dashboard.html", "rb").read()
            except FileNotFoundError:
                html = b"<h1>Dashboard not found</h1>"
            self._send(200, html, "text/html")
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            self._do_POST_inner()
        except Exception as e:
            traceback.print_exc()
            try:
                self._send(500, {"error": str(e), "traceback": traceback.format_exc()})
            except Exception:
                pass

    def _do_POST_inner(self):
        p = urlparse(self.path).path
        body = self._body()
        print(f"POST {p} body={body}", flush=True)

        if p == "/api/config":
            with _lock:
                _config.update({k: v for k, v in body.items() if k in _config})
            self._send(200, {"ok": True, "config": _config})

        elif p == "/api/request":
            size   = body.get("size", "small")
            prompt = body.get("prompt") or SAMPLE_PROMPTS.get(size, SAMPLE_PROMPTS["small"])
            seq_len = {"tiny": 10, "small": 50, "medium": 150, "large": 400}.get(size, 50)

            with _lock:
                cfg = dict(_config)

            result = {
                "id":        int(time.time() * 1000),
                "ts":        time.strftime("%H:%M:%S"),
                "size":      size,
                "prompt":    prompt[:80] + ("…" if len(prompt) > 80 else ""),
                "codec_on":  cfg["codec_enabled"],
                "prefill_backend": cfg["prefill_backend"],
                "decode_backend":  cfg["decode_backend"],
            }

            # ── Prefill on T4 ──────────────────────────────────────────────
            # First request may warm up GPU — allow 90s
            prefill_ms, prefill_text, prefill_err = vllm_complete(
                T4_URL, prompt, max_tokens=1, timeout=90, model_id=T4_MODEL
            )
            result["prefill_ms"]  = round(prefill_ms, 1)
            result["prefill_ok"]  = prefill_err is None
            result["prefill_err"] = prefill_err

            # ── Codec conversion ───────────────────────────────────────────
            if cfg["codec_enabled"]:
                codec_ms, codec_bytes, codec_ok = kv_codec_convert(
                    seq_len,
                    prefill_backend=cfg["prefill_backend"],
                    decode_backend=cfg["decode_backend"],
                )
                result["codec_ms"]    = round(codec_ms, 3)
                result["codec_bytes"] = codec_bytes
                result["codec_ok"]    = codec_ok
                result["codec_err"]   = None
            else:
                # Without codec — show corruption penalty
                codec_ms, attn_err = kv_codec_mismatch_penalty(seq_len)
                result["codec_ms"]    = 0
                result["codec_bytes"] = 0
                result["codec_ok"]    = False
                result["codec_err"]   = f"KV layout mismatch: attention error={attn_err:.4f} (output corrupted)"

            # ── Decode on L4 ───────────────────────────────────────────────
            decode_ms, decode_text, decode_err = vllm_complete(
                L4_URL, prompt, max_tokens=60, timeout=90, model_id=L4_MODEL
            )
            result["decode_ms"]  = round(decode_ms, 1)
            result["decode_ok"]  = decode_err is None
            result["decode_err"] = decode_err
            result["response"]   = decode_text.strip() if not decode_err else f"[error: {decode_err[:100]}]"
            result["total_ms"]   = round(result["prefill_ms"] + result.get("codec_ms", 0) + result["decode_ms"], 1)

            with _lock:
                _history.appendleft(result)

            self._send(200, result)

        elif p == "/api/benchmark/run":
            with _bench_lock:
                if _bench_state["status"] == "running":
                    self._send(200, {"ok": False, "msg": "already running"})
                    return
                _bench_state["status"] = "running"
                _bench_state["result"] = None
                _bench_state["error"]  = None
            threading.Thread(target=_run_benchmark, daemon=True).start()
            self._send(200, {"ok": True, "msg": "benchmark started"})

        elif p == "/api/gpu-registry":
            # Register or update a GPU entry.
            # Required fields: name, vendor, arch, backend, layout, axes
            # Optional:        vllm_flag
            name = str(body.get("name", "")).strip().upper()
            if not name:
                self._send(400, {"ok": False, "error": "name is required"})
                return
            required = ["vendor", "backend", "layout"]
            missing = [f for f in required if not body.get(f)]
            if missing:
                self._send(400, {"ok": False, "error": f"missing fields: {missing}"})
                return
            # Validate backend
            known_backends = {"FLASH_ATTN", "FLASHINFER", "HABANA_ATTN", "CUSTOM"}
            backend = str(body["backend"]).upper()
            if backend not in known_backends:
                self._send(400, {"ok": False, "error": f"unknown backend '{backend}'. valid: {sorted(known_backends)}"})
                return
            entry = {
                "vendor":    str(body.get("vendor", "")).strip(),
                "arch":      str(body.get("arch", "")).strip(),
                "backend":   backend,
                "layout":    str(body.get("layout", "")).strip().upper(),
                "axes":      str(body.get("axes", "")).strip(),
                "vllm_flag": str(body.get("vllm_flag", "")).strip(),
                "builtin":   False,   # all dashboard-registered GPUs are custom
            }
            with _registry_lock:
                existed = name in _gpu_registry
                _gpu_registry[name] = entry
                reg_snapshot = dict(_gpu_registry)
            action = "updated" if existed else "registered"
            print(f"GPU registry: {action} '{name}' → {entry}", flush=True)
            saved = _save_registry()
            self._send(200, {"ok": True, "action": action, "name": name, "entry": entry,
                             "registry": reg_snapshot, "persisted": saved,
                             "saved_to": REGISTRY_FILE if saved else None})

        elif p == "/api/codec/engine":
            # Switch codec engine: {"engine": "go"} or {"engine": "numpy"}
            # Scales kv-codec-go-server deployment up (1) or down (0).
            global _GO_CODEC_AVAILABLE, _codec_engine
            target = str(body.get("engine", "")).lower().strip()
            if target not in ("go", "numpy"):
                self._send(400, {"ok": False, "error": "engine must be 'go' or 'numpy'"})
                return
            replicas = 1 if target == "go" else 0
            ok, msg = _scale_go_codec(replicas)
            if not ok:
                self._send(500, {"ok": False, "error": f"scale failed: {msg}"})
                return
            if target == "numpy":
                with _engine_lock:
                    _GO_CODEC_AVAILABLE = False
                    _codec_engine = "numpy"
                print(f"Codec engine switched to NUMPY (Go codec scaled to 0)", flush=True)
                self._send(200, {"ok": True, "engine": "numpy", "go_codec_up": False,
                                 "message": "Go codec scaled down — Python NumPy active"})
            else:
                # Give Go pod a moment to start before probing
                time.sleep(2)
                probe_ok = _probe_go_codec()
                with _engine_lock:
                    _GO_CODEC_AVAILABLE = probe_ok
                    _codec_engine = "go" if probe_ok else "numpy"
                print(f"Codec engine switch to GO: probe={'OK' if probe_ok else 'PENDING'}", flush=True)
                self._send(200, {"ok": True, "engine": _codec_engine,
                                 "go_codec_up": probe_ok,
                                 "message": "Go codec scaled up" + (" — active" if probe_ok else " — starting, retry in a few seconds")})

        elif p == "/api/gpu-registry/delete":
            name = str(body.get("name", "")).strip().upper()
            if not name:
                self._send(400, {"ok": False, "error": "name is required"})
                return
            with _registry_lock:
                entry = _gpu_registry.get(name)
                if not entry:
                    self._send(404, {"ok": False, "error": f"GPU '{name}' not in registry"})
                    return
                if entry.get("builtin"):
                    self._send(400, {"ok": False, "error": f"Cannot delete built-in GPU '{name}'"})
                    return
                del _gpu_registry[name]
                remaining = dict(_gpu_registry)
            print(f"GPU registry: deleted '{name}'", flush=True)
            saved = _save_registry()
            self._send(200, {"ok": True, "deleted": name, "registry": remaining,
                             "persisted": saved, "saved_to": REGISTRY_FILE if saved else None})

        else:
            self._send(404, {"error": "not found"})

if __name__ == "__main__":
    print(f"KV-Codec demo server starting on port {PORT}")
    print(f"  T4 (prefill): {T4_URL}")
    print(f"  L4 (decode) : {L4_URL}")
    srv = HTTPServer(("0.0.0.0", PORT), Handler)
    srv.serve_forever()
