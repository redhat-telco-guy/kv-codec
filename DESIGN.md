# kv-codec — Design Document

> This document captures what is built today, what we learned, and what comes next.
> It is the shared reference for anyone contributing to or integrating this project.

---

## 1. The Problem We Are Solving

In disaggregated LLM inference, one GPU runs the prefill (reads the prompt, builds KV cache) and a different GPU runs the decode (generates tokens using that KV cache). This is called P/D disaggregation and it improves hardware utilisation significantly.

**It only works today if both GPUs are from the same vendor.**

Each GPU vendor stores KV cache bytes differently in memory. If the prefill runs on NVIDIA and the decode runs on Intel Gaudi, the decode GPU reads the bytes in the wrong order and produces wrong output. No error is thrown. No warning is raised. The model just gives bad answers silently.

This is the gap kv-codec fills.

---

## 2. What We Know From Investigating the Source Code

Before writing the design, we checked the actual kernel source code for each vendor. Here is what we found:

**NVIDIA and AMD legacy (paged-attn) use the same byte layout.**

Both use `x = 16 // element_size` which gives x=8 for bf16. The KV bytes from an NVIDIA GPU are byte-compatible with an AMD GPU using the paged-attn kernel. The barrier between them is a software policy in NIXL — it checks "are your attention backends the same?" and refuses to connect CUDA with ROCm/HIP. This is a policy problem, not a byte problem.

**vLLM v1 changes AMD's default backend — and its byte layout.**

vLLM v1 uses ROCM_ATTN as the default AMD backend. ROCM_ATTN uses a different memory layout from the old paged-attn kernel:
- Old paged-attn AMD: K `[H, D/x, T, x]`, V `[H, D, T]` — tiled, same as NVIDIA
- ROCM_ATTN (vLLM v1): K `[H, T, D]`, V `[H, T, D]` — un-tiled, same as Intel Gaudi

This means: an NVIDIA prefill node talking to an AMD decode node running vLLM v1 **needs the codec** — the layouts differ. This is a new gap created by vLLM v1's backend change.

**The real byte incompatibility is GPU↔Gaudi, and now also NVIDIA↔AMD v1.**

Gaudi stores KV in plain rows `[H, T, D]`. NVIDIA stores it in tiled format `[H, D/8, T, 8]`. These are genuinely different. AMD in vLLM v1 also stores `[H, T, D]`, so NVIDIA↔AMD v1 also needs translation.

Interestingly: **AMD ROCM_ATTN and Intel Gaudi have byte-identical per-block layouts.** Transferring KV between them still requires a descriptor update (different VendorClass) but the bytes are the same — a fast path with no byte copying.

**vLLM v1 has many AMD backends — 6 of them, only ROCM_ATTN layout confirmed.**

From `vllm/v1/attention/backends/`:
- `rocm_attn.py` — ROCM_ATTN — LHBNC un-tiled layout, **confirmed**
- `rocm_aiter_fa.py` — ROCM_AITER_FA — AMD AITER Flash Attention, layout unconfirmed
- `rocm_aiter_unified_attn.py` — ROCM_AITER_UNIFIED_ATTN — layout unconfirmed
- `rocm_octave_attn.py` — ROCM_OCTAVE_ATTN — layout unconfirmed
- `rocm_rdna_attn.py` — ROCM_RDNA_ATTN — consumer RDNA GPUs, layout unconfirmed
- `rocm_segmented_attn.py` — ROCM_SEGMENTED_ATTN — layout unconfirmed

**Intel Xe GPU (Data Center GPU Max) exists in vLLM v1 but layout is unverified.**

`vllm/v1/attention/backends/xpu_attn.py` (get_name() = "XPU_ATTN") exists. This covers Intel Data Center GPU Max (Ponte Vecchio / PVC) using IPEX. The layout has not been read from source. Working hypothesis: `[H, T, D]` like Gaudi, since IPEX favors contiguous memory. Must verify before production use.

**P/D disaggregation kicks in at 8 uncached tokens** (not ~1000 as commonly assumed). This means the codec is relevant for nearly every real request, not just long documents.

**Summary of what actually needs translating:**

| Pair | Needs codec? | Reason |
|------|-------------|--------|
| NVIDIA ↔ AMD (vLLM v0, paged-attn) | No bytes, yes descriptor | Same byte layout; NIXL policy blocks handshake |
| NVIDIA ↔ AMD ROCM_ATTN (vLLM v1) | **Yes** | Different byte layout: tiled vs un-tiled |
| NVIDIA ↔ Intel Gaudi | Yes | Genuine byte incompatibility |
| AMD ROCM_ATTN ↔ Intel Gaudi | Descriptor only | Bytes identical; different VendorClass |
| AMD ROCM_ATTN ↔ AMD paged-attn | Yes | Different byte layout within same vendor |
| NVIDIA ↔ Intel Xe GPU | Unknown | Layout not yet verified |

The codec handles all these cases. For AMD ROCM_ATTN ↔ Gaudi it fast-paths (bytes identical, just updates descriptor). For NVIDIA ↔ AMD ROCM_ATTN it translates tile↔untile.

---

## 3. What Is Built Today

The Go library is small — about 615 lines of production code. It is tested and working.

```
pkg/kvcodec/
  descriptor.go     — KVLayout struct (the descriptor that travels with every block)
  codec.go          — Reformat() — the main API
  vendor_nvidia.go  — NVIDIA Ampere/Hopper encode/decode
  vendor_amd.go     — AMD CDNA2/CDNA3 encode/decode
  vendor_intel.go   — Intel Gaudi2/Gaudi3 encode/decode
  dtype.go          — bf16/fp16/fp8/fp32 byte conversion
  codec_test.go     — 174 tests covering all vendor pairs
```

**The core API is three functions:**

```go
// Does this block need translating at all?
Compatible(src, dst KVLayout) bool

// Translate bytes from src layout to dst layout
Reformat(block KVBlock, dst KVLayout) (KVBlock, error)

// Every KV block carries this — tells the codec what format the bytes are in
type KVLayout struct {
    VendorClass   string  // "nvidia-ampere", "amd-cdna3", "intel-gaudi2" ...
    Dtype         string  // "bf16", "fp16", "fp8", "fp32"
    NumKVHeads    int
    HeadDim       int
    BlockSize     int
    AttentionType string
}
```

**Test results (OCP cluster, AWS us-east-2):**
- 60 roundtrip tests — all 6 vendors × 5 model configs × 2 dtypes
- 90 cross-vendor tests — all 9 directional pairs
- Stability, idempotency, attention output preservation, fast path, error handling
- All 174 passing

---

## 4. The Full Target Architecture

This is the system we are building toward. The codec sits between the prefill and decode workers.

```mermaid
flowchart TD
    ROUTER["llm-d Router\nhetero-pd-decider\nknows GPU type of every worker\npicks prefill + decode\nemits src_layout + dst_layout"]

    P1["Prefill worker\nNVIDIA A100\nruns vLLM\nproduces KV bytes + descriptor"]
    P2["Prefill worker\nAMD MI300X\nruns vLLM\nproduces KV bytes + descriptor"]

    SIDECAR["kv-codec sidecar\non every decode pod\n\n① receive KV bytes + descriptor\n② Compatible? → pass through\n③ Not compatible? → Reformat()\n④ write to shared memory"]

    D1["Decode worker\nNVIDIA H100"]
    D2["Decode worker\nIntel Gaudi2"]

    ROUTER -->|"assign prefill"| P1 & P2
    ROUTER -->|"assign decode + layout pair"| SIDECAR
    P1 & P2 -->|"KV bytes + descriptor"| SIDECAR
    SIDECAR -->|"bytes in correct format"| D1 & D2

    style SIDECAR fill:#0d1a3a,stroke:#58a6ff,color:#a5d6ff
    style ROUTER fill:#1a1a3a,stroke:#bc8cff,color:#d2a8ff
```

**The sidecar is the deployment unit.** It runs as a container alongside vLLM in the decode pod. No changes to vLLM are required. It intercepts KV bytes arriving over NIXL, reformats them if needed, and writes the result to shared memory that vLLM reads.

---

## 5. Layout Auto-Discovery — No Manual Config

The sidecar should never need manual configuration of the KV layout. Here is how it discovers it automatically, with three fallback layers:

```mermaid
flowchart TD
    BLOCK["KV block arrives at sidecar"]
    D1{"Descriptor\nattached to block?"}
    HOT["Use descriptor layout\nzero overhead — this is the hot path"]
    D2{"vLLM API\naccessible?"}
    API["Query vLLM HTTP API\nderive layout from dtype + version\none HTTP call at startup only"]
    D3{"KV_VENDOR_CLASS\nenv var set?"}
    ENV["Use operator-injected\nstatic layout from env var"]
    FAIL["Refuse block\nlog alert\nnever guess"]

    BLOCK --> D1
    D1 -->|"YES"| HOT
    D1 -->|"NO"| D2
    D2 -->|"YES"| API
    D2 -->|"NO"| D3
    D3 -->|"YES"| ENV
    D3 -->|"NO"| FAIL

    style HOT fill:#1a3a1a,stroke:#3fb950,color:#3fb950
    style FAIL fill:#3d1414,stroke:#f85149,color:#f85149
```

**Layer 1 — Descriptor (hot path, 99% of traffic)**
Every KV block carries a descriptor stamped by the prefill worker. The sidecar reads it and knows immediately what format the bytes are in. Zero API calls, zero overhead.

**Layer 2 — vLLM API query (startup only)**
At startup, the sidecar calls the vLLM HTTP API once (`GET /v1/models`, `GET /version`). It derives the layout from dtype and vLLM version. This runs once — not on every block.

**Layer 3 — Env var (backstop)**
The operator injects `KV_VENDOR_CLASS=nvidia-ampere` into the pod spec, derived from the node's GPU label. Always present. Used if the API is unreachable.

**When the sidecar re-runs the check:**
- At startup (once)
- When vLLM restarts — detected via health poll every 30 seconds
- When vLLM version changes — detected by comparing `/version` response
- NOT on every block — that would destroy performance

**What happens if vLLM changes its kernel in a new version:**

```
vLLM 0.7.0 ships with different x factor
              ↓
Sidecar detects vLLM version change via health poll
              ↓
Re-runs startup check → queries vLLM API → derives new x factor
              ↓
Runs shadow validation: encode known block → reformat → check attention output
  Pass → update layout silently, log the change
  Fail → alert immediately, refuse KV forwarding until resolved
```

**New GPU from known vendor (e.g. NVIDIA Blackwell):**
If Blackwell runs vLLM and uses one of the two known layout patterns (tiled K + transposed V, or canonical rows), the sidecar derives the layout from the shape automatically. No code change.

**Genuinely new layout pattern:**
Codec refuses with a clear message: "unknown layout pattern detected, shadow validation failed." A human adds one Go file with two functions — once, forever. This is a rare event tied to a genuinely novel GPU architecture, not routine maintenance.

---

## 6. Adaptive CPU/GPU Dispatch

The codec currently runs on CPU. For short contexts this is fast enough. For long documents the CPU is too slow and the work should move to a GPU kernel.

The right path is chosen automatically based on block size in bytes:

```mermaid
flowchart TD
    IN["Reformat request"]
    CMP{"Same layout?"}
    FP["Return immediately — ~21ns"]
    SZ{"Block size?"}
    CPU1["CPU goroutine pool\nalways — kernel launch\nnot worth it here"]
    CHECK{"CPU pool\nbacked up?"}
    CPU2["CPU goroutine pool"]
    GPU["GPU kernel\nbatched dispatch"]
    BP["Backpressure to router\nslow down P/D assignment rate"]

    IN --> CMP
    CMP -->|"YES"| FP
    CMP -->|"NO"| SZ
    SZ -->|"< 512 KB"| CPU1
    SZ -->|"> 8 MB"| GPU
    SZ -->|"medium"| CHECK
    CHECK -->|"free"| CPU2
    CHECK -->|"backed up"| GPU
    CPU1 & CPU2 & GPU -->|"both queues full"| BP

    style FP fill:#1a3a1a,stroke:#3fb950,color:#3fb950
    style GPU fill:#0d1a3a,stroke:#58a6ff,color:#a5d6ff
```

**Expected latency** (Llama-3, 8 KV heads, 128 head-dim, bf16):

| Context | Block size | CPU | GPU | Decision |
|---------|-----------|-----|-----|---------|
| 8 tokens (P/D minimum) | 32 KB | ~0.3ms | — | CPU always |
| 500 tokens | 2 MB | ~20ms | ~0.6ms | CPU (if free) |
| 4K tokens | 16 MB | ~160ms | ~5ms | GPU |
| 32K tokens | 128 MB | ~1.3s | ~42ms | GPU only practical |

**Burst handling:**
When many requests arrive at once, the medium-sized ones spill to the GPU if the CPU pool is backed up. The GPU side collects multiple jobs into one kernel dispatch (micro-batching) — amortising the kernel launch cost across the whole burst.

If both CPU and GPU are saturated, backpressure propagates to the router, which slows down P/D assignment. The system self-regulates rather than queuing invisibly.

---

## 7. What Changes Are Needed in llm-d

Three additions — none require changing vLLM:

**Change 1 — hetero-pd-decider emits layout pair**

PR #4036 already knows each worker's GPU type. It needs to also emit the KVLayout for src and dst alongside the routing decision:

```go
// In hetero-pd-decider, after selecting workers:
prefillLayout := kvcodec.LayoutFromNodeLabel(prefillWorker.GPULabel, modelConfig)
decodeLayout  := kvcodec.LayoutFromNodeLabel(decodeWorker.GPULabel,  modelConfig)
routingDecision.PrefillLayout = prefillLayout
routingDecision.DecodeLayout  = decodeLayout
```

**Change 2 — Pod annotation for layout**

The operator sets one annotation on each vLLM pod, derived from the node GPU label:
```yaml
annotations:
  kv-codec/layout: "nvidia-ampere"
```

The sidecar reads this as its Layer 3 fallback.

**Change 3 — KV transfer path calls the codec**

Wherever KV bytes are forwarded from prefill to decode, add:
```go
if !kvcodec.Compatible(srcLayout, dstLayout) {
    block, err = kvcodec.Reformat(block, dstLayout)
}
```

This is the only code change in the data path.

---

## 8. What We Are Building — Phased Plan

### Phase 1 — Layout auto-discovery (next)

Build the sidecar's startup check. Specifically:
- `LayoutFromVLLMAPI(addr string)` — query vLLM HTTP, derive layout
- `ShadowValidate(layout KVLayout, vllmAddr string) error` — encode known block, check attention output
- Health watcher — poll vLLM every 30s, re-run checks on restart
- Prometheus metrics: `kv_codec_layout_verified`, `kv_codec_x_factor`, `kv_codec_last_validated_timestamp`

No GPU kernel needed yet. This runs fully on CPU.

### Phase 2 — llm-d integration

Wire the codec into the llm-d routing path:
- Extend hetero-pd-decider to emit layout pair (small addition to PR #4036 work)
- Add pod annotation spec to operator
- Add `Compatible()` / `Reformat()` call in KV transfer path
- Sidecar container spec (Containerfile + deployment YAML)

### Phase 3 — Adaptive CPU/GPU dispatch

Build the dispatcher:
- CPU goroutine pool with queue depth tracking
- GPU kernel for K and V reformat (CUDA + ROCm)
- Micro-batching for bursts
- Backpressure signal to router
- Metrics for queue depth and latency by size bucket

### Phase 4 — vLLM PR (NVIDIA↔AMD policy fix)

Open a focused PR to vLLM/NIXL allowing the CUDA↔ROCm handshake. The finding: AMD and NVIDIA use byte-identical KV layouts in vLLM. The barrier is a policy check, not a byte incompatibility. With the layout descriptor carried on every block, the codec can verify compatibility at the byte level even when backends differ.

---

## 9. Metrics We Will Expose

```
kv_codec_layout_verified{vendor, vllm_version}   gauge  — 1=ok, 0=alert
kv_codec_x_factor{vendor, dtype}                 gauge  — actual x factor in use
kv_codec_last_validated_timestamp                gauge  — when last shadow test ran
kv_codec_path_total{path}                        counter — fast/cpu/gpu
kv_codec_reformat_latency_ms{size_bucket}        histogram
kv_codec_cpu_queue_depth                         gauge
kv_codec_gpu_queue_depth                         gauge
kv_codec_gpu_batch_size                          histogram
```

If `kv_codec_layout_verified` drops to 0, a Prometheus alert fires. The operator knows immediately which vendor + vLLM version caused the mismatch.

---

## 10. What We Are NOT Solving

To keep scope clear:

- **We are not replacing NIXL.** NIXL moves bytes over the network. The codec reformats them. They are complementary.
- **We are not building a new attention kernel.** The GPU reformat kernel shuffles bytes in memory — it is not an attention kernel.
- **We are not solving NVIDIA↔AMD today.** The bytes are compatible. The fix is a vLLM policy PR. The codec handles this via the zero-cost fast path.
- **We are not supporting non-vLLM inference stacks** in Phase 1-3. Custom stacks can add a vendor file, but discovery requires vLLM's API.

---

## 11. Open Questions

| Question | Current thinking |
|----------|-----------------|
| Does NVIDIA Blackwell change the x factor? | Unknown — needs validation when Blackwell vLLM support ships |
| Does FlashAttention 3 on H100 use a different layout than PagedAttention? | Possibly — needs investigation, may need separate vendor entry |
| What is the right micro-batch window for GPU dispatch? | 500µs is a starting estimate — needs tuning from real traffic |
| Should the sidecar run as a separate process or in-process with the KV transfer agent? | Separate process (safer, no vLLM code changes) for now |
