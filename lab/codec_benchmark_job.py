#!/usr/bin/env python3
"""
codec_benchmark_job.py — KV-Codec Correctness + Performance Benchmark
=======================================================================
Runs as an OCP Job (CPU-only, pure numpy).  Tests:
  1a. Correctness  — exact element-position checks + roundtrip
  1b. Performance  — P50/P90/P99 sweep across seq_len × heads × head_dim
  1c. Mismatch Proof — MSE divergence without codec vs with codec
  1d. Value Proposition — cost analysis for heterogeneous GPU pool

Exit 0 = all correctness tests PASS
Exit 1 = one or more FAIL
"""

import sys
import time
import math
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Core Codec — mirrors the Go implementation
# Layout LBHNC: [Layer, Batch, Head, Token,  Dim]  — FLASH_ATTN (T4, A10G)
# Layout LBNHC: [Layer, Batch, Token, Head,  Dim]  — FLASHINFER (L4, A100, H100)
# Conversion: transpose axes 2 ↔ 3
# ─────────────────────────────────────────────────────────────────────────────

LBHNC = "LBHNC"   # FLASH_ATTN
LBNHC = "LBNHC"   # FLASHINFER

def codec_convert(tensor: np.ndarray, src_layout: str, dst_layout: str):
    """
    Convert KV cache tensor between layouts.
    Returns (converted_tensor, codec_applied: bool)
    """
    if src_layout == dst_layout:
        return tensor.copy(), False          # no-op — same layout
    if src_layout == LBHNC and dst_layout == LBNHC:
        # [L,B,H,T,D] → [L,B,T,H,D]: swap axes 2 and 3
        return np.ascontiguousarray(tensor.transpose(0, 1, 3, 2, 4)), True
    if src_layout == LBNHC and dst_layout == LBHNC:
        # [L,B,T,H,D] → [L,B,H,T,D]: swap axes 2 and 3 (inverse)
        return np.ascontiguousarray(tensor.transpose(0, 1, 3, 2, 4)), True
    # Unknown layout pair — passthrough
    return tensor.copy(), False

def make_kv_lbhnc(L=2, B=1, H=8, T=64, D=64, dtype=np.float16, seed=42):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((L, B, H, T, D)).astype(dtype)

# ─────────────────────────────────────────────────────────────────────────────
# 1a. CORRECTNESS SUITE
# ─────────────────────────────────────────────────────────────────────────────

TESTS_PASSED = []
TESTS_FAILED = []

def check(name: str, cond: bool, detail: str = ""):
    if cond:
        TESTS_PASSED.append(name)
        print(f"  PASS  {name}")
    else:
        TESTS_FAILED.append(name)
        print(f"  FAIL  {name}  {detail}")

def run_correctness():
    print("=" * 70)
    print("1a. CORRECTNESS SUITE")
    print("=" * 70)

    L, B, H, T, D = 2, 1, 8, 16, 64

    # ── Test 1: LBHNC → LBNHC: specific element positions ──────────────────
    kv = make_kv_lbhnc(L=L, B=B, H=H, T=T, D=D, dtype=np.float32)
    # kv[l, b, h, t, d]  original
    out, applied = codec_convert(kv, LBHNC, LBNHC)
    # After transpose(0,1,3,2,4): out[l, b, t, h, d] = kv[l, b, h, t, d]
    for l in range(L):
        for h in range(min(H, 3)):
            for t in range(min(T, 3)):
                expected = kv[l, 0, h, t, 7]       # pick d=7
                got      = out[l, 0, t, h, 7]
                if not math.isclose(float(expected), float(got), rel_tol=1e-5):
                    check("element_positions_LBHNC_to_LBNHC", False,
                          f"kv[{l},0,{h},{t},7]={expected:.4f} != out[{l},0,{t},{h},7]={got:.4f}")
                    break
            else:
                continue
            break
        else:
            continue
        break
    else:
        check("element_positions_LBHNC_to_LBNHC", True)

    check("codec_applied_flag_LBHNC_to_LBNHC", applied)
    check("output_shape_LBHNC_to_LBNHC", out.shape == (L, B, T, H, D),
          f"got {out.shape}")
    check("output_contiguous", out.flags['C_CONTIGUOUS'])

    # ── Test 2: Roundtrip — LBHNC → LBNHC → LBHNC ──────────────────────────
    kv_f16 = make_kv_lbhnc(L=L, B=B, H=H, T=T, D=D, dtype=np.float16)
    mid, _ = codec_convert(kv_f16, LBHNC, LBNHC)
    back, _ = codec_convert(mid, LBNHC, LBHNC)
    check("roundtrip_lossless_float16",
          np.array_equal(kv_f16, back),
          f"max_diff={np.max(np.abs(kv_f16.astype(np.float32) - back.astype(np.float32)))}")

    # ── Test 3: same→same no-op ──────────────────────────────────────────────
    kv2 = make_kv_lbhnc(L=L, B=B, H=H, T=T, D=D)
    noop, applied_noop = codec_convert(kv2, LBHNC, LBHNC)
    check("noop_same_layout_applied_false", not applied_noop)
    check("noop_same_layout_data_unchanged", np.array_equal(kv2, noop))

    noop2, applied_noop2 = codec_convert(kv2, LBNHC, LBNHC)
    check("noop_LBNHC_same_applied_false", not applied_noop2)

    # ── Test 4: reverse LBNHC → LBHNC ───────────────────────────────────────
    kv_lbnhc = make_kv_lbhnc(L=L, B=B, H=T, T=H, D=D)  # shape [L,B,T,H,D]
    rev, rev_applied = codec_convert(kv_lbnhc, LBNHC, LBHNC)
    check("reverse_codec_applied", rev_applied)
    check("reverse_codec_shape", rev.shape == (L, B, H, T, D),
          f"got {rev.shape}")
    # element check
    all_ok = True
    for l in range(L):
        for t in range(min(kv_lbnhc.shape[2], 3)):
            for h in range(min(kv_lbnhc.shape[3], 3)):
                if not math.isclose(float(kv_lbnhc[l, 0, t, h, 5]),
                                    float(rev[l, 0, h, t, 5]), rel_tol=1e-5):
                    all_ok = False
    check("element_positions_LBNHC_to_LBHNC", all_ok)

    # ── Test 5: unknown→unknown passthrough ──────────────────────────────────
    kv3 = make_kv_lbhnc(L=L, B=B, H=H, T=T, D=D)
    pt, pt_applied = codec_convert(kv3, "UNKNOWN_A", "UNKNOWN_B")
    check("unknown_passthrough_applied_false", not pt_applied)
    check("unknown_passthrough_data_unchanged", np.array_equal(kv3, pt))

    # ── Test 6: float32 precision preserved ──────────────────────────────────
    kv_f32 = make_kv_lbhnc(L=L, B=B, H=H, T=T, D=D, dtype=np.float32)
    out_f32, _ = codec_convert(kv_f32, LBHNC, LBNHC)
    check("float32_dtype_preserved", out_f32.dtype == np.float32,
          f"got {out_f32.dtype}")
    back_f32, _ = codec_convert(out_f32, LBNHC, LBHNC)
    check("roundtrip_lossless_float32", np.array_equal(kv_f32, back_f32))

    print()


# ─────────────────────────────────────────────────────────────────────────────
# 1b. PERFORMANCE BENCHMARK
# ─────────────────────────────────────────────────────────────────────────────

def percentile(data, p):
    data = sorted(data)
    idx = (len(data) - 1) * p / 100.0
    lo = int(idx)
    hi = min(lo + 1, len(data) - 1)
    return data[lo] + (data[hi] - data[lo]) * (idx - lo)

def benchmark_codec(L=2, B=1, H=8, T=64, D=64, dtype=np.float16,
                    warmup=20, iters=100):
    kv = np.random.randn(L, B, H, T, D).astype(dtype)
    # Warmup
    for _ in range(warmup):
        _ = np.ascontiguousarray(kv.transpose(0, 1, 3, 2, 4))
    # Timed
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = np.ascontiguousarray(kv.transpose(0, 1, 3, 2, 4))
        _ = out.sum()      # force evaluation
        times_ms.append((time.perf_counter() - t0) * 1000)
    return times_ms

# store P50 results indexed by (seq_len, heads) for the value prop calc
_p50_results = {}

def run_benchmark():
    print("=" * 70)
    print("1b. PERFORMANCE BENCHMARK  (20 warmup + 100 timed iterations each)")
    print("=" * 70)
    hdr = f"{'seq_len':>8}  {'heads':>5}  {'head_dim':>8}  {'P50_ms':>8}  {'P90_ms':>8}  {'P99_ms':>8}  {'GB/s':>8}"
    print(hdr)
    print("-" * len(hdr))

    seq_lens  = [64, 128, 256, 512, 1024, 2048, 4096]
    heads_list = [8, 16, 32]
    head_dims  = [64, 128]
    L, B = 2, 1
    dtype = np.float16

    for T in seq_lens:
        for H in heads_list:
            for D in head_dims:
                times = benchmark_codec(L=L, B=B, H=H, T=T, D=D,
                                        dtype=dtype, warmup=20, iters=100)
                p50 = percentile(times, 50)
                p90 = percentile(times, 90)
                p99 = percentile(times, 99)
                # bytes = 2 (float16) × L × B × H × T × D
                nbytes = 2 * L * B * H * T * D
                # Roundtrip: read + write = 2 × nbytes
                throughput_gbs = (2 * nbytes / 1e9) / (p50 / 1000)
                print(f"{T:>8}  {H:>5}  {D:>8}  {p50:>8.3f}  {p90:>8.3f}  {p99:>8.3f}  {throughput_gbs:>8.2f}")
                _p50_results[(T, H)] = p50

    print()


# ─────────────────────────────────────────────────────────────────────────────
# 1c. MISMATCH PROOF
# ─────────────────────────────────────────────────────────────────────────────

def scaled_dot_product_attention(q, k, v):
    """
    q: [B, H, 1, D]   k: [B, H, T, D]   v: [B, H, T, D]
    Returns attn_output [B, H, 1, D] and attn_weights [B, H, 1, T]
    """
    q = q.astype(np.float32)
    k = k.astype(np.float32)
    v = v.astype(np.float32)
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = np.einsum('bhqd,bhtd->bhqt', q, k) * scale   # [B,H,1,T]
    scores -= scores.max(axis=-1, keepdims=True)             # numerical stability
    weights = np.exp(scores)
    weights /= weights.sum(axis=-1, keepdims=True)
    out = np.einsum('bhqt,bhtd->bhqd', weights, v)
    return out, weights

def run_mismatch_proof():
    print("=" * 70)
    print("1c. MISMATCH PROOF — What Happens Without Codec")
    print("=" * 70)

    # Use H==T so the broken path produces compatible einsum shapes.
    # This is intentional: when L4 reads LBHNC bytes as LBNHC, it treats
    # H=16 as the token dimension and T=16 as the head dimension.
    # Because H==T, shapes don't crash — but the K VALUES are wrong.
    L, B, H, T, D = 1, 1, 16, 16, 64
    rng = np.random.default_rng(99)

    # T4 produces KV cache in LBHNC: [L, B, H, T, D]
    kv_lbhnc = rng.standard_normal((L, B, H, T, D)).astype(np.float32)

    # Query from decode step: [B, H, 1, D]
    q = rng.standard_normal((B, H, 1, D)).astype(np.float32)

    # ── Correct path: apply codec → LBNHC → extract K in [B, H, T, D] ──────
    # codec: transpose(0,1,3,2,4) → [L, B, T, H, D]
    kv_lbnhc_correct, _ = codec_convert(kv_lbhnc, LBHNC, LBNHC)
    # L4 reads LBNHC: index as [l, b, token, head, dim]
    # → K[b, head, token, dim] = kv_lbnhc_correct[0, b, :, :, :].transpose(1,0,2)
    K_correct = kv_lbnhc_correct[0].transpose(0, 2, 1, 3)   # [B, H, T, D]
    V_correct = K_correct.copy()
    attn_correct, weights_correct = scaled_dot_product_attention(q, K_correct, V_correct)

    # ── Broken path: NO codec — L4 reads LBHNC bytes as if they were LBNHC ─
    # Without codec kv_lbhnc has shape [L, B, H, T, D] = [1,1,16,16,64]
    # L4 interprets this as LBNHC = [L, B, T_wrong, H_wrong, D]
    # so T_wrong=H_real=16, H_wrong=T_real=16 (same count, BUT wrong values)
    # L4 builds K as: kv[0, b, :, :, :].transpose(1,0,2) — same transpose,
    # but now the wrong axis is "token" and the wrong axis is "head"
    kv_broken = kv_lbhnc   # no codec — raw LBHNC treated as LBNHC
    K_broken = kv_broken[0].transpose(0, 2, 1, 3)   # [B, H_wrong, T_wrong, D]
    # K_broken[b,h,t,d] = kv_lbhnc[0,b,t,h,d] ← wrong: reads token as head slot
    V_broken = K_broken.copy()
    attn_broken, weights_broken = scaled_dot_product_attention(q, K_broken, V_broken)

    # ── Prove the values differ significantly ────────────────────────────────
    # Even though H==T so shapes match, the K elements are transposed relative
    # to what L4 expects → different dot-products → corrupted attention
    mse_broken  = float(np.mean((attn_correct - attn_broken) ** 2))
    weight_mse  = float(np.mean((weights_correct - weights_broken) ** 2))

    # What fraction of attention weight probability mass shifts?
    # (correct has peaked attention; broken has reshuffled mass)
    top_token_correct = int(np.argmax(weights_correct[0, 0, 0]))
    top_token_broken  = int(np.argmax(weights_broken[0, 0, 0]))

    def entropy(w):
        w = np.clip(w.flatten(), 1e-9, 1.0)
        return float(-np.sum(w * np.log(w)))

    h_correct = entropy(weights_correct)
    h_broken  = entropy(weights_broken)

    print(f"  KV cache shape (T4 output, LBHNC):  {kv_lbhnc.shape}  (H=T={H} for shape compatibility)")
    print(f"  Query shape:                         {q.shape}")
    print()
    print(f"  WITH codec (LBHNC→LBNHC → correct K values):")
    print(f"    K shape fed to L4 attention:       {K_correct.shape}")
    print(f"    Attention entropy:                 {h_correct:.4f}")
    print(f"    Top attended token:                {top_token_correct}")
    print()
    print(f"  WITHOUT codec (LBHNC misread as LBNHC → wrong K values):")
    print(f"    K shape fed to L4 attention:       {K_broken.shape}")
    print(f"    Attention entropy:                 {h_broken:.4f}")
    print(f"    Top attended token:                {top_token_broken}")
    print(f"    Attention output MSE vs correct:   {mse_broken:.6f}  ✗ CORRUPTED")
    print(f"    Attention weight MSE:              {weight_mse:.6f}  ✗ CORRUPTED")
    print()

    top_shifted = top_token_correct != top_token_broken
    entropy_diff = abs(h_correct - h_broken)

    if mse_broken > 1e-6:
        print(f"  VERDICT: Attention MSE={mse_broken:.6f} WITHOUT codec")
        print(f"           Top attended token shifted: {top_shifted}  (token {top_token_correct} → {top_token_broken})")
        print(f"           Entropy Δ: {entropy_diff:.4f}  (attention distribution corrupted)")
        print(f"           kv-codec is REQUIRED for correct P/D disaggregation.")
        check("mismatch_proof_mse_nonzero", True)
    else:
        check("mismatch_proof_mse_nonzero", False,
              f"MSE={mse_broken:.9f} unexpectedly small — codec may not be needed for this config")

    print()


# ─────────────────────────────────────────────────────────────────────────────
# 1d. VALUE PROPOSITION
# ─────────────────────────────────────────────────────────────────────────────

def run_value_proposition():
    print("=" * 70)
    print("1d. VALUE PROPOSITION — Cost Analysis")
    print("=" * 70)

    # GPU pricing (AWS on-demand, us-east-1, 2024)
    L4_price_hr   = 0.80   # g6.xlarge  — 1× NVIDIA L4
    T4_price_hr   = 0.526  # g4dn.xlarge — 1× NVIDIA T4
    savings_pct   = (L4_price_hr - T4_price_hr) / L4_price_hr * 100

    # Cluster config
    total_nodes    = 100
    prefill_nodes  = 50
    decode_nodes   = 50

    # Scenario A: homogeneous L4
    cost_a_hr = total_nodes * L4_price_hr

    # Scenario B: T4 for prefill, L4 for decode
    cost_b_hr = prefill_nodes * T4_price_hr + decode_nodes * L4_price_hr

    savings_hr    = cost_a_hr - cost_b_hr
    savings_month = savings_hr * 24 * 30

    # Codec overhead from actual benchmark (pick seq_len=512, heads=16 as representative)
    p50_key = (512, 16)
    p50_ms  = _p50_results.get(p50_key, 2.5)   # fallback if benchmark skipped

    # Typical total request latency (prefill + decode, based on live demo measurements)
    typical_prefill_ms = 16.5
    typical_decode_ms  = 139.0
    typical_total_ms   = typical_prefill_ms + p50_ms + typical_decode_ms
    codec_tax_pct      = p50_ms / typical_total_ms * 100

    print(f"""
  GPU Pricing (AWS on-demand, us-east-1):
    NVIDIA L4  (g6.xlarge):    ${L4_price_hr:.3f}/hr  per GPU
    NVIDIA T4  (g4dn.xlarge):  ${T4_price_hr:.3f}/hr  per GPU
    T4 saves {savings_pct:.0f}% vs L4 for prefill workloads

  ─────────────────────────────────────────────────────────────────────
  SCENARIO A — Homogeneous L4 pool (no codec needed):
    All {total_nodes} nodes: {total_nodes}× L4 at ${L4_price_hr:.2f}/hr
    Cost: ${cost_a_hr:,.2f}/hr  (${cost_a_hr*24*30:,.0f}/month)

  SCENARIO B — Heterogeneous T4+L4 pool (codec required):
    {prefill_nodes}× T4 (prefill) at ${T4_price_hr:.3f}/hr
    {decode_nodes}× L4 (decode)  at ${L4_price_hr:.2f}/hr
    Cost: ${cost_b_hr:,.2f}/hr  (${cost_b_hr*24*30:,.0f}/month)

  ─────────────────────────────────────────────────────────────────────
  SAVINGS:
    Per hour:   ${savings_hr:,.2f}
    Per month:  ${savings_month:,.0f}
    Per year:   ${savings_month*12:,.0f}

  CODEC OVERHEAD (seq_len=512, heads=16):
    Measured P50:  {p50_ms:.3f} ms
    Typical total: {typical_total_ms:.1f} ms  (prefill={typical_prefill_ms}ms + codec={p50_ms:.1f}ms + decode={typical_decode_ms}ms)
    Codec tax:     {codec_tax_pct:.2f}%  of total request latency

  VERDICT: kv-codec saves ${savings_month:,.0f}/month on a {total_nodes}-node cluster
           while adding only {codec_tax_pct:.1f}% latency overhead.
           ROI is essentially infinite — the codec library is open-source.
  ─────────────────────────────────────────────────────────────────────
""")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print()
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║          KV-CODEC BENCHMARK & CORRECTNESS SUITE                 ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    print()

    run_correctness()
    run_benchmark()
    run_mismatch_proof()
    run_value_proposition()

    # ── Summary ──────────────────────────────────────────────────────────────
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    total  = len(TESTS_PASSED) + len(TESTS_FAILED)
    print(f"  Tests passed: {len(TESTS_PASSED)}/{total}")
    if TESTS_FAILED:
        print(f"  Tests FAILED: {len(TESTS_FAILED)}")
        for name in TESTS_FAILED:
            print(f"    ✗ {name}")
        print()
        print("OVERALL: FAIL")
        sys.exit(1)
    else:
        print()
        print("OVERALL: PASS ✓")
        sys.exit(0)


if __name__ == "__main__":
    main()
