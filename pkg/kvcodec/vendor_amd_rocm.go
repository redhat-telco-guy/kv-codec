package kvcodec

// ─── AMD ROCM_ATTN backend — vLLM v1 default KV layout ───────────────────────
//
// Source: vllm/v1/attention/backends/rocm_attn.py
//   get_name() = "ROCM_ATTN"
//
// ROCM_ATTN uses a different KV cache layout from the legacy ROCm paged-attention
// kernel (vendor_amd.go). The two must NOT be confused:
//
//   VendorAmdCdna3 (vendor_amd.go)  — legacy paged-tiled format
//     K: [num_kv_heads, head_dim/x, block_size, x]  x = 16 // element_size
//     V: [num_kv_heads, head_dim, block_size]
//
//   VendorAmdRocmAttn (this file)   — ROCM_ATTN LHBNC un-tiled format
//     K: [num_kv_heads, block_size, head_dim]        (identical to canonical)
//     V: [num_kv_heads, block_size, head_dim]        (identical to canonical)
//
// From the vLLM v1 comment in rocm_attn.py:
//   "ROCM_ATTN uses (2, num_blocks, ...) KV cache layout which is incompatible
//    with KV connectors that require blocks-first layout."
//
// The "(2, num_blocks, ...)" shape means K and V are stored together per layer
// with leading dim=2 (K=0, V=1). Within each block, the layout is LHBNC:
//   L=layer, H=num_kv_heads, B=block, N=block_size, C=head_dim
//
// Per-block view (the view the codec operates on):
//   K and V each: [num_kv_heads, block_size, head_dim] — un-tiled, natural order
//
// This is BYTE-IDENTICAL to Intel Gaudi's layout, so we delegate to the Intel
// decode/encode functions. No separate implementation is needed.
//
// Compatible vendors (all use un-tiled [H, T, D]):
//   VendorAmdRocmAttn ↔ VendorIntelGaudi2 ↔ VendorIntelGaudi3
//   These are byte-compatible at the per-block level.
//
// vLLM v1 AMD backends covered by this layout (all use or approximate LHBNC):
//   rocm_attn.py         — ROCM_ATTN          (confirmed LHBNC)
//   rocm_aiter_fa.py     — ROCM_AITER_FA      (layout unconfirmed; use as approximation)
//   rocm_aiter_unified_attn.py — ROCM_AITER_UNIFIED_ATTN (layout unconfirmed)
//   rocm_octave_attn.py  — ROCM_OCTAVE_ATTN   (layout unconfirmed)
//   rocm_rdna_attn.py    — ROCM_RDNA_ATTN     (layout unconfirmed; RDNA consumer GPUs)
//   rocm_segmented_attn.py — ROCM_SEGMENTED_ATTN (layout unconfirmed)
//
// TODO: Verify the exact KV cache shape for each AMD v1 sub-backend by reading:
//   vllm/v1/attention/backends/rocm_aiter_fa.py         get_kv_cache_shape()
//   vllm/v1/attention/backends/rocm_aiter_unified_attn.py
//   vllm/v1/attention/backends/rocm_octave_attn.py
//   vllm/v1/attention/backends/rocm_rdna_attn.py
//   vllm/v1/attention/backends/rocm_segmented_attn.py
//
// If any sub-backend uses a tiled format, it will need a new VendorClass and
// decode/encode implementation in a separate file.

// rocmAttnDecodeToCanonical decodes AMD ROCM_ATTN bytes to canonical float32.
//
// ROCM_ATTN layout per block is [H, T, D] — same as canonical.
// Decoding is a pure dtype conversion; no index permutation.
//
// This function exists as a named entry point (not just an alias) so that
// future layout changes for ROCM_ATTN can be isolated to this file.
func rocmAttnDecodeToCanonical(kBytes, vBytes []byte, l KVLayout) ([]float32, []float32, error) {
	// Delegate to Intel decoder — both use [H, T, D] un-tiled layout.
	return intelDecodeToCanonical(kBytes, vBytes, l)
}

// rocmAttnEncodeFromCanonical encodes canonical float32 to AMD ROCM_ATTN bytes.
//
// ROCM_ATTN layout per block is [H, T, D] — same as canonical.
// Encoding is a pure dtype conversion; no index permutation.
func rocmAttnEncodeFromCanonical(kCanon, vCanon []float32, l KVLayout) ([]byte, []byte, error) {
	// Delegate to Intel encoder — both use [H, T, D] un-tiled layout.
	return intelEncodeFromCanonical(kCanon, vCanon, l)
}
