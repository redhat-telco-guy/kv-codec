package kvcodec

import "fmt"

// ─── Intel Xe GPU (Data Center GPU Max / Ponte Vecchio) — layout stub ────────
//
// vLLM v1 backend: xpu_attn.py
//   get_name() = "XPU_ATTN"
//   Backend library: IPEX (Intel Extension for PyTorch)
//
// Supported hardware:
//   - Intel Data Center GPU Max series (formerly Ponte Vecchio / PVC)
//     e.g. Intel Data Center GPU Max 1100, Max 1550
//   - Intel Arc GPU (discrete consumer/workstation GPUs, via IPEX)
//
// IMPORTANT: The KV cache byte layout has NOT been verified against the
// vllm/v1/attention/backends/xpu_attn.py source code. The decode/encode
// functions below return an informative error until the layout is confirmed.
//
// ─── How to verify the layout ────────────────────────────────────────────────
//
// 1. Read vllm/v1/attention/backends/xpu_attn.py — look for:
//    - get_kv_cache_shape() → returns the per-layer KV tensor shape
//    - Any reshape/view calls on key_cache / value_cache in the forward pass
//
// 2. The shape tuple from get_kv_cache_shape() tells you the layout:
//    - (num_kv_heads, head_size, block_size)         → paged-tiled (like NVIDIA)
//    - (num_kv_heads, block_size, head_size)         → un-tiled (like Gaudi)
//    - (2, num_blocks, num_kv_heads, block_size, head_size) → LHBNC (like ROCM_ATTN)
//
// 3. Update this file based on what you find. If the layout is [H, T, D],
//    delegate to intelDecodeToCanonical / intelEncodeFromCanonical.
//    If it's tiled, write a new transform similar to vendor_nvidia.go.
//
// 4. Remove the error return and add the actual VendorIntelXPU cases to the
//    codec.go dispatch (already done — just fill in these functions).
//
// ─── Working hypothesis ───────────────────────────────────────────────────────
//
// IPEX typically uses contiguous PyTorch memory layout for tensors, which
// would give [H, T, D] (un-tiled, canonical-like) for both K and V.
// This is the same as Intel Gaudi and AMD ROCM_ATTN.
//
// If this hypothesis is confirmed, replace the error returns with:
//   return intelDecodeToCanonical(kBytes, vBytes, l)
//   return intelEncodeFromCanonical(kCanon, vCanon, l)

// xpuDecodeToCanonical decodes Intel Xe GPU (XPU_ATTN) bytes to canonical float32.
//
// LAYOUT NOT YET SOURCE-VERIFIED. Returns an error until confirmed.
// See the file header for how to verify and implement.
func xpuDecodeToCanonical(kBytes, vBytes []byte, l KVLayout) ([]float32, []float32, error) {
	return nil, nil, fmt.Errorf(
		"VendorIntelXPU (XPU_ATTN backend via IPEX) KV cache layout has not been verified "+
			"against vllm/v1/attention/backends/xpu_attn.py — "+
			"read get_kv_cache_shape() in that file and implement the decode in vendor_intel_xpu.go",
	)
}

// xpuEncodeFromCanonical encodes canonical float32 to Intel Xe GPU (XPU_ATTN) bytes.
//
// LAYOUT NOT YET SOURCE-VERIFIED. Returns an error until confirmed.
// See the file header for how to verify and implement.
func xpuEncodeFromCanonical(kCanon, vCanon []float32, l KVLayout) ([]byte, []byte, error) {
	return nil, nil, fmt.Errorf(
		"VendorIntelXPU (XPU_ATTN backend via IPEX) KV cache layout has not been verified "+
			"against vllm/v1/attention/backends/xpu_attn.py — "+
			"read get_kv_cache_shape() in that file and implement the encode in vendor_intel_xpu.go",
	)
}
