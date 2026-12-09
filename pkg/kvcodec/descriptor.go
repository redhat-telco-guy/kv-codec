// Package kvcodec implements cross-vendor KV cache reformatting for
// disaggregated LLM inference. It enables a KV block produced by one
// GPU vendor's attention kernel to be consumed by another vendor's kernel
// without corruption.
//
// The core idea: every KV block carries a small descriptor (KVLayout)
// that declares how its bytes are arranged. The codec reads the source
// and destination descriptors and applies the correct byte-level
// transformation between them.
//
// Supported vendors:
//   - NVIDIA Ampere (A100) and Hopper (H100) — vLLM v0 paged-tiled layout
//   - NVIDIA vLLM v1 LBHNC — interleaved [H,T,2D], FLASH_ATTN default
//   - NVIDIA vLLM v1 LBNHC — interleaved [T,H,2D], FlashInfer default
//   - AMD CDNA2 (MI250) and CDNA3 (MI300X) — PagedAttn-style (vLLM v0 / ROCm legacy)
//   - AMD CDNA3 (MI300X) — ROCM_ATTN backend (vLLM v1 default, un-tiled LHBNC layout)
//   - Intel Gaudi2 and Gaudi3 (HPU)
//   - Intel Xe GPU / Data Center GPU Max (XPU) — layout stub, see vendor_intel_xpu.go
//
// Reference layouts based on:
//   - vLLM PagedAttention CUDA kernel (NVIDIA v0)
//   - vLLM v1 flash_attn.py + flashinfer.py backends + kv_cache_layout.py (NVIDIA v1)
//   - vLLM ROCm/HIP paged attention kernel (AMD legacy)
//   - vLLM v1 rocm_attn.py backend (AMD v1 — LHBNC un-tiled layout)
//   - Intel SynapseAI attention layout (Intel Gaudi)
//   - vLLM v1 xpu_attn.py backend (Intel Xe GPU — stub)
package kvcodec

import "fmt"

// ─── Dtype ───────────────────────────────────────────────────────────────────

// Dtype is the numeric format of the KV block elements.
type Dtype string

const (
	DtypeBF16 Dtype = "bf16" // Brain float 16-bit (2 bytes per element)
	DtypeFP16 Dtype = "fp16" // IEEE float 16-bit  (2 bytes per element)
	DtypeFP8  Dtype = "fp8"  // Float 8-bit        (1 byte per element)
	DtypeFP32 Dtype = "fp32" // IEEE float 32-bit  (4 bytes per element)
)

// BytesPerElement returns how many bytes each element occupies.
func (d Dtype) BytesPerElement() int {
	switch d {
	case DtypeFP8:
		return 1
	case DtypeBF16, DtypeFP16:
		return 2
	case DtypeFP32:
		return 4
	default:
		return 2
	}
}

// ─── VendorClass ─────────────────────────────────────────────────────────────

// VendorClass identifies the byte-level KV cache layout of the block.
// Different GPU architectures and attention backends store KV bytes differently.
// Two blocks are byte-compatible only if they have the same VendorClass.
//
// Note: VendorClass encodes both the hardware family AND the attention backend's
// storage format, because two different backends on the same hardware can use
// different byte layouts.
type VendorClass string

const (
	// ── NVIDIA GPU families ──────────────────────────────────────────────────
	//
	// KV layout (paged-attention tiled format):
	//   K: [num_kv_heads, head_dim/x, block_size, x]  where x = 16 // element_size
	//   V: [num_kv_heads, head_dim, block_size]
	//
	// vLLM v1 backends: FLASH_ATTN (Ampere default), FLASH_ATTN (Hopper via FA3).
	// Both backends share the same paged-block storage format.

	VendorNvidiaAmpere VendorClass = "nvidia-ampere" // A100, A30, A10  — vLLM v0 paged-tiled
	VendorNvidiaHopper VendorClass = "nvidia-hopper" // H100, H200      — vLLM v0 paged-tiled

	// ── NVIDIA GPU families — vLLM v1 interleaved layouts ───────────────────
	//
	// vLLM v1 uses reshape_and_cache_flash which writes K and V INTERLEAVED
	// into a single tensor per block. Two sub-layouts via VLLM_KV_CACHE_LAYOUT:
	//
	//   VendorNvidiaV1LBHNC — FLASH_ATTN default (VLLM_KV_CACHE_LAYOUT=LBHNC)
	//     Per-block shape: [num_kv_heads, block_size, 2*head_size]  — heads first
	//     K = data[:, :, 0:D],  V = data[:, :, D:2D]
	//
	//   VendorNvidiaV1LBNHC — FlashInfer default (VLLM_KV_CACHE_LAYOUT=LBNHC)
	//     Per-block shape: [block_size, num_kv_heads, 2*head_size]  — tokens first
	//     K = data[:, :, 0:D],  V = data[:, :, D:2D]
	//
	// API convention: KVBlock.K holds the full interleaved bytes; KVBlock.V is nil.
	//
	// Source: vllm/v1/attention/backends/flash_attn.py
	//         vllm/v1/attention/backends/flashinfer.py
	//         vllm/v1/kv_cache_layout.py
	//
	// LBHNC ↔ LBNHC is a simple [H,T] ↔ [T,H] transpose — no x-tiling involved.
	// This is the vLLM v1 within-NVIDIA incompatibility that the codec solves.

	VendorNvidiaV1LBHNC VendorClass = "nvidia-v1-lbhnc" // vLLM v1 FLASH_ATTN:  [H,T,2D]
	VendorNvidiaV1LBNHC VendorClass = "nvidia-v1-lbnhc" // vLLM v1 FlashInfer:  [T,H,2D]

	// ── AMD GPU families — PagedAttn layout (vLLM v0 / ROCm legacy) ─────────
	//
	// KV layout: IDENTICAL to NVIDIA for the same dtype.
	//   K: [num_kv_heads, head_dim/x, block_size, x]  x = 16 // element_size
	//   V: [num_kv_heads, head_dim, block_size]
	//
	// Source: ROCm/vllm vllm/attention/ops/paged_attn.py, split_kv_cache().
	// NVIDIA and AMD are byte-compatible in this format; the NIXL barrier is
	// a software policy check (attention_backend), not a byte incompatibility.
	//
	// Used when: running older vLLM, or explicitly using the paged-attn kernel.

	VendorAmdCdna2 VendorClass = "amd-cdna2" // MI250, MI250X (paged-attn layout)
	VendorAmdCdna3 VendorClass = "amd-cdna3" // MI300X, MI300A (paged-attn layout)

	// ── AMD GPU families — ROCM_ATTN layout (vLLM v1 default) ───────────────
	//
	// KV layout: un-tiled, LHBNC (Layer-Heads-Blocks-Num_tokens-Channels).
	// Per-block view:
	//   K: [num_kv_heads, block_size, head_dim]  (identical to canonical)
	//   V: [num_kv_heads, block_size, head_dim]  (identical to canonical)
	//
	// Source: vllm/v1/attention/backends/rocm_attn.py.
	// "ROCM_ATTN uses (2, num_blocks, ...) KV cache layout which is incompatible
	// with KV connectors that require blocks-first layout."
	//
	// This layout is byte-compatible with Intel Gaudi (both use un-tiled [H,T,D]).
	// DIFFERENT from VendorAmdCdna3 (the paged-tiled format).
	//
	// Also covers: rocm_aiter_fa, rocm_aiter_unified_attn, rocm_octave_attn,
	// rocm_rdna_attn, rocm_segmented_attn — layout research pending for each;
	// use this class as the best current approximation for vLLM v1 AMD workers.

	VendorAmdRocmAttn VendorClass = "amd-rocm-attn" // MI300X vLLM v1 default backend

	// ── Intel Gaudi families (HPU — Habana Processing Unit) ──────────────────
	//
	// KV layout: un-tiled, canonical format.
	//   K: [num_kv_heads, block_size, head_dim]
	//   V: [num_kv_heads, block_size, head_dim]
	//
	// Source: HabanaAI/vllm-fork hpu_paged_attn.py.
	// Gaudi's TPC matrix engine prefers contiguous head_dim reads.
	// This is a genuinely different byte layout from NVIDIA/AMD paged-tiled format.
	//
	// Gaudi2 and Gaudi3 use the same logical layout; Gaudi3 has a larger default
	// block_size (32 vs 16).

	VendorIntelGaudi2 VendorClass = "intel-gaudi2" // Gaudi2 / HL-225
	VendorIntelGaudi3 VendorClass = "intel-gaudi3" // Gaudi3 / HL-325

	// ── Intel Xe GPU (Data Center GPU Max / Ponte Vecchio) ───────────────────
	//
	// vLLM v1 backend: xpu_attn.py (get_name() = "XPU_ATTN"), backed by IPEX
	// (Intel Extension for PyTorch).
	//
	// KV layout: not yet verified against source. IPEX typically uses contiguous
	// memory layouts; working assumption is [H, T, D] (canonical-like) but this
	// MUST be verified before production use.
	//
	// See vendor_intel_xpu.go — decode/encode will return a clear error until
	// the layout is source-verified.

	VendorIntelXPU VendorClass = "intel-xpu" // Xe GPU / Data Center GPU Max (layout TBD)

	// ── Canonical ─────────────────────────────────────────────────────────────
	// The vendor-neutral intermediate format used internally by the codec.
	// No real GPU produces this — it is only used as the "common language"
	// during conversion between vendor formats.
	//
	// Canonical shape for both K and V: [num_kv_heads, block_size, head_dim]
	// All elements in natural row-major order. Same as Intel Gaudi's storage.

	VendorCanonical VendorClass = "canonical"
)

// ─── AttentionBackend ────────────────────────────────────────────────────────

// AttentionBackend identifies which attention computation backend produced
// the KV block. This is metadata carried in the layout descriptor for two uses:
//
//  1. Compatibility checking in Compatible() — same VendorClass, different
//     backends can still produce incompatible bytes (e.g. AMD paged-attn vs
//     AMD ROCM_ATTN have different tile layouts; each maps to a different
//     VendorClass, so this check is an additional safety net).
//
//  2. Diagnostics, metrics, and routing (which backend is running on each node).
//
// Source names match vLLM v1 AttentionBackend.get_name() return values.
type AttentionBackend string

const (
	// BackendUnknown means the backend was not detected or is not relevant.
	// When either side of a Compatible() call is unknown, backend checking
	// is skipped — only VendorClass and shape are compared.
	BackendUnknown AttentionBackend = ""

	// ── NVIDIA backends ──────────────────────────────────────────────────────

	// BackendFlashAttn is the vLLM FLASH_ATTN backend (get_name() = "FLASH_ATTN").
	// Default for Ampere (A100) and Hopper (H100) in vLLM v1.
	// Uses paged-block tiled storage: K [H, D/x, T, x], V [H, D, T].
	BackendFlashAttn AttentionBackend = "FLASH_ATTN"

	// BackendFlashAttn3 is the Flash Attention 3 backend for Hopper (H100).
	// Uses same paged-block tiled storage format as FLASH_ATTN.
	// KV bytes are compatible with BackendFlashAttn on the same hardware.
	BackendFlashAttn3 AttentionBackend = "FLASH_ATTN_3"

	// BackendFlashInfer is the FlashInfer backend (get_name() = "FLASHINFER").
	// May use a different internal KV layout (NHD vs paged tiled).
	// Use VendorClass-level differentiation if FlashInfer layout differs.
	BackendFlashInfer AttentionBackend = "FLASHINFER"

	// ── AMD ROCm backends ────────────────────────────────────────────────────

	// BackendRocmAttn is the AMD ROCM_ATTN backend (vLLM v1 default for CDNA GPUs).
	// get_name() = "ROCM_ATTN". Uses LHBNC un-tiled layout (different from paged-tiled).
	// Map to VendorAmdRocmAttn.
	BackendRocmAttn AttentionBackend = "ROCM_ATTN"

	// BackendRocmAITERFa is the AMD rocm_aiter_fa backend.
	// get_name() = "ROCM_AITER_FA". AMD AITER (AI Tensor Engine Runtime) Flash Attention.
	BackendRocmAITERFa AttentionBackend = "ROCM_AITER_FA"

	// BackendRocmAITERUnified is the AMD rocm_aiter_unified_attn backend.
	// get_name() = "ROCM_AITER_UNIFIED_ATTN".
	BackendRocmAITERUnified AttentionBackend = "ROCM_AITER_UNIFIED_ATTN"

	// BackendRocmOctave is the AMD rocm_octave_attn backend.
	// get_name() = "ROCM_OCTAVE_ATTN".
	BackendRocmOctave AttentionBackend = "ROCM_OCTAVE_ATTN"

	// BackendRocmRDNA is the AMD rocm_rdna_attn backend (consumer/RDNA GPU path).
	// get_name() = "ROCM_RDNA_ATTN".
	BackendRocmRDNA AttentionBackend = "ROCM_RDNA_ATTN"

	// BackendRocmSegmented is the AMD rocm_segmented_attn backend.
	// get_name() = "ROCM_SEGMENTED_ATTN".
	BackendRocmSegmented AttentionBackend = "ROCM_SEGMENTED_ATTN"

	// ── Intel backends ───────────────────────────────────────────────────────

	// BackendHPU is the Intel Gaudi HPU backend (habana_frameworks).
	// get_name() = "HPU_ATTN". Uses un-tiled [H, T, D] layout.
	BackendHPU AttentionBackend = "HPU_ATTN"

	// BackendXPU is the Intel Xe GPU backend (vLLM v1 xpu_attn.py).
	// get_name() = "XPU_ATTN". Backed by IPEX (Intel Extension for PyTorch).
	BackendXPU AttentionBackend = "XPU_ATTN"

	// ── Other backends ───────────────────────────────────────────────────────

	// BackendXFormers is the xFormers attention backend.
	// Older vLLM default before Flash Attention was integrated.
	BackendXFormers AttentionBackend = "XFORMERS"

	// BackendTorchSDPA is the PyTorch native scaled dot-product attention.
	// CPU inference or fallback path.
	BackendTorchSDPA AttentionBackend = "TORCH_SDPA"
)

// ─── AttentionType ───────────────────────────────────────────────────────────

// AttentionType is the attention variant the model uses. This affects
// how many KV heads are stored (GQA has fewer KV heads than Q heads).
type AttentionType string

const (
	AttentionMHA AttentionType = "mha" // Multi-Head Attention: num_kv_heads == num_q_heads
	AttentionGQA AttentionType = "gqa" // Grouped-Query Attention: num_kv_heads < num_q_heads
	AttentionMLA AttentionType = "mla" // Multi-head Latent Attention (DeepSeek): compressed KV
)

// ─── KVLayout (the descriptor) ───────────────────────────────────────────────

// KVLayout is the descriptor that travels with every KV block.
// It fully describes how the bytes in the block are arranged so the
// codec knows exactly what transformation to apply.
//
// A KVLayout is immutable once created. Create one per worker type at
// startup and reuse it for all blocks that worker produces.
type KVLayout struct {
	// VendorClass determines the byte-level layout of the KV block.
	// Two blocks can be used interchangeably only if they have the same VendorClass.
	VendorClass VendorClass

	// AttentionBackend identifies which attention computation backend produced
	// the block (metadata/diagnostics). Compatible() uses this as an additional
	// safety check: same VendorClass + different known backends → incompatible.
	// Leave as BackendUnknown if the backend is not detected.
	AttentionBackend AttentionBackend

	// AttentionType is the model's attention variant (MHA, GQA, MLA).
	AttentionType AttentionType

	// NumKVHeads is the number of KV heads (may be < number of Q heads for GQA).
	NumKVHeads int

	// HeadDim is the dimension of each head (e.g. 128 for Llama-3-70B).
	HeadDim int

	// BlockSize is the number of tokens per paged block (e.g. 16 for vLLM default).
	BlockSize int

	// Dtype is the numeric format of the stored values.
	Dtype Dtype
}

// Validate checks that the layout is internally consistent.
func (l KVLayout) Validate() error {
	if l.NumKVHeads <= 0 {
		return fmt.Errorf("NumKVHeads must be > 0, got %d", l.NumKVHeads)
	}
	if l.HeadDim <= 0 || l.HeadDim%8 != 0 {
		return fmt.Errorf("HeadDim must be > 0 and divisible by 8, got %d", l.HeadDim)
	}
	if l.BlockSize <= 0 {
		return fmt.Errorf("BlockSize must be > 0, got %d", l.BlockSize)
	}
	if l.Dtype == "" {
		return fmt.Errorf("Dtype must be set")
	}
	if l.VendorClass == "" {
		return fmt.Errorf("VendorClass must be set")
	}
	return nil
}

// KVBlockSize returns the total number of bytes in one KV block
// (one page, covering BlockSize tokens, all layers assumed handled externally).
//
// One block stores:
//   - K: num_kv_heads × block_size × head_dim elements
//   - V: num_kv_heads × block_size × head_dim elements
//
// Total = 2 × num_kv_heads × block_size × head_dim × bytes_per_element
func (l KVLayout) KVBlockBytes() int {
	elems := 2 * l.NumKVHeads * l.BlockSize * l.HeadDim
	return elems * l.Dtype.BytesPerElement()
}

// KBlockBytes returns bytes for just the K tensor in one block.
func (l KVLayout) KBlockBytes() int {
	return l.NumKVHeads * l.BlockSize * l.HeadDim * l.Dtype.BytesPerElement()
}

// VBlockBytes returns bytes for just the V tensor in one block.
func (l KVLayout) VBlockBytes() int {
	return l.NumKVHeads * l.BlockSize * l.HeadDim * l.Dtype.BytesPerElement()
}

// Compatible reports whether two layouts can share KV blocks without reformatting.
//
// Two layouts are compatible if:
//   1. Same VendorClass (same byte-level tile layout)
//   2. Same tensor shape (num_kv_heads, head_dim, block_size, dtype)
//   3. Same AttentionBackend, if both are known (non-empty)
//      — this catches cases where same hardware uses different backends
//        with different storage formats (e.g. AMD paged-attn vs ROCM_ATTN)
//
// If either AttentionBackend is BackendUnknown, backend checking is skipped
// and only VendorClass + shape are compared.
func Compatible(src, dst KVLayout) bool {
	if src.VendorClass != dst.VendorClass {
		return false
	}
	// Additional backend check: if both are known, they must match.
	// (Same VendorClass should already guarantee same layout, but this
	//  is a safety net for cases where the same VendorClass constant was
	//  reused across layout changes in different vLLM versions.)
	if src.AttentionBackend != BackendUnknown && dst.AttentionBackend != BackendUnknown {
		if src.AttentionBackend != dst.AttentionBackend {
			return false
		}
	}
	return src.NumKVHeads == dst.NumKVHeads &&
		src.HeadDim == dst.HeadDim &&
		src.BlockSize == dst.BlockSize &&
		src.Dtype == dst.Dtype
}

// ─── Well-known layout presets ───────────────────────────────────────────────
// These match the paged-attention kernel layouts used by vLLM-compatible
// inference servers (the dominant layout in llm-d workers).

// NvidiaAmpere returns the standard KV layout for NVIDIA A100 (Ampere) workers
// running vLLM v1 with the FLASH_ATTN backend (paged-block tiled format).
func NvidiaAmpere(numKVHeads, headDim, blockSize int, dtype Dtype) KVLayout {
	return KVLayout{
		VendorClass:      VendorNvidiaAmpere,
		AttentionBackend: BackendFlashAttn,
		AttentionType:    AttentionGQA,
		NumKVHeads:       numKVHeads,
		HeadDim:          headDim,
		BlockSize:        blockSize,
		Dtype:            dtype,
	}
}

// NvidiaHopper returns the standard KV layout for NVIDIA H100 (Hopper) workers.
// vLLM v1 uses FLASH_ATTN (which may internally use FA3) on Hopper; the paged-block
// storage format is the same as Ampere.
func NvidiaHopper(numKVHeads, headDim, blockSize int, dtype Dtype) KVLayout {
	return KVLayout{
		VendorClass:      VendorNvidiaHopper,
		AttentionBackend: BackendFlashAttn,
		AttentionType:    AttentionGQA,
		NumKVHeads:       numKVHeads,
		HeadDim:          headDim,
		BlockSize:        blockSize,
		Dtype:            dtype,
	}
}

// AmdCdna3 returns the KV layout for AMD MI300X (CDNA3) workers using the
// legacy paged-attn kernel (vLLM v0 / ROCm older style).
//
// This layout is BYTE-IDENTICAL to NVIDIA in vLLM. The barrier to NVIDIA↔AMD
// KV transfer is a NIXL policy check, not byte incompatibility.
//
// AttentionBackend is left as BackendUnknown because the paged-tiled AMD format
// is produced by older ROCm kernels that predate the vLLM v1 backend naming.
//
// For vLLM v1 (which defaults to ROCM_ATTN backend with a different layout),
// use AmdCdna3RocmAttn() instead.
func AmdCdna3(numKVHeads, headDim, blockSize int, dtype Dtype) KVLayout {
	return KVLayout{
		VendorClass:      VendorAmdCdna3,
		AttentionBackend: BackendUnknown, // paged-tiled layout, pre-vLLM-v1 naming
		AttentionType:    AttentionGQA,
		NumKVHeads:       numKVHeads,
		HeadDim:          headDim,
		BlockSize:        blockSize,
		Dtype:            dtype,
	}
}

// AmdCdna2 returns the KV layout for AMD MI250 (CDNA2) workers using the
// legacy paged-attn kernel. Same byte layout as CDNA3 and NVIDIA.
func AmdCdna2(numKVHeads, headDim, blockSize int, dtype Dtype) KVLayout {
	return KVLayout{
		VendorClass:      VendorAmdCdna2,
		AttentionBackend: BackendUnknown, // paged-tiled layout, pre-vLLM-v1 naming
		AttentionType:    AttentionGQA,
		NumKVHeads:       numKVHeads,
		HeadDim:          headDim,
		BlockSize:        blockSize,
		Dtype:            dtype,
	}
}

// AmdCdna3RocmAttn returns the KV layout for AMD MI300X (CDNA3) workers running
// vLLM v1 with the default ROCM_ATTN backend.
//
// ROCM_ATTN uses an un-tiled LHBNC layout per block:
//   K: [num_kv_heads, block_size, head_dim]  (identical to canonical)
//   V: [num_kv_heads, block_size, head_dim]  (identical to canonical)
//
// This is a DIFFERENT byte layout from AmdCdna3() (paged-tiled).
// It is byte-compatible with Intel Gaudi (both use un-tiled [H,T,D] format).
//
// Source: vllm/v1/attention/backends/rocm_attn.py
func AmdCdna3RocmAttn(numKVHeads, headDim, blockSize int, dtype Dtype) KVLayout {
	return KVLayout{
		VendorClass:      VendorAmdRocmAttn,
		AttentionBackend: BackendRocmAttn,
		AttentionType:    AttentionGQA,
		NumKVHeads:       numKVHeads,
		HeadDim:          headDim,
		BlockSize:        blockSize,
		Dtype:            dtype,
	}
}

// IntelGaudi2 returns the standard KV layout for Intel Gaudi2 workers.
// Uses un-tiled [H, T, D] format for both K and V (identical to canonical).
func IntelGaudi2(numKVHeads, headDim, blockSize int, dtype Dtype) KVLayout {
	return KVLayout{
		VendorClass:      VendorIntelGaudi2,
		AttentionBackend: BackendHPU,
		AttentionType:    AttentionGQA,
		NumKVHeads:       numKVHeads,
		HeadDim:          headDim,
		BlockSize:        blockSize,
		Dtype:            dtype,
	}
}

// IntelGaudi3 returns the standard KV layout for Intel Gaudi3 workers.
// Same logical layout as Gaudi2; default block size is 32 (vs 16 for Gaudi2).
func IntelGaudi3(numKVHeads, headDim, blockSize int, dtype Dtype) KVLayout {
	return KVLayout{
		VendorClass:      VendorIntelGaudi3,
		AttentionBackend: BackendHPU,
		AttentionType:    AttentionGQA,
		NumKVHeads:       numKVHeads,
		HeadDim:          headDim,
		BlockSize:        blockSize,
		Dtype:            dtype,
	}
}

// IntelXPU returns the KV layout for Intel Xe GPU (Data Center GPU Max / Ponte
// Vecchio) workers running vLLM v1 with the XPU_ATTN backend (backed by IPEX).
//
// WARNING: The KV cache byte layout has not been verified against vllm/v1/attention/
// backends/xpu_attn.py source. The codec will return an error on actual conversion
// until this is confirmed. Use this preset for compatibility checks and routing
// only until the layout is source-verified.
func IntelXPU(numKVHeads, headDim, blockSize int, dtype Dtype) KVLayout {
	return KVLayout{
		VendorClass:      VendorIntelXPU,
		AttentionBackend: BackendXPU,
		AttentionType:    AttentionGQA,
		NumKVHeads:       numKVHeads,
		HeadDim:          headDim,
		BlockSize:        blockSize,
		Dtype:            dtype,
	}
}

// NvidiaV1FlashAttn returns the KV layout for NVIDIA workers running vLLM v1
// with the FLASH_ATTN backend and the default LBHNC cache layout.
//
// vLLM v1 interleaves K and V into one tensor per block:
//   shape: [num_kv_heads, block_size, 2*head_dim]  (LBHNC — heads first)
//
// KVBlock.K holds the full interleaved tensor; KVBlock.V is nil.
//
// Source: vllm/v1/attention/backends/flash_attn.py + kv_cache_layout.py
func NvidiaV1FlashAttn(numKVHeads, headDim, blockSize int, dtype Dtype) KVLayout {
	return KVLayout{
		VendorClass:      VendorNvidiaV1LBHNC,
		AttentionBackend: BackendFlashAttn,
		AttentionType:    AttentionGQA,
		NumKVHeads:       numKVHeads,
		HeadDim:          headDim,
		BlockSize:        blockSize,
		Dtype:            dtype,
	}
}

// NvidiaV1FlashInfer returns the KV layout for NVIDIA workers running vLLM v1
// with the FLASHINFER backend and its default LBNHC cache layout.
//
// vLLM v1 interleaves K and V into one tensor per block:
//   shape: [block_size, num_kv_heads, 2*head_dim]  (LBNHC — tokens first)
//
// KVBlock.K holds the full interleaved tensor; KVBlock.V is nil.
// This is INCOMPATIBLE with NvidiaV1FlashAttn — axes H and T are transposed.
//
// Source: vllm/v1/attention/backends/flashinfer.py + kv_cache_layout.py
func NvidiaV1FlashInfer(numKVHeads, headDim, blockSize int, dtype Dtype) KVLayout {
	return KVLayout{
		VendorClass:      VendorNvidiaV1LBNHC,
		AttentionBackend: BackendFlashInfer,
		AttentionType:    AttentionGQA,
		NumKVHeads:       numKVHeads,
		HeadDim:          headDim,
		BlockSize:        blockSize,
		Dtype:            dtype,
	}
}

// Canonical returns the vendor-neutral intermediate layout used by the codec.
// No real GPU produces this. It is used internally during vendor-to-vendor
// conversion and can be used in tests to construct arbitrary canonical data.
func Canonical(numKVHeads, headDim, blockSize int, dtype Dtype) KVLayout {
	return KVLayout{
		VendorClass:      VendorCanonical,
		AttentionBackend: BackendUnknown,
		AttentionType:    AttentionGQA,
		NumKVHeads:       numKVHeads,
		HeadDim:          headDim,
		BlockSize:        blockSize,
		Dtype:            dtype,
	}
}
