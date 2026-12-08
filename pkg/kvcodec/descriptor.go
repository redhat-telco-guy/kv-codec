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
//   - NVIDIA Ampere (A100) and Hopper (H100)
//   - AMD CDNA2 (MI250) and CDNA3 (MI300X)
//   - Intel Gaudi2 and Gaudi3
//
// Reference layouts based on:
//   - vLLM PagedAttention CUDA kernel (NVIDIA)
//   - vLLM ROCm/HIP paged attention kernel (AMD)
//   - Intel SynapseAI attention layout (Intel Gaudi)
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

// VendorClass identifies which GPU architecture produced the KV block.
// Different architectures use different tile layouts in their attention kernels.
type VendorClass string

const (
	// NVIDIA GPU families
	VendorNvidiaAmpere VendorClass = "nvidia-ampere" // A100, A30, A10
	VendorNvidiaHopper VendorClass = "nvidia-hopper"  // H100, H200

	// AMD GPU families
	VendorAmdCdna2 VendorClass = "amd-cdna2" // MI250, MI250X
	VendorAmdCdna3 VendorClass = "amd-cdna3" // MI300X, MI300A

	// Intel Gaudi families
	VendorIntelGaudi2 VendorClass = "intel-gaudi2" // Gaudi2 / HL-225
	VendorIntelGaudi3 VendorClass = "intel-gaudi3" // Gaudi3 / HL-325

	// Canonical is the vendor-neutral intermediate format used internally
	// by the codec. No real GPU produces this — it is only used as the
	// "common language" during conversion.
	//
	// Canonical shape: [num_blocks, num_kv_heads, block_size, head_dim]
	// for both K and V tensors. All elements in natural row-major order.
	VendorCanonical VendorClass = "canonical"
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
	// Who produced this block (determines tile layout and swizzle pattern)
	VendorClass VendorClass

	// Which attention variant the model uses
	AttentionType AttentionType

	// Number of KV heads (may be < number of query heads for GQA)
	NumKVHeads int

	// Dimension of each head (e.g. 128 for Llama-3-70B)
	HeadDim int

	// Number of tokens per paged block (e.g. 16 for vLLM default)
	BlockSize int

	// Numeric format of the stored values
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
// Layouts are compatible if they have the same vendor, same tensor shape,
// and same dtype — i.e. the bytes are arranged identically.
func Compatible(src, dst KVLayout) bool {
	return src.VendorClass == dst.VendorClass &&
		src.NumKVHeads == dst.NumKVHeads &&
		src.HeadDim == dst.HeadDim &&
		src.BlockSize == dst.BlockSize &&
		src.Dtype == dst.Dtype
}

// ─── Well-known layout presets ───────────────────────────────────────────────
// These match the paged-attention kernel layouts used by vLLM-compatible
// inference servers (the dominant layout in llm-d workers).

// NvidiaAmpere returns the standard KV layout for NVIDIA A100 (Ampere)
// workers running vLLM-compatible paged attention.
func NvidiaAmpere(numKVHeads, headDim, blockSize int, dtype Dtype) KVLayout {
	return KVLayout{VendorNvidiaAmpere, AttentionGQA, numKVHeads, headDim, blockSize, dtype}
}

// NvidiaHopper returns the standard KV layout for NVIDIA H100 (Hopper) workers.
// Hopper uses the same logical layout as Ampere for paged KV cache (FlashAttention-3
// handles internal register tiling separately).
func NvidiaHopper(numKVHeads, headDim, blockSize int, dtype Dtype) KVLayout {
	return KVLayout{VendorNvidiaHopper, AttentionGQA, numKVHeads, headDim, blockSize, dtype}
}

// AmdCdna3 returns the standard KV layout for AMD MI300X (CDNA3) workers.
func AmdCdna3(numKVHeads, headDim, blockSize int, dtype Dtype) KVLayout {
	return KVLayout{VendorAmdCdna3, AttentionGQA, numKVHeads, headDim, blockSize, dtype}
}

// AmdCdna2 returns the standard KV layout for AMD MI250 (CDNA2) workers.
func AmdCdna2(numKVHeads, headDim, blockSize int, dtype Dtype) KVLayout {
	return KVLayout{VendorAmdCdna2, AttentionGQA, numKVHeads, headDim, blockSize, dtype}
}

// IntelGaudi2 returns the standard KV layout for Intel Gaudi2 workers.
func IntelGaudi2(numKVHeads, headDim, blockSize int, dtype Dtype) KVLayout {
	return KVLayout{VendorIntelGaudi2, AttentionGQA, numKVHeads, headDim, blockSize, dtype}
}

// IntelGaudi3 returns the standard KV layout for Intel Gaudi3 workers.
func IntelGaudi3(numKVHeads, headDim, blockSize int, dtype Dtype) KVLayout {
	return KVLayout{VendorIntelGaudi3, AttentionGQA, numKVHeads, headDim, blockSize, dtype}
}

// Canonical returns the vendor-neutral intermediate layout used by the codec.
func Canonical(numKVHeads, headDim, blockSize int, dtype Dtype) KVLayout {
	return KVLayout{VendorCanonical, AttentionGQA, numKVHeads, headDim, blockSize, dtype}
}
