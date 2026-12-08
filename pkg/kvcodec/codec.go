package kvcodec

import "fmt"

// KVBlock holds a single page of KV cache data (one block, all layers
// handled by the caller — typically you call Reformat once per layer or
// once for the whole block depending on how your server packs layers).
//
// The bytes are split into K and V because they have different layouts
// in most vendor kernels (K is tiled, V is transposed differently).
type KVBlock struct {
	K   []byte   // Key tensor bytes
	V   []byte   // Value tensor bytes
	Src KVLayout // Layout descriptor for these bytes
}

// Reformat converts a KVBlock from its source layout to the target layout.
//
// If src and dst are compatible (same vendor + shape), it returns the input
// unchanged — zero allocation, zero copy. This means the common case
// (same-vendor prefill and decode) has no overhead at all.
//
// Otherwise it converts: src → canonical → dst.
//
// The returned KVBlock always has Src == dst.
func Reformat(block KVBlock, dst KVLayout) (KVBlock, error) {
	src := block.Src

	// Validate both layouts are consistent
	if err := src.Validate(); err != nil {
		return KVBlock{}, fmt.Errorf("invalid source layout: %w", err)
	}
	if err := dst.Validate(); err != nil {
		return KVBlock{}, fmt.Errorf("invalid destination layout: %w", err)
	}

	// Shape must match — we reformat bytes, not reshape tensors
	if src.NumKVHeads != dst.NumKVHeads || src.HeadDim != dst.HeadDim ||
		src.BlockSize != dst.BlockSize || src.Dtype != dst.Dtype {
		return KVBlock{}, fmt.Errorf(
			"shape mismatch: src(%d heads, %d dim, %d block, %s) != dst(%d heads, %d dim, %d block, %s)",
			src.NumKVHeads, src.HeadDim, src.BlockSize, src.Dtype,
			dst.NumKVHeads, dst.HeadDim, dst.BlockSize, dst.Dtype,
		)
	}

	// Fast path: same layout, no work needed
	if Compatible(src, dst) {
		return block, nil
	}

	// Step 1: decode source bytes → canonical float32 arrays
	kCanon, vCanon, err := decodeToCanonical(block.K, block.V, src)
	if err != nil {
		return KVBlock{}, fmt.Errorf("decode from %s: %w", src.VendorClass, err)
	}

	// Step 2: encode canonical float32 arrays → destination bytes
	kDst, vDst, err := encodeFromCanonical(kCanon, vCanon, dst)
	if err != nil {
		return KVBlock{}, fmt.Errorf("encode to %s: %w", dst.VendorClass, err)
	}

	return KVBlock{K: kDst, V: vDst, Src: dst}, nil
}

// ─── Canonical representation ─────────────────────────────────────────────────
//
// Internally, the codec works in a simple float32 array with shape:
//   [num_kv_heads][block_size][head_dim]
//
// This is the most natural, row-major layout. No tiling, no swizzling.
// Every vendor's decode function maps its byte layout → this shape.
// Every vendor's encode function maps this shape → its byte layout.

// canonicalSize returns the number of float32 elements in the canonical K or V.
func canonicalSize(l KVLayout) int {
	return l.NumKVHeads * l.BlockSize * l.HeadDim
}

// canonicalIndex returns the flat index into the canonical array for
// element at [head][token][dim].
func canonicalIndex(l KVLayout, head, token, dim int) int {
	return head*l.BlockSize*l.HeadDim + token*l.HeadDim + dim
}

// ─── Dispatch: decode source → canonical ─────────────────────────────────────

func decodeToCanonical(kBytes, vBytes []byte, src KVLayout) (kCanon, vCanon []float32, err error) {
	switch src.VendorClass {
	case VendorCanonical:
		kCanon = bytesToFloat32(kBytes, src.Dtype)
		vCanon = bytesToFloat32(vBytes, src.Dtype)
	case VendorNvidiaAmpere, VendorNvidiaHopper:
		kCanon, vCanon, err = nvidiaDecodeToCanonical(kBytes, vBytes, src)
	case VendorAmdCdna2, VendorAmdCdna3:
		kCanon, vCanon, err = amdDecodeToCanonical(kBytes, vBytes, src)
	case VendorIntelGaudi2, VendorIntelGaudi3:
		kCanon, vCanon, err = intelDecodeToCanonical(kBytes, vBytes, src)
	default:
		err = fmt.Errorf("unknown vendor class: %s", src.VendorClass)
	}
	return
}

// ─── Dispatch: canonical → encode destination ─────────────────────────────────

func encodeFromCanonical(kCanon, vCanon []float32, dst KVLayout) (kBytes, vBytes []byte, err error) {
	switch dst.VendorClass {
	case VendorCanonical:
		kBytes = float32ToBytes(kCanon, dst.Dtype)
		vBytes = float32ToBytes(vCanon, dst.Dtype)
	case VendorNvidiaAmpere, VendorNvidiaHopper:
		kBytes, vBytes, err = nvidiaEncodeFromCanonical(kCanon, vCanon, dst)
	case VendorAmdCdna2, VendorAmdCdna3:
		kBytes, vBytes, err = amdEncodeFromCanonical(kCanon, vCanon, dst)
	case VendorIntelGaudi2, VendorIntelGaudi3:
		kBytes, vBytes, err = intelEncodeFromCanonical(kCanon, vCanon, dst)
	default:
		err = fmt.Errorf("unknown vendor class: %s", dst.VendorClass)
	}
	return
}
