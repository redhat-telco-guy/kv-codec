package kvcodec

// ─── NVIDIA Ampere / Hopper KV cache layout ───────────────────────────────────
//
// Based on the vLLM PagedAttention CUDA kernel layout (paged_attention_v1/v2).
// Source: vLLM csrc/attention/attention_kernels.cu
//
// KEY tensor layout:
//   Stored as: [num_kv_heads, head_dim/x, block_size, x]
//   Where x = 8 for bf16/fp16 (vectorization factor matching 128-bit loads)
//         x = 4 for fp32
//         x = 16 for fp8
//
//   This layout exists so the CUDA kernel can do 128-bit coalesced loads
//   of x consecutive elements along the head_dim axis, which maps
//   efficiently to NVIDIA tensor core inputs.
//
// VALUE tensor layout:
//   Stored as: [num_kv_heads, head_dim, block_size]
//
//   V is transposed relative to K because the attention computation
//   reads V differently: for each output position, it needs all tokens'
//   V vectors, so block_size is the innermost (fastest-varying) axis.
//
// Canonical layout (our internal format):
//   Both K and V: [num_kv_heads, block_size, head_dim]
//   Natural row-major, no tiling.
//
// Transform for K:
//   canonical[h][t][d] ↔ nvidia_k[h][d/x][t][d%x]
//
// Transform for V:
//   canonical[h][t][d] ↔ nvidia_v[h][d][t]

func nvidiaXFactor(dtype Dtype) int {
	switch dtype {
	case DtypeFP8:
		return 16
	case DtypeFP32:
		return 4
	default: // bf16, fp16
		return 8
	}
}

// ─── Decode: NVIDIA bytes → canonical float32 ─────────────────────────────────

func nvidiaDecodeToCanonical(kBytes, vBytes []byte, l KVLayout) ([]float32, []float32, error) {
	x := nvidiaXFactor(l.Dtype)
	H := l.NumKVHeads
	T := l.BlockSize
	D := l.HeadDim

	// Decode K: nvidia layout [H, D/x, T, x] → canonical [H, T, D]
	kRaw := bytesToFloat32(kBytes, l.Dtype)
	kCanon := make([]float32, H*T*D)
	for h := 0; h < H; h++ {
		for dGroup := 0; dGroup < D/x; dGroup++ {
			for t := 0; t < T; t++ {
				for xi := 0; xi < x; xi++ {
					d := dGroup*x + xi
					// nvidia K flat index: h*(D/x*T*x) + dGroup*(T*x) + t*x + xi
					srcIdx := h*(D/x*T*x) + dGroup*(T*x) + t*x + xi
					// canonical flat index: h*(T*D) + t*D + d
					dstIdx := canonicalIndex(l, h, t, d)
					kCanon[dstIdx] = kRaw[srcIdx]
				}
			}
		}
	}

	// Decode V: nvidia layout [H, D, T] → canonical [H, T, D]
	vRaw := bytesToFloat32(vBytes, l.Dtype)
	vCanon := make([]float32, H*T*D)
	for h := 0; h < H; h++ {
		for d := 0; d < D; d++ {
			for t := 0; t < T; t++ {
				// nvidia V flat index: h*(D*T) + d*T + t
				srcIdx := h*D*T + d*T + t
				// canonical flat index: h*(T*D) + t*D + d
				dstIdx := canonicalIndex(l, h, t, d)
				vCanon[dstIdx] = vRaw[srcIdx]
			}
		}
	}

	return kCanon, vCanon, nil
}

// ─── Encode: canonical float32 → NVIDIA bytes ─────────────────────────────────

func nvidiaEncodeFromCanonical(kCanon, vCanon []float32, l KVLayout) ([]byte, []byte, error) {
	x := nvidiaXFactor(l.Dtype)
	H := l.NumKVHeads
	T := l.BlockSize
	D := l.HeadDim

	// Encode K: canonical [H, T, D] → nvidia [H, D/x, T, x]
	kNv := make([]float32, H*T*D)
	for h := 0; h < H; h++ {
		for t := 0; t < T; t++ {
			for d := 0; d < D; d++ {
				dGroup := d / x
				xi := d % x
				srcIdx := canonicalIndex(l, h, t, d)
				dstIdx := h*(D/x*T*x) + dGroup*(T*x) + t*x + xi
				kNv[dstIdx] = kCanon[srcIdx]
			}
		}
	}

	// Encode V: canonical [H, T, D] → nvidia [H, D, T]
	vNv := make([]float32, H*T*D)
	for h := 0; h < H; h++ {
		for t := 0; t < T; t++ {
			for d := 0; d < D; d++ {
				srcIdx := canonicalIndex(l, h, t, d)
				dstIdx := h*D*T + d*T + t
				vNv[dstIdx] = vCanon[srcIdx]
			}
		}
	}

	return float32ToBytes(kNv, l.Dtype), float32ToBytes(vNv, l.Dtype), nil
}
