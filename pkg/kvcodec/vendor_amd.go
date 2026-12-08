package kvcodec

// ─── AMD CDNA2 / CDNA3 KV cache layout ───────────────────────────────────────
//
// Based on the vLLM ROCm/HIP paged attention kernel layout.
// Source: vLLM csrc/attention/attention_rocm.cu and rocm_ops.
//
// AMD's matrix cores (MFMA instructions) prefer wider vectorization than
// NVIDIA's tensor cores. The key difference from NVIDIA:
//   - AMD K tensor uses x=16 for bf16/fp16 (vs NVIDIA's x=8)
//   - AMD V tensor uses the same transposed layout as NVIDIA
//
// KEY tensor layout:
//   Stored as: [num_kv_heads, head_dim/x, block_size, x]
//   Where x = 16 for bf16/fp16 (MFMA prefers 256-bit / 16-element loads)
//         x = 8  for fp32
//         x = 32 for fp8
//
//   CDNA2 vs CDNA3 use the same logical layout — CDNA3 (MI300X) has
//   larger SRAM and different wavefront sizes but the KV cache layout
//   as seen from the kernel is identical.
//
// VALUE tensor layout:
//   Same as NVIDIA: [num_kv_heads, head_dim, block_size]
//
// Transform for K:
//   canonical[h][t][d] ↔ amd_k[h][d/x][t][d%x]   (same formula, different x)
//
// Transform for V:
//   canonical[h][t][d] ↔ amd_v[h][d][t]            (identical to NVIDIA V)

func amdXFactor(dtype Dtype) int {
	switch dtype {
	case DtypeFP8:
		return 32
	case DtypeFP32:
		return 8
	default: // bf16, fp16
		return 16
	}
}

// ─── Decode: AMD bytes → canonical float32 ────────────────────────────────────

func amdDecodeToCanonical(kBytes, vBytes []byte, l KVLayout) ([]float32, []float32, error) {
	x := amdXFactor(l.Dtype)
	H := l.NumKVHeads
	T := l.BlockSize
	D := l.HeadDim

	// Decode K: amd layout [H, D/x, T, x] → canonical [H, T, D]
	// Same formula as NVIDIA — only x differs
	kRaw := bytesToFloat32(kBytes, l.Dtype)
	kCanon := make([]float32, H*T*D)
	for h := 0; h < H; h++ {
		for dGroup := 0; dGroup < D/x; dGroup++ {
			for t := 0; t < T; t++ {
				for xi := 0; xi < x; xi++ {
					d := dGroup*x + xi
					srcIdx := h*(D/x*T*x) + dGroup*(T*x) + t*x + xi
					dstIdx := canonicalIndex(l, h, t, d)
					kCanon[dstIdx] = kRaw[srcIdx]
				}
			}
		}
	}

	// Decode V: amd layout [H, D, T] → canonical [H, T, D]
	// Identical to NVIDIA V decode
	vRaw := bytesToFloat32(vBytes, l.Dtype)
	vCanon := make([]float32, H*T*D)
	for h := 0; h < H; h++ {
		for d := 0; d < D; d++ {
			for t := 0; t < T; t++ {
				srcIdx := h*D*T + d*T + t
				dstIdx := canonicalIndex(l, h, t, d)
				vCanon[dstIdx] = vRaw[srcIdx]
			}
		}
	}

	return kCanon, vCanon, nil
}

// ─── Encode: canonical float32 → AMD bytes ────────────────────────────────────

func amdEncodeFromCanonical(kCanon, vCanon []float32, l KVLayout) ([]byte, []byte, error) {
	x := amdXFactor(l.Dtype)
	H := l.NumKVHeads
	T := l.BlockSize
	D := l.HeadDim

	// Encode K: canonical [H, T, D] → amd [H, D/x, T, x]
	kAmd := make([]float32, H*T*D)
	for h := 0; h < H; h++ {
		for t := 0; t < T; t++ {
			for d := 0; d < D; d++ {
				dGroup := d / x
				xi := d % x
				srcIdx := canonicalIndex(l, h, t, d)
				dstIdx := h*(D/x*T*x) + dGroup*(T*x) + t*x + xi
				kAmd[dstIdx] = kCanon[srcIdx]
			}
		}
	}

	// Encode V: canonical [H, T, D] → amd [H, D, T]
	vAmd := make([]float32, H*T*D)
	for h := 0; h < H; h++ {
		for t := 0; t < T; t++ {
			for d := 0; d < D; d++ {
				srcIdx := canonicalIndex(l, h, t, d)
				dstIdx := h*D*T + d*T + t
				vAmd[dstIdx] = vCanon[srcIdx]
			}
		}
	}

	return float32ToBytes(kAmd, l.Dtype), float32ToBytes(vAmd, l.Dtype), nil
}
