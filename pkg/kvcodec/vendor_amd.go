package kvcodec

// ─── AMD CDNA2 / CDNA3 KV cache layout ───────────────────────────────────────
//
// Based on the vLLM ROCm/HIP paged attention kernel layout.
// Source: ROCm/vllm vllm/attention/ops/paged_attn.py, split_kv_cache():
//
//   x = 16 // kv_cache.element_size()
//   key_cache = key_cache.view(num_blocks, num_kv_heads, head_size // x, -1, x)
//   value_cache = value_cache.view(num_blocks, num_kv_heads, head_size, -1)
//
// This gives the SAME x values as NVIDIA for each dtype:
//   bf16 (2 bytes): x = 16 // 2 = 8
//   fp16 (2 bytes): x = 16 // 2 = 8
//   fp32 (4 bytes): x = 16 // 4 = 4
//   fp8  (1 byte):  x = 16 // 1 = 16
//
// IMPORTANT: The K and V layouts are BYTE-IDENTICAL to NVIDIA's vLLM layout
// for the same dtype. The barrier to NVIDIA↔AMD KV transfer in vLLM is the
// NIXL handshake enforcement (different attention_backend), NOT byte incompatibility.
// If the handshake check is bypassed, NVIDIA and AMD bytes are mutually readable.
//
// kv-codec still correctly handles:
//   - GPU (NVIDIA/AMD) ↔ Intel Gaudi (real byte incompatibility)
//   - Future AMD hardware that may adopt different layouts
//   - Documenting the actual layout for auditing purposes
//
// CDNA2 vs CDNA3 use the same logical layout.
//
// KEY tensor layout:   [num_kv_heads, head_dim/x, block_size, x]
// VALUE tensor layout: [num_kv_heads, head_dim, block_size]
//
// Transform for K:
//   canonical[h][t][d] ↔ amd_k[h][d/x][t][d%x]
//
// Transform for V:
//   canonical[h][t][d] ↔ amd_v[h][d][t]            (identical to NVIDIA V)

func amdXFactor(dtype Dtype) int {
	// Formula: 16 // element_size  (from ROCm/vllm split_kv_cache)
	// Matches nvidiaXFactor for all dtypes.
	switch dtype {
	case DtypeFP8:
		return 16 // 16 // 1
	case DtypeFP32:
		return 4  // 16 // 4
	default: // bf16, fp16
		return 8  // 16 // 2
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
