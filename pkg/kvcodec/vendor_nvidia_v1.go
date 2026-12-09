package kvcodec

// ─── vLLM v1 interleaved KV cache layouts ────────────────────────────────────
//
// In vLLM v1, the reshape_and_cache_flash kernel writes K and V INTERLEAVED
// into a single tensor per block. This is fundamentally different from
// vLLM v0's separate K and V tensors.
//
// vLLM v1 shape: [num_blocks, num_kv_heads, block_size, 2 * head_size]
//   - First head_size elements of the last dim = K
//   - Last  head_size elements of the last dim = V
//
// Source: vllm/v1/attention/backends/flash_attn.py
//         vllm/v1/attention/backends/flashinfer.py
//         vllm/v1/kv_cache_layout.py (KVCacheLayout enum)
//
// ─── Two per-block sub-layouts ────────────────────────────────────────────────
//
//   VendorNvidiaV1LBHNC — FLASH_ATTN default (env VLLM_KV_CACHE_LAYOUT=LBHNC)
//     Layout name in vLLM: LBHNC (Layer-Block-Head-Num_tokens-Channel)
//     Per-block shape:     [num_kv_heads, block_size, 2*head_size]  — heads first
//     K slice: data[h, t, 0:D]   canonical K[h,t,d]
//     V slice: data[h, t, D:2D]  canonical V[h,t,d]
//
//   VendorNvidiaV1LBNHC — FlashInfer default (env VLLM_KV_CACHE_LAYOUT=LBNHC)
//     Layout name in vLLM: LBNHC (Layer-Block-Num_tokens-Head-Channel)
//     Per-block shape:     [block_size, num_kv_heads, 2*head_size]  — tokens first
//     K slice: data[t, h, 0:D]   canonical K[h,t,d]
//     V slice: data[t, h, D:2D]  canonical V[h,t,d]
//
// ─── API convention for v1 interleaved formats ────────────────────────────────
//
//   KVBlock.K = the full interleaved tensor bytes (all of K and V combined)
//   KVBlock.V = nil  (not used for v1 layouts; V is embedded in K's bytes)
//
// ─── Conversion between LBHNC and LBNHC ──────────────────────────────────────
//
//   Both go through canonical [H, T, D] intermediate:
//
//   LBHNC → canonical: split [H,T,2D] → K[H,T,D] + V[H,T,D]
//   LBNHC → canonical: split [T,H,2D] → K[H,T,D] + V[H,T,D]  (also transposes H↔T)
//
//   canonical → LBHNC: interleave K+V → [H,T,2D]
//   canonical → LBNHC: interleave K+V → [T,H,2D]  (also transposes T↔H)

import "fmt"

// ─── LBHNC (FLASH_ATTN default): [H, T, 2D] ──────────────────────────────────

// v1LBHNCDecodeToCanonical decodes a vLLM v1 LBHNC interleaved block to
// canonical float32 K and V arrays.
//
// Input kvBytes: interleaved [num_kv_heads, block_size, 2*head_dim] tensor.
// The first head_dim channels are K; the next head_dim channels are V.
func v1LBHNCDecodeToCanonical(kvBytes []byte, l KVLayout) ([]float32, []float32, error) {
	H, T, D := l.NumKVHeads, l.BlockSize, l.HeadDim
	want := H * T * 2 * D * l.Dtype.BytesPerElement()
	if len(kvBytes) != want {
		return nil, nil, fmt.Errorf(
			"v1 LBHNC decode: expected %d bytes [H=%d,T=%d,2D=%d], got %d",
			want, H, T, 2*D, len(kvBytes))
	}

	raw := bytesToFloat32(kvBytes, l.Dtype) // flat [H*T*2D]
	kCanon := make([]float32, H*T*D)
	vCanon := make([]float32, H*T*D)

	for h := 0; h < H; h++ {
		for t := 0; t < T; t++ {
			base := h*T*2*D + t*2*D
			for d := 0; d < D; d++ {
				// canonical index: h*T*D + t*D + d
				ci := h*T*D + t*D + d
				kCanon[ci] = raw[base+d]
				vCanon[ci] = raw[base+D+d]
			}
		}
	}
	return kCanon, vCanon, nil
}

// v1LBHNCEncodeFromCanonical encodes canonical K and V to a vLLM v1 LBHNC
// interleaved block.
//
// Returns: (kvBytes, nil, nil) where kvBytes is [H, T, 2D] interleaved.
// The nil second return value signals that V is embedded in kvBytes.
func v1LBHNCEncodeFromCanonical(kCanon, vCanon []float32, l KVLayout) ([]byte, []byte, error) {
	H, T, D := l.NumKVHeads, l.BlockSize, l.HeadDim
	kv := make([]float32, H*T*2*D)

	for h := 0; h < H; h++ {
		for t := 0; t < T; t++ {
			base := h*T*2*D + t*2*D
			for d := 0; d < D; d++ {
				ci := h*T*D + t*D + d
				kv[base+d]   = kCanon[ci]
				kv[base+D+d] = vCanon[ci]
			}
		}
	}
	return float32ToBytes(kv, l.Dtype), nil, nil
}

// ─── LBNHC (FlashInfer default): [T, H, 2D] ──────────────────────────────────

// v1LBNHCDecodeToCanonical decodes a vLLM v1 LBNHC interleaved block to
// canonical float32 K and V arrays.
//
// Input kvBytes: interleaved [block_size, num_kv_heads, 2*head_dim] tensor.
// Tokens are outermost — the inverse axis order of LBHNC.
func v1LBNHCDecodeToCanonical(kvBytes []byte, l KVLayout) ([]float32, []float32, error) {
	H, T, D := l.NumKVHeads, l.BlockSize, l.HeadDim
	want := T * H * 2 * D * l.Dtype.BytesPerElement()
	if len(kvBytes) != want {
		return nil, nil, fmt.Errorf(
			"v1 LBNHC decode: expected %d bytes [T=%d,H=%d,2D=%d], got %d",
			want, T, H, 2*D, len(kvBytes))
	}

	raw := bytesToFloat32(kvBytes, l.Dtype) // flat [T*H*2D]
	kCanon := make([]float32, H*T*D)
	vCanon := make([]float32, H*T*D)

	for t := 0; t < T; t++ {
		for h := 0; h < H; h++ {
			base := t*H*2*D + h*2*D
			for d := 0; d < D; d++ {
				// canonical index: h*T*D + t*D + d
				ci := h*T*D + t*D + d
				kCanon[ci] = raw[base+d]
				vCanon[ci] = raw[base+D+d]
			}
		}
	}
	return kCanon, vCanon, nil
}

// v1LBNHCEncodeFromCanonical encodes canonical K and V to a vLLM v1 LBNHC
// interleaved block.
//
// Returns: (kvBytes, nil, nil) where kvBytes is [T, H, 2D] interleaved.
func v1LBNHCEncodeFromCanonical(kCanon, vCanon []float32, l KVLayout) ([]byte, []byte, error) {
	H, T, D := l.NumKVHeads, l.BlockSize, l.HeadDim
	kv := make([]float32, T*H*2*D)

	for t := 0; t < T; t++ {
		for h := 0; h < H; h++ {
			base := t*H*2*D + h*2*D
			for d := 0; d < D; d++ {
				ci := h*T*D + t*D + d
				kv[base+d]   = kCanon[ci]
				kv[base+D+d] = vCanon[ci]
			}
		}
	}
	return float32ToBytes(kv, l.Dtype), nil, nil
}
