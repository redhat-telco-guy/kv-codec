package kvcodec

// ─── Intel Gaudi2 / Gaudi3 KV cache layout ────────────────────────────────────
//
// Based on Intel SynapseAI / habana_frameworks attention operator layout.
// Source: Intel Gaudi LLM reference implementations and vLLM-fork for Gaudi.
//
// Gaudi's TPC (Tensor Processing Core) matrix engine prefers a layout where
// the token dimension (sequence position) is the outermost varying dimension,
// and head_dim is the innermost. This is DIFFERENT from both NVIDIA and AMD,
// which put head_dim groups as the outer and token as inner in the K tensor.
//
// KEY tensor layout:
//   Stored as: [num_kv_heads, block_size, head_dim]
//
//   This is IDENTICAL to our canonical format for K.
//   Gaudi can load K efficiently because its TPC matrix engine prefers
//   contiguous head_dim reads and sequential token iteration.
//
// VALUE tensor layout:
//   Stored as: [num_kv_heads, block_size, head_dim]
//
//   ALSO identical to canonical. Unlike NVIDIA and AMD, Gaudi does NOT
//   transpose the V tensor — both K and V share the same layout.
//   This simplifies transfers from Gaudi but means Gaudi→NVIDIA/AMD requires
//   the V transpose.
//
// Transform for K:
//   canonical[h][t][d] ↔ gaudi_k[h][t][d]  (identity — no reordering!)
//
// Transform for V:
//   canonical[h][t][d] ↔ gaudi_v[h][t][d]  (identity — no reordering!)
//
// Cost: Gaudi↔Gaudi is zero-copy (compatible layouts).
//       Gaudi→NVIDIA/AMD requires only the V transpose (K is free).
//       NVIDIA/AMD→Gaudi requires detile K (V transpose is reversed).
//
// Note on Gaudi3: Gaudi3 introduces a larger block size default (32 vs 16
// for Gaudi2) and wider VLIW execution, but the KV cache layout as seen
// from the attention operator is the same as Gaudi2.

// ─── Decode: Intel Gaudi bytes → canonical float32 ───────────────────────────

func intelDecodeToCanonical(kBytes, vBytes []byte, l KVLayout) ([]float32, []float32, error) {
	// Gaudi layout is [H, T, D] for both K and V — identical to canonical.
	// So decode is just a dtype conversion; no index permutation needed.
	kCanon := bytesToFloat32(kBytes, l.Dtype)
	vCanon := bytesToFloat32(vBytes, l.Dtype)
	return kCanon, vCanon, nil
}

// ─── Encode: canonical float32 → Intel Gaudi bytes ───────────────────────────

func intelEncodeFromCanonical(kCanon, vCanon []float32, l KVLayout) ([]byte, []byte, error) {
	// Canonical is [H, T, D] — same as Gaudi. Just dtype-encode.
	kBytes := float32ToBytes(kCanon, l.Dtype)
	vBytes := float32ToBytes(vCanon, l.Dtype)
	return kBytes, vBytes, nil
}
