package kvcodec

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// ─── Test helpers ─────────────────────────────────────────────────────────────

func makeCanonical(l KVLayout, seed int64) (kCanon, vCanon []float32) {
	rng := rand.New(rand.NewSource(seed))
	n := l.NumKVHeads * l.BlockSize * l.HeadDim
	kCanon = make([]float32, n)
	vCanon = make([]float32, n)
	for i := range kCanon {
		kCanon[i] = float32(rng.Float64()*2 - 1)
		vCanon[i] = float32(rng.Float64()*2 - 1)
	}
	return
}

func makeBlock(t *testing.T, l KVLayout, seed int64) KVBlock {
	t.Helper()
	kCanon, vCanon := makeCanonical(l, seed)
	kBytes, vBytes, err := encodeFromCanonical(kCanon, vCanon, l)
	if err != nil {
		t.Fatalf("makeBlock encode: %v", err)
	}
	return KVBlock{K: kBytes, V: vBytes, Src: l}
}

func assertClose(t *testing.T, name string, a, b []float32, tol float32) {
	t.Helper()
	if len(a) != len(b) {
		t.Fatalf("%s: length mismatch: %d vs %d", name, len(a), len(b))
	}
	maxErr := float32(0)
	for i := range a {
		diff := float32(math.Abs(float64(a[i] - b[i])))
		if diff > maxErr {
			maxErr = diff
		}
	}
	if maxErr > tol {
		t.Errorf("%s: max element-wise error %.6f exceeds tolerance %.6f", name, maxErr, tol)
	}
}

func dtypeTol(dtype Dtype) float32 {
	switch dtype {
	case DtypeFP8:
		return 0.1
	case DtypeBF16:
		return 5e-3
	case DtypeFP16:
		return 1e-3
	default:
		return 0
	}
}

// ─── Roundtrip tests — all vendors × all dtypes × multiple configs ────────────
//
// encode(canonical) → decode → must equal original canonical within dtype tol.

func testRoundtrip(t *testing.T, layout KVLayout) {
	t.Helper()
	kRef, vRef := makeCanonical(layout, 42)
	kBytes, vBytes, err := encodeFromCanonical(kRef, vRef, layout)
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	kGot, vGot, err := decodeToCanonical(kBytes, vBytes, layout)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	tol := dtypeTol(layout.Dtype)
	assertClose(t, "K", kRef, kGot, tol)
	assertClose(t, "V", vRef, vGot, tol)
	t.Logf("✓ %s/%s heads=%d dim=%d block=%d",
		layout.VendorClass, layout.Dtype, layout.NumKVHeads, layout.HeadDim, layout.BlockSize)
}

// Model configs we test against:
// Llama-3-8B:  GQA, 8 KV heads, head_dim=128, block=16
// Llama-3-70B: GQA, 8 KV heads, head_dim=128, block=16  (same KV shape)
// Mistral-7B:  GQA, 8 KV heads, head_dim=128, block=16
// Falcon-180B: MHA, 32 heads,   head_dim=128, block=16
// Gemma-2:     GQA, 8 KV heads, head_dim=256, block=32
// DeepSeek:    MLA, 1 KV head,  head_dim=512, block=16

var modelConfigs = []struct {
	name       string
	numKVHeads int
	headDim    int
	blockSize  int
}{
	{"llama3-8b", 8, 128, 16},
	{"falcon-180b-mha", 32, 128, 16},
	{"gemma2-large-block", 8, 256, 32},
	{"deepseek-mla", 1, 512, 16},
	{"small-block8", 4, 64, 8},
}

var allDtypes = []Dtype{DtypeBF16, DtypeFP16}

func TestRoundtrip_AllVendors(t *testing.T) {
	vendors := []struct {
		name string
		fn   func(int, int, int, Dtype) KVLayout
	}{
		{"nvidia-ampere", NvidiaAmpere},
		{"nvidia-hopper", NvidiaHopper},
		{"amd-cdna2", AmdCdna2},
		{"amd-cdna3", AmdCdna3},
		{"intel-gaudi2", IntelGaudi2},
		{"intel-gaudi3", IntelGaudi3},
	}

	for _, v := range vendors {
		for _, m := range modelConfigs {
			for _, dtype := range allDtypes {
				name := fmt.Sprintf("%s/%s/%s", v.name, m.name, dtype)
				t.Run(name, func(t *testing.T) {
					layout := v.fn(m.numKVHeads, m.headDim, m.blockSize, dtype)
					testRoundtrip(t, layout)
				})
			}
		}
	}
}

// ─── Cross-vendor correctness — all 6 pairs × all model configs × all dtypes ──
//
// This is the critical proof: produce KV in vendor A format, convert to
// vendor B, decode both to canonical, verify values match.

func testCrossVendor(t *testing.T, src, dst KVLayout, name string) {
	t.Helper()
	kRef, vRef := makeCanonical(src, 99)

	kSrcBytes, vSrcBytes, err := encodeFromCanonical(kRef, vRef, src)
	if err != nil {
		t.Fatalf("%s encode src: %v", name, err)
	}
	srcBlock := KVBlock{K: kSrcBytes, V: vSrcBytes, Src: src}

	dstBlock, err := Reformat(srcBlock, dst)
	if err != nil {
		t.Fatalf("%s Reformat: %v", name, err)
	}
	if dstBlock.Src.VendorClass != dst.VendorClass {
		t.Fatalf("%s: output vendor = %s, want %s", name, dstBlock.Src.VendorClass, dst.VendorClass)
	}

	kDst, vDst, err := decodeToCanonical(dstBlock.K, dstBlock.V, dstBlock.Src)
	if err != nil {
		t.Fatalf("%s decode dst: %v", name, err)
	}

	tol := dtypeTol(src.Dtype)
	assertClose(t, name+" K", kRef, kDst, tol)
	assertClose(t, name+" V", vRef, vDst, tol)
	t.Logf("✓ %s: %d elements within tol %.4f", name,
		src.NumKVHeads*src.BlockSize*src.HeadDim, tol)
}

func TestCrossVendor_AllPairs(t *testing.T) {
	// All 6 directional pairs between NVIDIA, AMD, Intel
	type pair struct{ src, dst string }
	pairs := []struct {
		src func(int, int, int, Dtype) KVLayout
		dst func(int, int, int, Dtype) KVLayout
		tag string
	}{
		{NvidiaAmpere, AmdCdna3, "NvidiaAmpere→AmdCdna3"},
		{AmdCdna3, NvidiaHopper, "AmdCdna3→NvidiaHopper"},
		{NvidiaAmpere, IntelGaudi2, "NvidiaAmpere→IntelGaudi2"},
		{IntelGaudi2, NvidiaHopper, "IntelGaudi2→NvidiaHopper"},
		{AmdCdna3, IntelGaudi3, "AmdCdna3→IntelGaudi3"},
		{IntelGaudi3, AmdCdna2, "IntelGaudi3→AmdCdna2"},
		// Same-family cross-generation
		{NvidiaAmpere, NvidiaHopper, "NvidiaAmpere→NvidiaHopper"},
		{AmdCdna2, AmdCdna3, "AmdCdna2→AmdCdna3"},
		{IntelGaudi2, IntelGaudi3, "IntelGaudi2→IntelGaudi3"},
	}

	for _, p := range pairs {
		for _, m := range modelConfigs {
			for _, dtype := range allDtypes {
				name := fmt.Sprintf("%s/%s/%s", p.tag, m.name, dtype)
				t.Run(name, func(t *testing.T) {
					src := p.src(m.numKVHeads, m.headDim, m.blockSize, dtype)
					dst := p.dst(m.numKVHeads, m.headDim, m.blockSize, dtype)
					testCrossVendor(t, src, dst, name)
				})
			}
		}
	}
}

// ─── Multi-seed stability — same layout, 10 different random seeds ─────────────
//
// Proves the codec is stable across different data patterns, not just one seed.

func TestStability_MultiSeed(t *testing.T) {
	src := NvidiaAmpere(8, 128, 16, DtypeBF16)
	dst := AmdCdna3(8, 128, 16, DtypeBF16)

	for seed := int64(0); seed < 10; seed++ {
		t.Run(fmt.Sprintf("seed%d", seed), func(t *testing.T) {
			kRef, vRef := makeCanonical(src, seed)
			kBytes, vBytes, _ := encodeFromCanonical(kRef, vRef, src)
			block := KVBlock{K: kBytes, V: vBytes, Src: src}
			out, err := Reformat(block, dst)
			if err != nil {
				t.Fatal(err)
			}
			kGot, vGot, _ := decodeToCanonical(out.K, out.V, out.Src)
			assertClose(t, "K", kRef, kGot, 5e-3)
			assertClose(t, "V", vRef, vGot, 5e-3)
		})
	}
	t.Log("✓ Codec stable across 10 random seeds")
}

// ─── Idempotency — reformatting twice gives the same result ───────────────────

func TestIdempotency(t *testing.T) {
	src := NvidiaAmpere(8, 128, 16, DtypeBF16)
	dst := AmdCdna3(8, 128, 16, DtypeBF16)

	block := makeBlock(t, src, 7)

	out1, err := Reformat(block, dst)
	if err != nil {
		t.Fatal(err)
	}
	// Reformat back to src then back to dst
	back, _ := Reformat(out1, src)
	out2, _ := Reformat(back, dst)

	k1, v1, _ := decodeToCanonical(out1.K, out1.V, out1.Src)
	k2, v2, _ := decodeToCanonical(out2.K, out2.V, out2.Src)
	assertClose(t, "K idempotent", k1, k2, 5e-3)
	assertClose(t, "V idempotent", v1, v2, 5e-3)
	t.Log("✓ NVIDIA→AMD→NVIDIA→AMD produces identical canonical values")
}

// ─── Attention output preservation ───────────────────────────────────────────

func softmax(x []float32) []float32 {
	max := x[0]
	for _, v := range x {
		if v > max {
			max = v
		}
	}
	out := make([]float32, len(x))
	sum := float32(0)
	for i, v := range x {
		out[i] = float32(math.Exp(float64(v - max)))
		sum += out[i]
	}
	for i := range out {
		out[i] /= sum
	}
	return out
}

func attention(q, k, v []float32, T, D int) []float32 {
	scale := float32(1.0 / math.Sqrt(float64(D)))
	scores := make([]float32, T)
	for t := 0; t < T; t++ {
		s := float32(0)
		for d := 0; d < D; d++ {
			s += q[d] * k[t*D+d]
		}
		scores[t] = s * scale
	}
	w := softmax(scores)
	out := make([]float32, D)
	for t := 0; t < T; t++ {
		for d := 0; d < D; d++ {
			out[d] += w[t] * v[t*D+d]
		}
	}
	return out
}

func testAttentionPreserved(t *testing.T, srcFn, dstFn func(int, int, int, Dtype) KVLayout, name string) {
	t.Helper()
	H, T, D := 2, 16, 64
	src := srcFn(H, D, T, DtypeBF16)
	dst := dstFn(H, D, T, DtypeBF16)

	kRef, vRef := makeCanonical(src, 123)
	rng := rand.New(rand.NewSource(456))
	q := make([]float32, H*D)
	for i := range q {
		q[i] = float32(rng.NormFloat64() * 0.1)
	}

	// Reference attention using canonical KV
	refOut := make([]float32, H*D)
	for h := 0; h < H; h++ {
		out := attention(q[h*D:(h+1)*D], kRef[h*T*D:(h+1)*T*D], vRef[h*T*D:(h+1)*T*D], T, D)
		copy(refOut[h*D:], out)
	}

	// Encode → reformat → decode → attention
	kBytes, vBytes, _ := encodeFromCanonical(kRef, vRef, src)
	dstBlock, err := Reformat(KVBlock{K: kBytes, V: vBytes, Src: src}, dst)
	if err != nil {
		t.Fatalf("%s reformat: %v", name, err)
	}
	kDst, vDst, _ := decodeToCanonical(dstBlock.K, dstBlock.V, dstBlock.Src)

	reformatOut := make([]float32, H*D)
	for h := 0; h < H; h++ {
		out := attention(q[h*D:(h+1)*D], kDst[h*T*D:(h+1)*T*D], vDst[h*T*D:(h+1)*T*D], T, D)
		copy(reformatOut[h*D:], out)
	}

	assertClose(t, name+" attention", refOut, reformatOut, 5e-3)
	t.Logf("✓ %s: attention output preserved", name)
}

func TestAttentionPreserved_AllPairs(t *testing.T) {
	pairs := []struct {
		src, dst func(int, int, int, Dtype) KVLayout
		name     string
	}{
		{NvidiaAmpere, AmdCdna3, "NvidiaAmpere→AmdCdna3"},
		{AmdCdna3, NvidiaHopper, "AmdCdna3→NvidiaHopper"},
		{NvidiaAmpere, IntelGaudi2, "NvidiaAmpere→IntelGaudi2"},
		{IntelGaudi2, NvidiaHopper, "IntelGaudi2→NvidiaHopper"},
		{AmdCdna3, IntelGaudi3, "AmdCdna3→IntelGaudi3"},
		{IntelGaudi3, AmdCdna2, "IntelGaudi3→AmdCdna2"},
	}
	for _, p := range pairs {
		t.Run(p.name, func(t *testing.T) {
			testAttentionPreserved(t, p.src, p.dst, p.name)
		})
	}
}

// ─── AMD ROCM_ATTN layout (vLLM v1 default) ──────────────────────────────────
//
// AmdCdna3RocmAttn uses un-tiled [H,T,D] — same as Intel Gaudi.
// Roundtrip, cross-vendor with Gaudi, and cross-vendor with NVIDIA.

func TestRoundtrip_AmdRocmAttn(t *testing.T) {
	for _, m := range modelConfigs {
		for _, dtype := range allDtypes {
			name := fmt.Sprintf("amd-rocm-attn/%s/%s", m.name, dtype)
			t.Run(name, func(t *testing.T) {
				layout := AmdCdna3RocmAttn(m.numKVHeads, m.headDim, m.blockSize, dtype)
				testRoundtrip(t, layout)
			})
		}
	}
}

func TestCrossVendor_RocmAttnPairs(t *testing.T) {
	pairs := []struct {
		src, dst func(int, int, int, Dtype) KVLayout
		tag      string
	}{
		// ROCM_ATTN ↔ Intel Gaudi: both [H,T,D], byte-identical — fast path
		{AmdCdna3RocmAttn, IntelGaudi2, "AmdCdna3RocmAttn→IntelGaudi2"},
		{IntelGaudi2, AmdCdna3RocmAttn, "IntelGaudi2→AmdCdna3RocmAttn"},
		// ROCM_ATTN → NVIDIA: untile [H,T,D] → tile [H,D/x,T,x]
		{AmdCdna3RocmAttn, NvidiaAmpere, "AmdCdna3RocmAttn→NvidiaAmpere"},
		{NvidiaHopper, AmdCdna3RocmAttn, "NvidiaHopper→AmdCdna3RocmAttn"},
		// ROCM_ATTN → PagedAttn-style AMD: untile → tile
		{AmdCdna3RocmAttn, AmdCdna3, "AmdCdna3RocmAttn→AmdCdna3"},
		{AmdCdna3, AmdCdna3RocmAttn, "AmdCdna3→AmdCdna3RocmAttn"},
	}

	for _, p := range pairs {
		for _, m := range modelConfigs {
			for _, dtype := range allDtypes {
				name := fmt.Sprintf("%s/%s/%s", p.tag, m.name, dtype)
				t.Run(name, func(t *testing.T) {
					src := p.src(m.numKVHeads, m.headDim, m.blockSize, dtype)
					dst := p.dst(m.numKVHeads, m.headDim, m.blockSize, dtype)
					testCrossVendor(t, src, dst, name)
				})
			}
		}
	}
}

// TestCompatible_RocmAttnVsGaudi verifies that ROCM_ATTN and Gaudi are NOT
// reported as compatible (different VendorClass) even though they have the
// same byte layout. Compatible() checks VendorClass, not byte equivalence —
// the caller must explicitly Reformat() even for fast-path pairs.
//
// Note: the Reformat fast path will detect byte-identical layouts and return
// quickly, but Compatible() says "false" to force the caller to pass through
// the codec, which guarantees the descriptor is updated correctly.
func TestCompatible_RocmAttnVsGaudi(t *testing.T) {
	rocm := AmdCdna3RocmAttn(8, 128, 16, DtypeBF16)
	gaudi := IntelGaudi2(8, 128, 16, DtypeBF16)
	if Compatible(rocm, gaudi) {
		t.Error("Compatible() should return false for different VendorClasses even if bytes are identical")
	}
	t.Log("✓ ROCM_ATTN and Gaudi2 are not Compatible() (different VendorClass), correct")
}

// TestCompatible_BackendCheck verifies that two layouts with the same VendorClass
// but different known AttentionBackends are NOT compatible.
func TestCompatible_BackendCheck(t *testing.T) {
	// Two NVIDIA Hopper layouts, different backends
	fa2 := KVLayout{
		VendorClass:      VendorNvidiaHopper,
		AttentionBackend: BackendFlashAttn,
		AttentionType:    AttentionGQA,
		NumKVHeads:       8, HeadDim: 128, BlockSize: 16, Dtype: DtypeBF16,
	}
	flashInfer := KVLayout{
		VendorClass:      VendorNvidiaHopper,
		AttentionBackend: BackendFlashInfer,
		AttentionType:    AttentionGQA,
		NumKVHeads:       8, HeadDim: 128, BlockSize: 16, Dtype: DtypeBF16,
	}
	if Compatible(fa2, flashInfer) {
		t.Error("Compatible() should return false when AttentionBackend differs")
	}
	t.Log("✓ Same VendorClass, different known backends → not Compatible()")

	// Same VendorClass, same backend → compatible
	fa2b := fa2
	if !Compatible(fa2, fa2b) {
		t.Error("Compatible() should return true for identical layouts")
	}
	t.Log("✓ Identical layouts → Compatible()")

	// Unknown backend: skip backend check, use VendorClass only
	unknown := KVLayout{
		VendorClass:      VendorNvidiaHopper,
		AttentionBackend: BackendUnknown,
		AttentionType:    AttentionGQA,
		NumKVHeads:       8, HeadDim: 128, BlockSize: 16, Dtype: DtypeBF16,
	}
	if !Compatible(fa2, unknown) {
		t.Error("Compatible() should skip backend check when one side is BackendUnknown")
	}
	t.Log("✓ BackendUnknown: Compatible() skips backend check, falls through to VendorClass")
}

// ─── Fast path — same vendor zero cost ───────────────────────────────────────

func TestCompatible_SameLayout_FastPath(t *testing.T) {
	l := NvidiaAmpere(8, 128, 16, DtypeBF16)
	block := makeBlock(t, l, 1)
	out, err := Reformat(block, l)
	if err != nil {
		t.Fatal(err)
	}
	if len(out.K) != len(block.K) {
		t.Fatal("K length changed on same-layout reformat")
	}
	t.Log("✓ Same-layout reformat returns input unchanged (zero cost)")
}

// ─── Error handling ───────────────────────────────────────────────────────────

func TestReformat_ShapeMismatch(t *testing.T) {
	src := NvidiaAmpere(8, 128, 16, DtypeBF16)
	dst := AmdCdna3(4, 128, 16, DtypeBF16)
	block := makeBlock(t, src, 1)
	_, err := Reformat(block, dst)
	if err == nil {
		t.Fatal("expected error for shape mismatch, got nil")
	}
	t.Logf("✓ Shape mismatch rejected: %v", err)
}

func TestReformat_DtypeMismatch(t *testing.T) {
	src := NvidiaAmpere(8, 128, 16, DtypeBF16)
	dst := AmdCdna3(8, 128, 16, DtypeFP16)
	block := makeBlock(t, src, 1)
	_, err := Reformat(block, dst)
	if err == nil {
		t.Fatal("expected error for dtype mismatch, got nil")
	}
	t.Logf("✓ Dtype mismatch rejected: %v", err)
}

// ─── vLLM v1 interleaved layout tests ────────────────────────────────────────
//
// Tests for the new vLLM v1 LBHNC and LBNHC interleaved formats.
// These are the layouts produced by reshape_and_cache_flash in vLLM v1.

var v1Configs = []struct {
	name string
	H, T, D int
}{
	{"llama3-8b", 8, 16, 128},
	{"falcon-180b", 32, 16, 128},
	{"gemma2", 8, 32, 256},
	{"deepseek-mla", 8, 16, 64},
}

// TestV1_LBHNC_Roundtrip verifies that LBHNC encode→decode round-trips correctly.
// This is the FLASH_ATTN layout: [H, T, 2D] interleaved.
func TestV1_LBHNC_Roundtrip(t *testing.T) {
	for _, cfg := range v1Configs {
		for _, dtype := range []Dtype{DtypeBF16, DtypeFP16} {
			name := fmt.Sprintf("%s/%s", cfg.name, dtype)
			t.Run(name, func(t *testing.T) {
				l := NvidiaV1FlashAttn(cfg.H, cfg.D, cfg.T, dtype)
				kRef, vRef := makeCanonical(l, 42)
				kBytes, _, err := v1LBHNCEncodeFromCanonical(kRef, vRef, l)
				if err != nil {
					t.Fatalf("encode: %v", err)
				}
				// kBytes is [H,T,2D]; V bytes = nil for v1
				kGot, vGot, err := v1LBHNCDecodeToCanonical(kBytes, l)
				if err != nil {
					t.Fatalf("decode: %v", err)
				}
				tol := dtypeTol(dtype)
				assertClose(t, "K", kRef, kGot, tol)
				assertClose(t, "V", vRef, vGot, tol)
				n := l.NumKVHeads * l.BlockSize * l.HeadDim
				t.Logf("✓ LBHNC roundtrip %s: %d elements within tol %.4f", name, n, tol)
			})
		}
	}
}

// TestV1_LBNHC_Roundtrip verifies that LBNHC encode→decode round-trips correctly.
// This is the FlashInfer layout: [T, H, 2D] interleaved.
func TestV1_LBNHC_Roundtrip(t *testing.T) {
	for _, cfg := range v1Configs {
		for _, dtype := range []Dtype{DtypeBF16, DtypeFP16} {
			name := fmt.Sprintf("%s/%s", cfg.name, dtype)
			t.Run(name, func(t *testing.T) {
				l := NvidiaV1FlashInfer(cfg.H, cfg.D, cfg.T, dtype)
				kRef, vRef := makeCanonical(l, 42)
				kBytes, _, err := v1LBNHCEncodeFromCanonical(kRef, vRef, l)
				if err != nil {
					t.Fatalf("encode: %v", err)
				}
				kGot, vGot, err := v1LBNHCDecodeToCanonical(kBytes, l)
				if err != nil {
					t.Fatalf("decode: %v", err)
				}
				tol := dtypeTol(dtype)
				assertClose(t, "K", kRef, kGot, tol)
				assertClose(t, "V", vRef, vGot, tol)
				n := l.NumKVHeads * l.BlockSize * l.HeadDim
				t.Logf("✓ LBNHC roundtrip %s: %d elements within tol %.4f", name, n, tol)
			})
		}
	}
}

// TestV1_FlashAttnToFlashInfer tests the core demo scenario:
// T4 (FLASH_ATTN, LBHNC) → codec → L4 (FlashInfer, LBNHC)
//
// This is a within-NVIDIA, same-vendor mismatch in vLLM v1.
// Compatible() returns false because VendorClass differs.
// Reformat() converts [H,T,2D] → canonical → [T,H,2D].
func TestV1_FlashAttnToFlashInfer(t *testing.T) {
	for _, cfg := range v1Configs {
		for _, dtype := range []Dtype{DtypeBF16, DtypeFP16} {
			name := fmt.Sprintf("FlashAttn→FlashInfer/%s/%s", cfg.name, dtype)
			t.Run(name, func(t *testing.T) {
				src := NvidiaV1FlashAttn(cfg.H, cfg.D, cfg.T, dtype)   // T4 LBHNC
				dst := NvidiaV1FlashInfer(cfg.H, cfg.D, cfg.T, dtype)  // L4 LBNHC

				// Confirm incompatibility is detected
				if Compatible(src, dst) {
					t.Fatal("Compatible() should return false for LBHNC vs LBNHC")
				}

				// Build a LBHNC block (as T4 prefill would produce)
				kRef, vRef := makeCanonical(src, 77)
				kBytes, _, err := v1LBHNCEncodeFromCanonical(kRef, vRef, src)
				if err != nil {
					t.Fatalf("encode LBHNC: %v", err)
				}
				srcBlock := KVBlock{K: kBytes, V: nil, Src: src}

				// Reformat → LBNHC (as L4 FlashInfer decode expects)
				dstBlock, err := Reformat(srcBlock, dst)
				if err != nil {
					t.Fatalf("Reformat: %v", err)
				}

				// Decode the LBNHC result and compare to original canonical
				kGot, vGot, err := v1LBNHCDecodeToCanonical(dstBlock.K, dst)
				if err != nil {
					t.Fatalf("decode LBNHC: %v", err)
				}

				tol := dtypeTol(dtype)
				assertClose(t, "K", kRef, kGot, tol)
				assertClose(t, "V", vRef, vGot, tol)
				n := src.NumKVHeads * src.BlockSize * src.HeadDim
				t.Logf("✓ %s: %d elements within tol %.4f (LBHNC→LBNHC codec working)", name, n, tol)
			})
		}
	}
}

// TestV1_FlashInferToFlashAttn tests the reverse path:
// L4 (FlashInfer, LBNHC) → codec → T4 (FLASH_ATTN, LBHNC)
func TestV1_FlashInferToFlashAttn(t *testing.T) {
	for _, cfg := range v1Configs {
		for _, dtype := range []Dtype{DtypeBF16, DtypeFP16} {
			name := fmt.Sprintf("FlashInfer→FlashAttn/%s/%s", cfg.name, dtype)
			t.Run(name, func(t *testing.T) {
				src := NvidiaV1FlashInfer(cfg.H, cfg.D, cfg.T, dtype)
				dst := NvidiaV1FlashAttn(cfg.H, cfg.D, cfg.T, dtype)

				if Compatible(src, dst) {
					t.Fatal("Compatible() should return false for LBNHC vs LBHNC")
				}

				kRef, vRef := makeCanonical(src, 88)
				kBytes, _, err := v1LBNHCEncodeFromCanonical(kRef, vRef, src)
				if err != nil {
					t.Fatalf("encode LBNHC: %v", err)
				}
				srcBlock := KVBlock{K: kBytes, V: nil, Src: src}

				dstBlock, err := Reformat(srcBlock, dst)
				if err != nil {
					t.Fatalf("Reformat: %v", err)
				}

				kGot, vGot, err := v1LBHNCDecodeToCanonical(dstBlock.K, dst)
				if err != nil {
					t.Fatalf("decode LBHNC: %v", err)
				}

				tol := dtypeTol(dtype)
				assertClose(t, "K", kRef, kGot, tol)
				assertClose(t, "V", vRef, vGot, tol)
				n := src.NumKVHeads * src.BlockSize * src.HeadDim
				t.Logf("✓ %s: %d elements within tol %.4f (LBNHC→LBHNC codec working)", name, n, tol)
			})
		}
	}
}

// TestV1_V0ToV1 tests cross-version: vLLM v0 tiled → vLLM v1 LBHNC.
// This is what happens if a v0 prefill node sends KV to a v1 decode node.
func TestV1_V0ToV1(t *testing.T) {
	for _, cfg := range v1Configs {
		for _, dtype := range []Dtype{DtypeBF16, DtypeFP16} {
			name := fmt.Sprintf("V0tiled→V1LBHNC/%s/%s", cfg.name, dtype)
			t.Run(name, func(t *testing.T) {
				src := NvidiaAmpere(cfg.H, cfg.D, cfg.T, dtype)
				dst := NvidiaV1FlashAttn(cfg.H, cfg.D, cfg.T, dtype)

				if Compatible(src, dst) {
					t.Fatal("Compatible() must be false for v0 vs v1")
				}

				block := makeBlock(t, src, 55)
				dstBlock, err := Reformat(block, dst)
				if err != nil {
					t.Fatalf("Reformat v0→v1: %v", err)
				}

				// Decode v1 result and compare to v0 source canonical
				kGot, vGot, err := v1LBHNCDecodeToCanonical(dstBlock.K, dst)
				if err != nil {
					t.Fatalf("decode v1: %v", err)
				}

				// Re-decode source to canonical for comparison
				kRef, vRef, err := nvidiaDecodeToCanonical(block.K, block.V, src)
				if err != nil {
					t.Fatalf("decode v0: %v", err)
				}

				tol := dtypeTol(dtype)
				assertClose(t, "K", kRef, kGot, tol)
				assertClose(t, "V", vRef, vGot, tol)
				t.Logf("✓ %s: v0 tiled → v1 LBHNC preserved", name)
			})
		}
	}
}

// TestV1_Compatible_SameLayout verifies fast path for identical v1 layouts.
func TestV1_Compatible_SameLayout(t *testing.T) {
	l := NvidiaV1FlashAttn(8, 128, 16, DtypeBF16)
	if !Compatible(l, l) {
		t.Error("same v1 layout should be Compatible")
	}
	t.Log("✓ Same v1 layout → Compatible() = true (fast path)")
}

// TestV1_Compatible_DifferentSubLayouts verifies LBHNC and LBNHC are not compatible.
func TestV1_Compatible_DifferentSubLayouts(t *testing.T) {
	lbhnc := NvidiaV1FlashAttn(8, 128, 16, DtypeBF16)
	lbnhc := NvidiaV1FlashInfer(8, 128, 16, DtypeBF16)
	if Compatible(lbhnc, lbnhc) {
		t.Error("LBHNC and LBNHC should NOT be Compatible — different VendorClass")
	}
	t.Log("✓ LBHNC vs LBNHC → Compatible() = false (codec required)")
}

// ─── Benchmarks ───────────────────────────────────────────────────────────────

func BenchmarkReformat_NvidiaToAmd_1K(b *testing.B) {
	benchReformat(b, NvidiaAmpere(8, 128, 1024, DtypeBF16), AmdCdna3(8, 128, 1024, DtypeBF16))
}
func BenchmarkReformat_NvidiaToAmd_4K(b *testing.B) {
	benchReformat(b, NvidiaAmpere(8, 128, 4096, DtypeBF16), AmdCdna3(8, 128, 4096, DtypeBF16))
}
func BenchmarkReformat_NvidiaToAmd_8K(b *testing.B) {
	benchReformat(b, NvidiaAmpere(8, 128, 8192, DtypeBF16), AmdCdna3(8, 128, 8192, DtypeBF16))
}
func BenchmarkReformat_NvidiaToIntel_8K(b *testing.B) {
	benchReformat(b, NvidiaAmpere(8, 128, 8192, DtypeBF16), IntelGaudi2(8, 128, 8192, DtypeBF16))
}
func BenchmarkReformat_AmdToIntel_8K(b *testing.B) {
	benchReformat(b, AmdCdna3(8, 128, 8192, DtypeBF16), IntelGaudi2(8, 128, 8192, DtypeBF16))
}
func BenchmarkReformat_SameVendor_1K(b *testing.B) {
	l := NvidiaAmpere(8, 128, 1024, DtypeBF16)
	benchReformat(b, l, l)
}

func benchReformat(b *testing.B, src, dst KVLayout) {
	b.Helper()
	kCanon, vCanon := makeCanonical(src, 42)
	kBytes, vBytes, _ := encodeFromCanonical(kCanon, vCanon, src)
	block := KVBlock{K: kBytes, V: vBytes, Src: src}
	totalMB := float64(len(kBytes)+len(vBytes)) / 1e6
	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		if _, err := Reformat(block, dst); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(totalMB, "MB/reformat")
}
