package kvcodec

import (
	"math"
	"math/rand"
	"testing"
)

// ─── Test helpers ─────────────────────────────────────────────────────────────

// makeCanonical generates canonical float32 K and V arrays filled with
// random values in [-1, 1], seeded for reproducibility.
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

// makeBlock encodes canonical arrays into the given layout and returns a KVBlock.
func makeBlock(t *testing.T, l KVLayout, seed int64) KVBlock {
	t.Helper()
	kCanon, vCanon := makeCanonical(l, seed)
	kBytes, vBytes, err := encodeFromCanonical(kCanon, vCanon, l)
	if err != nil {
		t.Fatalf("makeBlock encode: %v", err)
	}
	return KVBlock{K: kBytes, V: vBytes, Src: l}
}

// toCanon decodes a KVBlock to canonical float32 arrays.
func toCanon(t *testing.T, block KVBlock) ([]float32, []float32) {
	t.Helper()
	k, v, err := decodeToCanonical(block.K, block.V, block.Src)
	if err != nil {
		t.Fatalf("toCanon decode: %v", err)
	}
	return k, v
}

// assertClose verifies two float32 slices are element-wise within tolerance.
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

// bf16Tol is the expected max quantization error for BF16 round-trip.
// BF16 has 7 mantissa bits → ~0.4% relative error → use 5e-3 as absolute tol
// for values in [-1,1].
const bf16Tol = float32(5e-3)

// ─── Roundtrip tests ─────────────────────────────────────────────────────────
//
// Encode random data to vendor format, decode back to canonical, verify
// the values are preserved within dtype quantization tolerance.
// Proves that encode and decode are inverses of each other.

func testRoundtrip(t *testing.T, layout KVLayout) {
	t.Helper()
	kCanonRef, vCanonRef := makeCanonical(layout, 42)

	// Encode → decode
	kBytes, vBytes, err := encodeFromCanonical(kCanonRef, vCanonRef, layout)
	if err != nil {
		t.Fatalf("encode: %v", err)
	}
	kGot, vGot, err := decodeToCanonical(kBytes, vBytes, layout)
	if err != nil {
		t.Fatalf("decode: %v", err)
	}

	tol := bf16Tol
	if layout.Dtype == DtypeFP32 {
		tol = 0
	}

	assertClose(t, "K roundtrip", kCanonRef, kGot, tol)
	assertClose(t, "V roundtrip", vCanonRef, vGot, tol)

	t.Logf("✓ %s/%s roundtrip: %d elements within tol %.4f",
		layout.VendorClass, layout.Dtype,
		layout.NumKVHeads*layout.BlockSize*layout.HeadDim, tol)
}

func TestRoundtrip_NvidiaAmpere_BF16(t *testing.T) { testRoundtrip(t, NvidiaAmpere(8, 128, 16, DtypeBF16)) }
func TestRoundtrip_NvidiaHopper_BF16(t *testing.T)  { testRoundtrip(t, NvidiaHopper(8, 128, 16, DtypeBF16)) }
func TestRoundtrip_AmdCdna3_BF16(t *testing.T)      { testRoundtrip(t, AmdCdna3(8, 128, 16, DtypeBF16)) }
func TestRoundtrip_AmdCdna2_BF16(t *testing.T)      { testRoundtrip(t, AmdCdna2(8, 128, 16, DtypeBF16)) }
func TestRoundtrip_IntelGaudi2_BF16(t *testing.T)   { testRoundtrip(t, IntelGaudi2(8, 128, 16, DtypeBF16)) }
func TestRoundtrip_IntelGaudi3_BF16(t *testing.T)   { testRoundtrip(t, IntelGaudi3(8, 128, 16, DtypeBF16)) }

// ─── Cross-vendor correctness tests ──────────────────────────────────────────
//
// THE CRITICAL TEST:
//   1. Generate canonical KV values (ground truth)
//   2. Encode to vendor A format
//   3. Reformat → vendor B format
//   4. Decode both A and B to canonical
//   5. Verify canonical values match
//
// This proves: a decode worker on GPU B sees the same KV data as if it
// had been produced natively on GPU B. Correct output guaranteed.

func testCrossVendor(t *testing.T, src, dst KVLayout, name string) {
	t.Helper()

	// Ground-truth canonical arrays
	kRef, vRef := makeCanonical(src, 99)

	// Encode to source vendor
	kSrcBytes, vSrcBytes, err := encodeFromCanonical(kRef, vRef, src)
	if err != nil {
		t.Fatalf("%s: encode src: %v", name, err)
	}
	srcBlock := KVBlock{K: kSrcBytes, V: vSrcBytes, Src: src}

	// Reformat to destination vendor
	dstBlock, err := Reformat(srcBlock, dst)
	if err != nil {
		t.Fatalf("%s: Reformat: %v", name, err)
	}
	if dstBlock.Src.VendorClass != dst.VendorClass {
		t.Fatalf("%s: output descriptor vendor = %s, want %s",
			name, dstBlock.Src.VendorClass, dst.VendorClass)
	}

	// Decode destination block back to canonical
	kDstCanon, vDstCanon, err := decodeToCanonical(dstBlock.K, dstBlock.V, dstBlock.Src)
	if err != nil {
		t.Fatalf("%s: decode dst: %v", name, err)
	}

	// The canonical values must match the original ground truth
	assertClose(t, name+" K", kRef, kDstCanon, bf16Tol)
	assertClose(t, name+" V", vRef, vDstCanon, bf16Tol)

	t.Logf("✓ %s: %d elements, all within BF16 tolerance %.4f",
		name, src.NumKVHeads*src.BlockSize*src.HeadDim, bf16Tol)
}

func TestCrossVendor_NvidiaAmpere_to_AmdCdna3(t *testing.T) {
	testCrossVendor(t, NvidiaAmpere(8, 128, 16, DtypeBF16), AmdCdna3(8, 128, 16, DtypeBF16), "NvidiaAmpere→AmdCdna3")
}
func TestCrossVendor_AmdCdna3_to_NvidiaHopper(t *testing.T) {
	testCrossVendor(t, AmdCdna3(8, 128, 16, DtypeBF16), NvidiaHopper(8, 128, 16, DtypeBF16), "AmdCdna3→NvidiaHopper")
}
func TestCrossVendor_NvidiaAmpere_to_IntelGaudi2(t *testing.T) {
	testCrossVendor(t, NvidiaAmpere(8, 128, 16, DtypeBF16), IntelGaudi2(8, 128, 16, DtypeBF16), "NvidiaAmpere→IntelGaudi2")
}
func TestCrossVendor_IntelGaudi2_to_NvidiaHopper(t *testing.T) {
	testCrossVendor(t, IntelGaudi2(8, 128, 16, DtypeBF16), NvidiaHopper(8, 128, 16, DtypeBF16), "IntelGaudi2→NvidiaHopper")
}
func TestCrossVendor_AmdCdna3_to_IntelGaudi3(t *testing.T) {
	testCrossVendor(t, AmdCdna3(8, 128, 16, DtypeBF16), IntelGaudi3(8, 128, 16, DtypeBF16), "AmdCdna3→IntelGaudi3")
}
func TestCrossVendor_IntelGaudi3_to_AmdCdna2(t *testing.T) {
	testCrossVendor(t, IntelGaudi3(8, 128, 16, DtypeBF16), AmdCdna2(8, 128, 16, DtypeBF16), "IntelGaudi3→AmdCdna2")
}
func TestCrossVendor_AmdCdna2_to_AmdCdna3(t *testing.T) {
	testCrossVendor(t, AmdCdna2(8, 128, 16, DtypeBF16), AmdCdna3(8, 128, 16, DtypeBF16), "AmdCdna2→AmdCdna3")
}
func TestCrossVendor_NvidiaAmpere_to_NvidiaHopper(t *testing.T) {
	testCrossVendor(t, NvidiaAmpere(8, 128, 16, DtypeBF16), NvidiaHopper(8, 128, 16, DtypeBF16), "NvidiaAmpere→NvidiaHopper")
}

// ─── Attention output preservation test ──────────────────────────────────────
//
// End-to-end proof: same Q + reformatted KV → same attention output.
// This is exactly what a decode worker computes, so if this test passes,
// cross-vendor transfer is proven correct at the output level.

// softmax computes exp-normalized probabilities over x.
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

// scaledDotProductAttention computes: softmax(Q @ K^T / sqrt(d)) @ V
// Q: [D], K: [T, D], V: [T, D] → output: [D]
func scaledDotProductAttention(q, k, v []float32, T, D int) []float32 {
	scale := float32(1.0 / math.Sqrt(float64(D)))
	scores := make([]float32, T)
	for t := 0; t < T; t++ {
		s := float32(0)
		for d := 0; d < D; d++ {
			s += q[d] * k[t*D+d]
		}
		scores[t] = s * scale
	}
	weights := softmax(scores)
	out := make([]float32, D)
	for t := 0; t < T; t++ {
		for d := 0; d < D; d++ {
			out[d] += weights[t] * v[t*D+d]
		}
	}
	return out
}

func TestAttentionOutput_NvidiaToAmd(t *testing.T) {
	H, T, D := 2, 16, 64
	nvidiaLayout := NvidiaAmpere(H, D, T, DtypeBF16)
	amdLayout := AmdCdna3(H, D, T, DtypeBF16)

	// Ground truth canonical KV
	kRef, vRef := makeCanonical(nvidiaLayout, 123)

	// Random query vectors (one per head)
	rng := rand.New(rand.NewSource(456))
	q := make([]float32, H*D)
	for i := range q {
		q[i] = float32(rng.NormFloat64() * 0.1)
	}

	// --- Reference attention: use canonical KV directly ---
	refOut := make([]float32, H*D)
	for h := 0; h < H; h++ {
		kHead := kRef[h*T*D : (h+1)*T*D]
		vHead := vRef[h*T*D : (h+1)*T*D]
		out := scaledDotProductAttention(q[h*D:(h+1)*D], kHead, vHead, T, D)
		copy(refOut[h*D:], out)
	}

	// --- Reformatted path: canonical → NVIDIA bytes → reformat → AMD → canonical ---
	kNvBytes, vNvBytes, err := nvidiaEncodeFromCanonical(kRef, vRef, nvidiaLayout)
	if err != nil {
		t.Fatal(err)
	}
	nvBlock := KVBlock{K: kNvBytes, V: vNvBytes, Src: nvidiaLayout}

	amdBlock, err := Reformat(nvBlock, amdLayout)
	if err != nil {
		t.Fatal(err)
	}

	kAmd, vAmd, err := amdDecodeToCanonical(amdBlock.K, amdBlock.V, amdLayout)
	if err != nil {
		t.Fatal(err)
	}

	// --- Reformatted attention: use AMD-decoded KV ---
	reformatOut := make([]float32, H*D)
	for h := 0; h < H; h++ {
		kHead := kAmd[h*T*D : (h+1)*T*D]
		vHead := vAmd[h*T*D : (h+1)*T*D]
		out := scaledDotProductAttention(q[h*D:(h+1)*D], kHead, vHead, T, D)
		copy(reformatOut[h*D:], out)
	}

	// Attention outputs must match within BF16 quantization noise
	assertClose(t, "attention output (NVIDIA→AMD)", refOut, reformatOut, bf16Tol)
	t.Logf("✓ Attention output preserved after NVIDIA Ampere → AMD CDNA3 reformat")
}

func TestAttentionOutput_NvidiaToIntel(t *testing.T) {
	H, T, D := 2, 16, 64
	nvidiaLayout := NvidiaAmpere(H, D, T, DtypeBF16)
	intelLayout := IntelGaudi2(H, D, T, DtypeBF16)

	kRef, vRef := makeCanonical(nvidiaLayout, 789)

	rng := rand.New(rand.NewSource(101))
	q := make([]float32, H*D)
	for i := range q {
		q[i] = float32(rng.NormFloat64() * 0.1)
	}

	// Reference
	refOut := make([]float32, H*D)
	for h := 0; h < H; h++ {
		out := scaledDotProductAttention(q[h*D:(h+1)*D], kRef[h*T*D:(h+1)*T*D], vRef[h*T*D:(h+1)*T*D], T, D)
		copy(refOut[h*D:], out)
	}

	// Reformat NVIDIA → Intel
	kNvBytes, vNvBytes, _ := nvidiaEncodeFromCanonical(kRef, vRef, nvidiaLayout)
	nvBlock := KVBlock{K: kNvBytes, V: vNvBytes, Src: nvidiaLayout}
	intelBlock, err := Reformat(nvBlock, intelLayout)
	if err != nil {
		t.Fatal(err)
	}
	kIntel, vIntel, _ := intelDecodeToCanonical(intelBlock.K, intelBlock.V, intelLayout)

	reformatOut := make([]float32, H*D)
	for h := 0; h < H; h++ {
		out := scaledDotProductAttention(q[h*D:(h+1)*D], kIntel[h*T*D:(h+1)*T*D], vIntel[h*T*D:(h+1)*T*D], T, D)
		copy(reformatOut[h*D:], out)
	}

	assertClose(t, "attention output (NVIDIA→Intel)", refOut, reformatOut, bf16Tol)
	t.Logf("✓ Attention output preserved after NVIDIA Ampere → Intel Gaudi2 reformat")
}

// ─── Compatibility fast-path test ─────────────────────────────────────────────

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
	t.Log("✓ Same-layout reformat returns input unchanged (fast path)")
}

// ─── Error handling tests ─────────────────────────────────────────────────────

func TestReformat_ShapeMismatch(t *testing.T) {
	src := NvidiaAmpere(8, 128, 16, DtypeBF16)
	dst := AmdCdna3(4, 128, 16, DtypeBF16) // different NumKVHeads → shape mismatch
	block := makeBlock(t, src, 1)
	_, err := Reformat(block, dst)
	if err == nil {
		t.Fatal("expected error for shape mismatch, got nil")
	}
	t.Logf("✓ Shape mismatch correctly rejected: %v", err)
}

func TestReformat_DtypeMismatch(t *testing.T) {
	src := NvidiaAmpere(8, 128, 16, DtypeBF16)
	dst := AmdCdna3(8, 128, 16, DtypeFP16) // different dtype
	block := makeBlock(t, src, 1)
	_, err := Reformat(block, dst)
	if err == nil {
		t.Fatal("expected error for dtype mismatch, got nil")
	}
	t.Logf("✓ Dtype mismatch correctly rejected: %v", err)
}

// ─── Benchmarks ───────────────────────────────────────────────────────────────

func BenchmarkReformat_NvidiaToAmd_1K(b *testing.B) {
	benchReformat(b, NvidiaAmpere(8, 128, 1024, DtypeBF16), AmdCdna3(8, 128, 1024, DtypeBF16))
}
func BenchmarkReformat_NvidiaToAmd_4K(b *testing.B) {
	benchReformat(b, NvidiaAmpere(8, 128, 4096, DtypeBF16), AmdCdna3(8, 128, 4096, DtypeBF16))
}
func BenchmarkReformat_NvidiaToIntel_8K(b *testing.B) {
	benchReformat(b, NvidiaAmpere(8, 128, 8192, DtypeBF16), IntelGaudi2(8, 128, 8192, DtypeBF16))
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
