// benchmark measures KV codec reformat latency across all vendor pairs
// and context lengths. Run with:
//
//	go run ./cmd/benchmark/
package main

import (
	"fmt"
	"math"
	"math/rand"
	"time"

	"github.com/llm-d/kv-codec/pkg/kvcodec"
)

func main() {
	// Model config: Llama-3-70B style (GQA, 8 KV heads, 128 head dim, 16-token pages)
	H, D, BS := 8, 128, 16
	dtype := kvcodec.DtypeBF16

	nvidia := kvcodec.NvidiaAmpere(H, D, BS, dtype)
	amdCdna3 := kvcodec.AmdCdna3(H, D, BS, dtype)
	gaudi2 := kvcodec.IntelGaudi2(H, D, BS, dtype)

	contextLengths := []struct {
		label     string
		numBlocks int
	}{
		{"1K tokens", 64},
		{"4K tokens", 256},
		{"8K tokens", 512},
		{"32K tokens", 2048},
	}

	pairs := []struct {
		name     string
		src, dst kvcodec.KVLayout
	}{
		{"NVIDIA → AMD   ", nvidia, amdCdna3},
		{"AMD    → NVIDIA", amdCdna3, nvidia},
		{"NVIDIA → Intel ", nvidia, gaudi2},
		{"Intel  → NVIDIA", gaudi2, nvidia},
		{"AMD    → Intel ", amdCdna3, gaudi2},
		{"Intel  → AMD   ", gaudi2, amdCdna3},
	}

	const runs = 5

	fmt.Println("╔════════════════════════════════════════════════════════════════╗")
	fmt.Println("║   KV Codec — Cross-Vendor Reformat Latency (CPU)              ║")
	fmt.Println("║   Llama-3-70B style · GQA · 8 KV heads · 128 dim · BF16      ║")
	fmt.Println("╠════════════════════════════════════════════════════════════════╣")
	fmt.Printf("║  %-20s", "Conversion")
	for _, cl := range contextLengths {
		fmt.Printf("  %-12s", cl.label)
	}
	fmt.Println("║")
	fmt.Println("╠════════════════════════════════════════════════════════════════╣")

	for _, pair := range pairs {
		fmt.Printf("║  %-20s", pair.name)
		for _, cl := range contextLengths {
			nb := cl.numBlocks
			bigSrc := pair.src
			bigSrc.BlockSize = pair.src.BlockSize * nb
			bigDst := pair.dst
			bigDst.BlockSize = pair.dst.BlockSize * nb

			block := makeRandomBlock(bigSrc)

			// Warmup
			kvcodec.Reformat(block, bigDst) //nolint

			start := time.Now()
			for r := 0; r < runs; r++ {
				kvcodec.Reformat(block, bigDst) //nolint
			}
			elapsed := time.Since(start) / time.Duration(runs)
			fmt.Printf("  %-12s", elapsed.Round(time.Microsecond))
		}
		fmt.Println("║")
	}

	fmt.Println("╠════════════════════════════════════════════════════════════════╣")
	fmt.Printf("║  %-20s", "NVIDIA → NVIDIA")
	for _, cl := range contextLengths {
		nb := cl.numBlocks
		bigSrc := nvidia
		bigSrc.BlockSize = nvidia.BlockSize * nb
		block := makeRandomBlock(bigSrc)
		start := time.Now()
		for r := 0; r < runs; r++ {
			kvcodec.Reformat(block, bigSrc) //nolint
		}
		elapsed := time.Since(start) / time.Duration(runs)
		fmt.Printf("  %-12s", elapsed.Round(time.Microsecond))
	}
	fmt.Println("║  (zero-copy fast path)")

	fmt.Println("╚════════════════════════════════════════════════════════════════╝")
	fmt.Println()
	fmt.Println("Note: CPU-only. GPU kernel would be ~100-200x faster.")
	fmt.Println("Compare: prefill takes ~30ms (1K), ~120ms (4K), ~400ms (8K), ~5000ms (32K)")
}

// makeRandomBlock creates a KVBlock filled with random BF16 values in the given layout.
func makeRandomBlock(l kvcodec.KVLayout) kvcodec.KVBlock {
	rng := rand.New(rand.NewSource(42))
	n := l.NumKVHeads * l.BlockSize * l.HeadDim
	bpe := l.Dtype.BytesPerElement()
	kBytes := make([]byte, n*bpe)
	vBytes := make([]byte, n*bpe)

	for i := 0; i < n; i++ {
		kv := float32(rng.Float64()*2 - 1)
		vv := float32(rng.Float64()*2 - 1)
		putBF16(kBytes[i*2:], kv)
		putBF16(vBytes[i*2:], vv)
	}
	return kvcodec.KVBlock{K: kBytes, V: vBytes, Src: l}
}

func putBF16(b []byte, f float32) {
	bits := math.Float32bits(f) >> 16
	b[0] = byte(bits)
	b[1] = byte(bits >> 8)
}
