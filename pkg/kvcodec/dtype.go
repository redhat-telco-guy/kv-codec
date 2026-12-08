package kvcodec

import (
	"encoding/binary"
	"math"
)

// ─── Float32 ↔ Bytes conversions ─────────────────────────────────────────────
//
// The codec works in float32 internally for correctness and simplicity.
// These helpers convert between raw bytes (in a given dtype) and float32 slices.

// bytesToFloat32 converts a raw byte slice (in the given dtype) to []float32.
// This lets the codec work in a single numeric type regardless of source dtype.
func bytesToFloat32(raw []byte, dtype Dtype) []float32 {
	bpe := dtype.BytesPerElement()
	n := len(raw) / bpe
	out := make([]float32, n)
	for i := range out {
		chunk := raw[i*bpe : (i+1)*bpe]
		switch dtype {
		case DtypeFP32:
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(chunk))
		case DtypeBF16, DtypeFP16:
			// BF16: upper 16 bits of a float32 (sign + exponent + 7 mantissa bits)
			// FP16: IEEE half precision
			// For codec purposes we store both as the raw uint16, then sign-extend
			// to float32 for arithmetic. BF16 → float32 is a simple shift.
			bits := uint32(binary.LittleEndian.Uint16(chunk))
			if dtype == DtypeBF16 {
				out[i] = math.Float32frombits(bits << 16)
			} else {
				out[i] = fp16ToFloat32(uint16(bits))
			}
		case DtypeFP8:
			// FP8 E4M3 (NV style) — approximate conversion for codec use
			out[i] = fp8ToFloat32(raw[i])
		}
	}
	return out
}

// float32ToBytes converts a []float32 slice to raw bytes in the target dtype.
func float32ToBytes(vals []float32, dtype Dtype) []byte {
	bpe := dtype.BytesPerElement()
	out := make([]byte, len(vals)*bpe)
	for i, v := range vals {
		chunk := out[i*bpe : (i+1)*bpe]
		switch dtype {
		case DtypeFP32:
			binary.LittleEndian.PutUint32(chunk, math.Float32bits(v))
		case DtypeBF16:
			bits := math.Float32bits(v) >> 16
			binary.LittleEndian.PutUint16(chunk, uint16(bits))
		case DtypeFP16:
			binary.LittleEndian.PutUint16(chunk, float32ToFp16(v))
		case DtypeFP8:
			out[i] = float32ToFp8(v)
		}
	}
	return out
}

// ─── FP16 helpers ─────────────────────────────────────────────────────────────

func fp16ToFloat32(h uint16) float32 {
	// IEEE 754 half-precision to single-precision
	sign := uint32(h>>15) << 31
	exp := uint32(h>>10) & 0x1f
	mant := uint32(h & 0x3ff)
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign)
		}
		// Subnormal
		exp = 1
		for mant&0x400 == 0 {
			mant <<= 1
			exp--
		}
		mant &= 0x3ff
		return math.Float32frombits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
	}
	if exp == 31 {
		return math.Float32frombits(sign | 0x7f800000 | (mant << 13))
	}
	return math.Float32frombits(sign | ((exp + 127 - 15) << 23) | (mant << 13))
}

func float32ToFp16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16(bits>>31) << 15
	exp := int32((bits >> 23) & 0xff)
	mant := bits & 0x7fffff
	if exp == 0xff {
		if mant != 0 {
			return sign | 0x7e00 // NaN
		}
		return sign | 0x7c00 // Inf
	}
	exp -= 127 - 15
	if exp <= 0 {
		return sign // underflow → zero
	}
	if exp >= 31 {
		return sign | 0x7c00 // overflow → Inf
	}
	return sign | uint16(exp<<10) | uint16(mant>>13)
}

// ─── FP8 helpers (E4M3 format, NV convention) ─────────────────────────────────

func fp8ToFloat32(b byte) float32 {
	// E4M3: 1 sign, 4 exp, 3 mantissa; bias=7
	sign := float32(1.0)
	if b&0x80 != 0 {
		sign = -1.0
	}
	exp := int32((b >> 3) & 0x0f)
	mant := float32(b & 0x07)
	if exp == 0 {
		return sign * mant / 8.0 / 64.0 // subnormal
	}
	return sign * (1.0 + mant/8.0) * float32(math.Pow(2, float64(exp)-7))
}

func float32ToFp8(f float32) byte {
	if f == 0 {
		return 0
	}
	sign := byte(0)
	if f < 0 {
		sign = 0x80
		f = -f
	}
	exp := int32(math.Log2(float64(f)))
	biased := exp + 7
	if biased <= 0 {
		return sign // underflow
	}
	if biased >= 15 {
		return sign | 0x78 // max finite
	}
	mant := byte(math.Round((float64(f)/math.Pow(2, float64(exp)) - 1) * 8))
	if mant > 7 {
		mant = 7
	}
	return sign | byte(biased<<3) | mant
}
