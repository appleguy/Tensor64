package main

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func fixture() Raster {
	r := Raster{Ascent: 12, Descent: -3, Glyphs: make([]Glyph, 95)}
	for i := range r.Glyphs {
		r.Glyphs[i] = Glyph{CP: i + 32, Present: 1, Advance: 7}
	}
	return r
}

func TestPackingRoundTripAndByteAccounting(t *testing.T) {
	r := fixture()
	r.Glyphs[1] = Glyph{CP: 33, Present: 1, Advance: 11, Left: -1, Top: 2, W: 9, H: 2, Pixels: []byte{0, 16, 31, 64, 127, 128, 200, 240, 255, 255, 240, 200, 128, 127, 64, 31, 16, 0}}
	for _, bpp := range []int{1, 4} {
		data, glyphs := pack(r, 12, bpp)
		pitch := (9*bpp + 7) / 8
		if len(data) != 1536+2*pitch {
			t.Fatalf("bpp=%d: wrong size %d", bpp, len(data))
		}
		if binary.LittleEndian.Uint16(data[6:]) != 95 {
			t.Fatal("wrong glyph count")
		}
		e := data[32:48]
		off := int(binary.LittleEndian.Uint32(e[4:]))
		if e[8] != 9 || e[9] != 2 || int8(e[10]) != -1 || int8(e[11]) != 2 || binary.LittleEndian.Uint16(e[12:]) != 11 {
			t.Fatal("metrics corrupted")
		}
		for y := 0; y < 2; y++ {
			for x := 0; x < 9; x++ {
				bit := x * bpp
				q := (data[off+y*pitch+bit/8] >> uint(8-bpp-bit%8)) & byte((1<<bpp)-1)
				want := quantize(r.Glyphs[1].Pixels[y*9+x], bpp)
				got := byte(int(q) * 255 / ((1 << bpp) - 1))
				if got != want || glyphs[1].Pixels[y*9+x] != want {
					t.Fatalf("bpp=%d pixel (%d,%d): %d != %d", bpp, x, y, got, want)
				}
			}
		}
		if r.Glyphs[1].Pixels[4] != 127 {
			t.Fatal("packing mutated source")
		}
	}
}

func TestDistanceNormalization(t *testing.T) {
	a, b := []float64{0, 1, .5, 0}, []float64{1, 0, .5, 0}
	if distance(a, a) != 0 || distance([]float64{0}, []float64{0}) != 0 {
		t.Fatal("identity/empty")
	}
	if math.Abs(distance(a, b)-distance([]float64{0, 2, 1, 0}, []float64{2, 0, 1, 0})) > 1e-12 {
		t.Fatal("contrast normalization")
	}
	if distance(a, b) <= 0 || distance(a, b) > 1 {
		t.Fatal("normalized range")
	}
}

func TestBlankAndExactCollisionExclusions(t *testing.T) {
	r := fixture()
	for i := 1; i < 95; i++ {
		r.Glyphs[i].W = 1
		r.Glyphs[i].H = 1
		r.Glyphs[i].Top = 1
		r.Glyphs[i].Pixels = []byte{255}
	}
	row := Result{ASCII: 95, Glyphs: r.Glyphs}
	analyze(&row)
	if row.Empty != 0 || row.Collisions != 94*93/2 || row.Mean != 0 || eligible(row) {
		t.Fatalf("exact collisions were hidden: %+v", row)
	}
	row = Result{ASCII: 95, Glyphs: fixture().Glyphs}
	analyze(&row)
	if row.Empty != 94 || eligible(row) {
		t.Fatal("blank glyph exclusion")
	}
}

func TestParetoSeparatesGlobalAndPerSize(t *testing.T) {
	rows := []Result{
		{ASCII: 95, PX: 8, Bytes: 100, Mean: .4},
		{ASCII: 95, PX: 8, Bytes: 120, Mean: .3},
		{ASCII: 95, PX: 12, Bytes: 120, Mean: .3},
		{ASCII: 95, PX: 16, Bytes: 140, Mean: .6},
		{ASCII: 94, PX: 16, Bytes: 90, Mean: .9},
		{ASCII: 95, PX: 8, Bytes: 100, Mean: .4},
	}
	pareto(rows)
	if !rows[0].Frontier || rows[1].Frontier || rows[2].Frontier || !rows[2].SizeFrontier || !rows[3].Frontier || rows[4].Frontier || !rows[5].Frontier {
		t.Fatalf("wrong dominance: %+v", rows)
	}
}

func TestSourceMismatchPreservesExistingFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "font.ttf")
	if err := os.WriteFile(path, []byte("old"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := source(path, "https://example.invalid/font.ttf", "wrong", false, false); err == nil {
		t.Fatal("accepted wrong hash")
	}
	b, err := os.ReadFile(path)
	if err != nil || string(b) != "old" {
		t.Fatal("source modified on mismatch")
	}
}
