package main

import (
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"
)

func stableFixture() Audio {
	a := Audio{Rate: 32000, Samples: make([][2]float32, 32000*8)}
	seed := uint32(17)
	for i := range a.Samples {
		seed = 1664525*seed + 1013904223
		noise := float64(int32(seed)) / 2147483648 * .01
		v := float32(.1*math.Sin(2*math.Pi*211.13*float64(i)/32000) + noise)
		a.Samples[i] = [2]float32{v, .8 * v}
	}
	return a
}
func TestIndependentSampleDetector(t *testing.T) {
	for _, kind := range []string{"stable", "gap", "repeat", "hold", "trailing-gap"} {
		t.Run(kind, func(t *testing.T) {
			a := stableFixture()
			p, n := 32000*4, 640
			switch kind {
			case "gap":
				clear(a.Samples[p : p+n])
			case "repeat":
				copy(a.Samples[p:p+n], a.Samples[p-n:p])
			case "hold":
				for j := p; j < p+n; j++ {
					a.Samples[j] = a.Samples[p-1]
				}
			case "trailing-gap":
				clear(a.Samples[len(a.Samples)-n:])
			}
			got := discontinuities(a, 0, 8)
			if (len(got) == 0) != (kind == "stable") {
				t.Fatalf("%s: %v", kind, got)
			}
		})
	}
}

// Optional real-capture regression; no raw audio enters Git. Point this at the
// preserved first preflight directory to reproduce the previously missed case.
func TestSavedAresRepeatRegression(t *testing.T) {
	dir := os.Getenv("T64_PREFLIGHT_FIXTURE")
	if dir == "" {
		t.Skip("set T64_PREFLIGHT_FIXTURE to the preserved first preflight")
	}
	for _, name := range []string{"ares_8.wav", "injected_repeat_8.wav"} {
		a, err := readWAV(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		got := discontinuities(a, 0, 8)
		if (len(got) == 0) != (name == "ares_8.wav") {
			t.Fatalf("%s: %v", name, got)
		}
		if name == "injected_repeat_8.wav" {
			found := false
			for _, v := range got {
				if v.Kind == "square_cadence_suspect" && math.Abs(v.Start-5) < .02 {
					found = true
				}
			}
			if !found {
				t.Fatalf("missing cadence suspect at injection: %v", got)
			}
		}
	}
}

func TestRepeatOffStrideAndSquareCadence(t *testing.T) {
	for _, square := range []bool{false, true} {
		a := stableFixture()
		if square {
			for i := range a.Samples {
				v := float32(.1)
				if (i/291)%2 == 0 {
					v = -v
				}
				a.Samples[i] = [2]float32{v, v}
			}
		}
		if got := discontinuities(a, 0, 8); len(got) != 0 {
			t.Fatalf("baseline square=%v: %v", square, got)
		}
		p, n := 4*a.Rate+13, 647
		copy(a.Samples[p:p+n], a.Samples[p-n:p])
		if got := discontinuities(a, 0, 8); len(got) == 0 {
			t.Fatalf("missed repeat square=%v", square)
		}
	}
}

func TestGainAndRateAreNotDiscontinuities(t *testing.T) {
	a := stableFixture()
	a.Rate = 48000
	for i := range a.Samples {
		a.Samples[i][0] *= .3
		a.Samples[i][1] *= .7
	}
	if v := discontinuities(a, 0, 5); len(v) != 0 {
		t.Fatal(v)
	}
}

func TestNaturalBassPlateaus(t *testing.T) {
	a := Audio{Rate: 32000, Samples: make([][2]float32, 64000)}
	for i := range a.Samples {
		v := float32(.1)
		if math.Sin(2*math.Pi*43.6535*float64(i)/32000) < 0 {
			v = -v
		}
		a.Samples[i] = [2]float32{v, v}
	}
	if v := discontinuities(a, 0, 2); len(v) != 0 {
		t.Fatal(v)
	}
}

func TestNaturalMixedSquarePlateaus(t *testing.T) {
	a := Audio{Rate: 32006, Samples: make([][2]float32, 64012)}
	for i := range a.Samples {
		v := float32(0)
		for k, hz := range []float64{65.4064, 130.8128} {
			amplitude := float32(.1 - float64(k)*.03)
			if math.Sin(2*math.Pi*hz*float64(i)/float64(a.Rate)) > 0 {
				v += amplitude
			} else {
				v -= amplitude
			}
		}
		a.Samples[i] = [2]float32{v, v}
	}
	if got := discontinuities(a, 0, 2); len(got) > 0 {
		t.Fatal(got)
	}
}
func TestWaveRoundTrip(t *testing.T) {
	a := stableFixture()
	p := filepath.Join(t.TempDir(), "a.wav")
	if e := writeWAV(p, a); e != nil {
		t.Fatal(e)
	}
	b, e := readWAV(p)
	if e != nil {
		t.Fatal(e)
	}
	if b.Rate != a.Rate || len(b.Samples) != len(a.Samples) {
		t.Fatal("dimensions")
	}
	for i := range a.Samples {
		for c := 0; c < 2; c++ {
			if math.Abs(float64(a.Samples[i][c]-b.Samples[i][c])) > 1./32768 {
				t.Fatal("quantization")
			}
		}
	}
}
func TestWave24BitSign(t *testing.T) {
	p := filepath.Join(t.TempDir(), "a.wav")
	a := Audio{Rate: 48000, Samples: [][2]float32{{-.5, .5}}}
	if e := writeWAV(p, a); e != nil {
		t.Fatal(e)
	}
	b, _ := os.ReadFile(p)
	b = append(b[:44], 0, 0, 0xc0, 0, 0, 0x40)
	binary.LittleEndian.PutUint16(b[34:], 24)
	binary.LittleEndian.PutUint16(b[32:], 6)
	binary.LittleEndian.PutUint32(b[28:], 48000*6)
	binary.LittleEndian.PutUint32(b[4:], 42)
	binary.LittleEndian.PutUint32(b[40:], 6)
	if e := os.WriteFile(p, b, 0600); e != nil {
		t.Fatal(e)
	}
	got, e := readWAV(p)
	if e != nil || got.Samples[0] != a.Samples[0] {
		t.Fatalf("%v %v", got, e)
	}
}
func TestMalformedInputs(t *testing.T) {
	p := filepath.Join(t.TempDir(), "bad.wav")
	os.WriteFile(p, []byte("RIFFxxxxxxxxWAVE"), 0600)
	if _, e := readWAV(p); e == nil {
		t.Fatal("accepted malformed wave")
	}
	for _, b := range [][]byte{nil, []byte("T64S\x01\x01\x00\x00\x00"), []byte("T64S\x01\x01\x00\x00\x00\xff\x00\x00\x00")} {
		if _, e := scoreRows(b); e == nil {
			t.Fatal("accepted malformed score")
		}
	}
}
func TestFFT(t *testing.T) {
	a := make([]complex128, 512)
	for i := range a {
		a[i] = complex(math.Sin(2*math.Pi*32*float64(i)/512), 0)
	}
	fft(a)
	if math.Abs(imag(a[32])+256) > 1e-8 {
		t.Fatal(a[32])
	}
}

func TestIdleMeasurementAndMissingBaseline(t *testing.T) {
	a := Audio{Rate: 8000, Samples: make([][2]float32, 40000)}
	r := Result{Passed: true, RMS: []float64{-20, -20}}
	analyzeIdle(&r, Audio{}, true)
	if r.Passed {
		t.Fatal("missing idle passed")
	}
	for i := range a.Samples {
		a.Samples[i] = [2]float32{.0001, .0001}
	}
	r = Result{Passed: true, RMS: []float64{-20, -20}}
	analyzeIdle(&r, a, true)
	if !r.Passed || math.Abs(r.IdleRMS[0]+80) > .01 {
		t.Fatal(r)
	}
	for i := range a.Samples {
		a.Samples[i] = [2]float32{.1, .1}
	}
	r = Result{Passed: true, RMS: []float64{-20, -20}}
	analyzeIdle(&r, a, true)
	if r.Passed {
		t.Fatal("noisy idle passed")
	}
}
