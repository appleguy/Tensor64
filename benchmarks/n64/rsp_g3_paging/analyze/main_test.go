package main

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func syntheticReceipt() receipt {
	r := receipt{Schema: "tensor64-rsp-g3-paging-ab-v1", Passed: true}
	r.Baseline = arm{Passed: true, Evidence: "MEASURED-PHYS", Variant: "generic", Dataset: "077212bf", Source: "e0df57c9"}
	r.Paged = arm{Passed: true, Evidence: "MEASURED-PHYS", Variant: "paged", Dataset: "077212bf", Source: "e0df57c9"}
	for i := 0; i < 1000; i++ {
		f, rows, cols := uint64(2), uint64(128), uint64(512)
		if i%2 != 0 {
			f, rows, cols = 8, 64, 576
		}
		a := sample{"index": uint64(i), "fixture": f, "rows": rows, "cols": cols, "input_crc": 7, "expected_crc": 8, "output_crc": 8, "groups_seen": rows / 32 * cols / 64, "timing_valid": 1, "wall_count": 1000, "prep_count": 200, "kernel_dpc": 800, "compute_dpc": 600}
		b := sample{}
		for k, v := range a {
			b[k] = v
		}
		b["wall_count"] = 900
		b["prep_count"] = 190
		b["kernel_dpc"] = 760
		if i/2%2 == 0 {
			b["reload"] = 1
			b["wall_count"] = 1000
			b["load_enqueue_count"] = 20
		}
		r.Baseline.Samples = append(r.Baseline.Samples, a)
		r.Paged.Samples = append(r.Paged.Samples, b)
	}
	return r
}
func TestPhysicalJoinAndConditionalReloadTax(t *testing.T) {
	fs, taxes, e := analyze(syntheticReceipt())
	if e != nil {
		t.Fatal(e)
	}
	if len(fs) != 2 || fs[0].ID != 2 || fs[1].ID != 8 {
		t.Fatalf("unsorted fixture output: %+v", fs)
	}
	for _, f := range fs {
		if f.Calls != 500 || f.Reloads != 250 || f.Hit.Delta["wall_count"] != -100 || f.Miss.Delta["wall_count"] != 0 {
			t.Fatalf("bad paired strata: %+v", f)
		}
	}
	for _, v := range taxes {
		if v.Count != 100 {
			t.Fatalf("wrong reload tax %+v", v)
		}
	}
}
func TestRejectUnvalidatedEmulatorOrDifferentIdentity(t *testing.T) {
	cases := []func(*receipt){func(r *receipt) { r.Passed = false }, func(r *receipt) { r.Paged.Evidence = "ARES" }, func(r *receipt) { r.Paged.Samples[2]["input_crc"]++ }, func(r *receipt) { r.Paged.Samples[3]["timing_valid"] = 0 }, func(r *receipt) { r.Baseline.Dataset = "unknown" }, func(r *receipt) { r.Paged.Samples = r.Paged.Samples[:999] }}
	for i, mutate := range cases {
		r := syntheticReceipt()
		mutate(&r)
		if _, _, e := analyze(r); e == nil {
			t.Errorf("case%d accepted", i)
		}
	}
}
func TestNoReloadContrastIsUnidentified(t *testing.T) {
	r := syntheticReceipt()
	for _, s := range r.Paged.Samples {
		s["reload"] = 0
	}
	if _, _, e := analyze(r); e == nil {
		t.Fatal("accepted tax without within-shape contrast")
	}
}
func champion() (trained, []command) {
	var t trained
	t.Groups = 5
	t.Layers = 2
	t.Loops = 2
	t.Passes = 20
	t.Shared = 704
	t.Expert = 640
	t.TopK = 1
	t.Vocab = 16384
	falsity := false
	t.Runtime.Synthetic = &falsity
	t.Router = &falsity
	t.Runtime.Export.Architecture = championArchitecture
	t.Context = 256
	t.Engram = "real"
	t.EngramLayout.GEMV = championEngram
	t.Assets = map[string]asset{"z3_head.bin": {Bytes: 1089792}, "engram_kv_fused.bin": {Bytes: 264192}}
	t.Runtime.Head = "z3_head.bin"
	t.Runtime.Attention = true
	t.Runtime.RouterOnly = true
	t.Runtime.Layout = "paired-centered-v1"
	t.Runtime.FFN = true
	dims := [][2]int{{512, 512}, {128, 512}, {128, 512}, {512, 512}, {704, 512}, {704, 512}, {512, 704}, {640, 512}, {640, 512}, {512, 640}, {128, 512}, {16384, 128}, {1024, 512}}
	out := []command{}
	add := func(id int) {
		d := dims[id]
		m := "cached"
		if d[1] > 512 {
			m = "wide"
		}
		out = append(out, command{id, d[0], d[1], m})
	}
	for g := 0; g < t.Groups; g++ {
		for loop := 0; loop < t.Loops; loop++ {
			for l := 0; l < t.Layers; l++ {
				add(0)
				if loop == 0 {
					add(1)
					add(2)
				}
				for _, id := range []int{3, 4, 5, 7, 8, 6, 9} {
					add(id)
				}
				if g == 0 && loop == 0 && l == 0 {
					add(12)
				}
			}
		}
	}
	add(10)
	add(11)
	return t, out
}
func TestTrainedCountsAndAttentionInvalidations(t *testing.T) {
	tr, order := champion()
	rows, loads, base, e := schedule(tr, order)
	if e != nil {
		t.Fatal(e)
	}
	if len(order) != 183 || loads != 60 || base != 20 {
		t.Fatalf("counts commands%d loads%d baseline%d", len(order), loads, base)
	}
	if rows[1].Calls != 10 || rows[0].Calls != 20 || rows[10].Calls != 1 || rows[11].Fixture != -1 || rows[12].Fixture != -1 {
		t.Fatal("schedule mapping changed")
	}
	truth := true
	tr.Runtime.Synthetic = &truth
	if _, _, _, e = schedule(tr, order); e == nil {
		t.Fatal("synthetic manifest accepted as trained")
	}
	falsity := false
	tr.Runtime.Synthetic = &falsity
	if _, _, _, e = schedule(tr, order[:182]); e == nil {
		t.Fatal("missing command accepted")
	}
}
func TestPortableProjectionExcludesCPUAndMissKernelBias(t *testing.T) {
	tr, order := champion()
	sch, loads, base, e := schedule(tr, order)
	if e != nil {
		t.Fatal(e)
	}
	shapes := map[int][2]uint64{2: {128, 512}, 3: {512, 512}, 4: {704, 512}, 5: {512, 704}, 6: {640, 512}, 7: {512, 640}}
	fs := []fixture{}
	for id, shape := range shapes {
		fs = append(fs, fixture{ID: uint64(id), Rows: shape[0], Cols: shape[1], Delta: map[string]float64{"wall_count": -500, "kernel_dpc": -64}, Hit: conditional{Calls: 10, Delta: map[string]float64{"wall_count": -500, "kernel_dpc": -32}}})
	}
	taxes := []tax{{Mode: "cached", Count: 100, Min: 80, Max: 120}, {Mode: "wide", Count: 200, Min: 160, Max: 240}, {Mode: "all", Count: 999, Min: 80, Max: 240}}
	a, e := project(fs, taxes, sch, loads, base)
	if e != nil {
		t.Fatal(e)
	}
	for i := range fs {
		fs[i].Delta["wall_count"] = -5000
		fs[i].Hit.Delta["wall_count"] = -5000
	}
	b, e := project(fs, taxes, sch, loads, base)
	if e != nil {
		t.Fatal(e)
	}
	if len(a.Exposure) != 4 || a.Exposure[0].Saving != -a.ExtraTax || a.Exposure[3].Saving != a.PortableSaving || math.Abs(a.BreakEvenExposure*a.GrossService-a.ExtraTax) > 1e-12 {
		t.Fatal("critical-path accounting mismatch")
	}
	if a.PortableSaving != b.PortableSaving || a.DirectWallSaving == b.DirectWallSaving || a.HeadScalar != 3076 || math.Abs(a.ExtraTax-(20*100+20*200)/countPerMS) > 1e-12 || a.ExtraLoadsByMode["cached"] != 20 || a.ExtraLoadsByMode["wide"] != 20 {
		t.Fatalf("CPU bias or wrong taxonomy: %+v %+v", a, b)
	}
	// A kernel shift that occurs only on misses/fixture averages is already
	// included in the supplied wall tax; it must not alter hit service again.
	for i := range fs {
		fs[i].Delta["kernel_dpc"] = -128
		fs[i].Miss.Delta = map[string]float64{"kernel_dpc": -224}
	}
	c, e := project(fs, taxes, sch, loads, base)
	if e != nil {
		t.Fatal(e)
	}
	if c.KernelSaving == b.KernelSaving || c.HitKernelSaving != b.HitKernelSaving || c.EngramSaving != b.EngramSaving || c.PortableSaving != b.PortableSaving || !reflect.DeepEqual(c.KernelByRole, b.KernelByRole) {
		t.Fatal("miss-only kernel shift was double-counted in central estimate")
	}
}
func TestDeterministicAnalysisAndRawPin(t *testing.T) {
	r := syntheticReceipt()
	a, ta, e := analyze(r)
	if e != nil {
		t.Fatal(e)
	}
	b, tb, e := analyze(r)
	if e != nil {
		t.Fatal(e)
	}
	x, _ := json.Marshal(a)
	y, _ := json.Marshal(b)
	if string(x) != string(y) || !reflect.DeepEqual(ta, tb) {
		t.Fatal("non-deterministic analysis")
	}
	p := filepath.Join(t.TempDir(), "raw.log")
	if e = os.WriteFile(p, []byte("raw"), 0600); e != nil {
		t.Fatal(e)
	}
	if _, e = verifyFile(p, "incorrect"); e == nil {
		t.Fatal("modified raw log accepted")
	}
}

func TestMissingOrChangedTrainedArchitectureFailsClosed(t *testing.T) {
	mutations := []struct {
		name   string
		change func(*trained)
	}{
		{"missing synthetic", func(t *trained) { t.Runtime.Synthetic = nil }},
		{"missing router mode", func(t *trained) { t.Router = nil }},
		{"changed dim or rank architecture", func(t *trained) { t.Runtime.Export.Architecture = "changed-dim-or-rank" }},
		{"changed head rank bytes", func(t *trained) { t.Assets["z3_head.bin"] = asset{Bytes: 544896} }},
		{"missing head", func(t *trained) { delete(t.Assets, "z3_head.bin") }},
		{"context", func(t *trained) { t.Context = 128 }},
		{"disabled attention pipeline", func(t *trained) { t.Runtime.Attention = false }},
		{"different Engram fusion", func(t *trained) { t.EngramLayout.GEMV = "split K/V" }},
		{"missing trained router", func(t *trained) { t.Runtime.RouterOnly = false }},
	}
	for _, tt := range mutations {
		t.Run(tt.name, func(t *testing.T) {
			tr, order := champion()
			tt.change(&tr)
			if _, _, _, e := schedule(tr, order); e == nil {
				t.Fatal("unverified schedule accepted")
			}
		})
	}
}
