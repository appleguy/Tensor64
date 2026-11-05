package main

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
)

func serviceFixture(t *testing.T, nightly bool, mock mockInput) (*fixture, string, string) {
	t.Helper()
	f := newFixture(t)
	a := f.doc["rom"]
	layout := f.doc["layout"]
	config := f.doc["artifacts"].([]any)[0]
	arms := []any{map[string]any{"id": "A", "rom": a, "layout": layout, "config": config, "repetitions": 4, "warmup_discards": 0}, map[string]any{"id": "B", "rom": a, "layout": layout, "config": config, "repetitions": 2, "warmup_discards": 0}}
	order := []string{"A", "B", "A"}
	kind := "ABA"
	blocks := 2
	if nightly {
		arms = arms[:1]
		arms[0].(map[string]any)["repetitions"] = 3
		order = []string{"A"}
		kind = "single"
		blocks = 3
	}
	f.doc = map[string]any{"schema": "t64.hilplan-manifest.v1", "run_id": "run-1", "admission_ticket_id": "run-1", "arms": arms, "sequence": map[string]any{"kind": kind, "blocks": blocks, "order": order, "seed": 17}, "primary_metric": map[string]any{"name": "test", "unit": "ms", "direction": "lower"}, "capture_plan": map[string]any{"sram_regions": []any{}, "sim_pre": true, "sim_post": true}}
	f.write(t)
	fixturePath := filepath.Join(f.dir, "mock.json")
	b, e := json.Marshal(mock)
	if e != nil {
		t.Fatal(e)
	}
	if e = os.WriteFile(fixturePath, b, 0600); e != nil {
		t.Fatal(e)
	}
	return f, fixturePath, filepath.Join(f.dir, "result")
}
func testRun(t *testing.T, f *fixture, fixturePath, dir string, want int) {
	t.Helper()
	var out, errs bytes.Buffer
	code := run([]string{"run", f.manifest, "--mock", fixturePath, "--out", dir, "--issue", "T-17"}, &out, &errs)
	if code != want {
		t.Fatalf("run exit %d want %d: %s %s", code, want, &out, &errs)
	}
}
func readVerdict(t *testing.T, dir string) verdict {
	t.Helper()
	b, e := os.ReadFile(filepath.Join(dir, "verdict.json"))
	if e != nil {
		t.Fatal(e)
	}
	var v verdict
	if e = json.Unmarshal(b, &v); e != nil {
		t.Fatal(e)
	}
	return v
}
func fakePC(t *testing.T, dir string) string {
	t.Helper()
	log := filepath.Join(dir, "pc.log")
	script := []byte("#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"$PC_LOG\"\n")
	if e := os.WriteFile(filepath.Join(dir, "pc"), script, 0700); e != nil {
		t.Fatal(e)
	}
	t.Setenv("PATH", dir+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("PC_LOG", log)
	return log
}
func TestServiceABAAndReport(t *testing.T) {
	f, fixturePath, dir := serviceFixture(t, false, mockInput{Values: []float64{10, 13, 12, 20, 26, 22}})
	testRun(t, f, fixturePath, dir, 0)
	var out, errs bytes.Buffer
	if code := run([]string{"report", dir}, &out, &errs); code != 9 {
		t.Fatalf("report %d: %s", code, &errs)
	}
	v := readVerdict(t, dir)
	if v.Status != "unscored" || len(v.Contrasts) != 4 || len(v.BlockDeltas) != 2 || *v.Mean != 3.5 || len(v.CI) != 2 {
		t.Fatalf("unexpected verdict %+v", v)
	}
	if math.Abs(studentCritical(1)-12.7062047) > 0.0001 {
		t.Fatal("wrong Student-t critical value")
	}
	if !strings.Contains(out.String(), "document:put") {
		t.Fatal(out.String())
	}
	for _, name := range []string{"index.md", "sim_pre.json", "sim_post.json", "capture-001.json"} {
		if _, e := os.Stat(filepath.Join(dir, name)); e != nil {
			t.Fatal(e)
		}
	}
	log := fakePC(t, f.dir)
	out.Reset()
	if code := run([]string{"report", dir, "--post"}, &out, &errs); code != 9 {
		t.Fatal(code, errs.String())
	}
	b, e := os.ReadFile(log)
	if e != nil || !strings.Contains(string(b), "document:put T-17 hil-result-run-1") {
		t.Fatal(string(b), e)
	}
}
func TestServiceBusyAndPartial(t *testing.T) {
	t.Run("busy does not invoke transport", func(t *testing.T) {
		f, fp, dir := serviceFixture(t, false, mockInput{Values: []float64{1, 2, 3, 4, 5, 6}})
		lock, e := os.OpenFile(f.lock, os.O_CREATE|os.O_RDWR, 0600)
		if e != nil {
			t.Fatal(e)
		}
		defer lock.Close()
		if e = syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); e != nil {
			t.Fatal(e)
		}
		defer syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
		testRun(t, f, fp, dir, 3)
		if _, e = os.Stat(filepath.Join(dir, "sim_pre.json")); !os.IsNotExist(e) {
			t.Fatalf("transport touched: %v", e)
		}
	})
	t.Run("failure releases admission", func(t *testing.T) {
		f, fp, dir := serviceFixture(t, false, mockInput{Values: []float64{1, 2, 3, 4, 5, 6}, FailAt: 3})
		testRun(t, f, fp, dir, 7)
		if e := checkLock(f.lock); e != nil {
			t.Fatal(e)
		}
		var out, errs bytes.Buffer
		if code := run([]string{"report", dir}, &out, &errs); code != 7 {
			t.Fatal(code, errs.String())
		}
		if v := readVerdict(t, dir); v.Status != "partial" {
			t.Fatal(v.Status)
		}
	})
	t.Run("stale metadata preserved", func(t *testing.T) {
		f, fp, dir := serviceFixture(t, false, mockInput{Values: []float64{1, 2, 3, 4, 5, 6}})
		if e := os.WriteFile(f.lock, []byte("stale"), 0600); e != nil {
			t.Fatal(e)
		}
		var out, errs bytes.Buffer
		if code := run([]string{"run", f.manifest, "--mock", fp, "--out", dir}, &out, &errs); code != 0 {
			t.Fatal(code, errs.String())
		}
		b, _ := os.ReadFile(f.lock)
		if string(b) != "stale" || !strings.Contains(out.String(), "stale lock metadata") {
			t.Fatal(string(b), out.String())
		}
	})
}
func TestMockNightly(t *testing.T) {
	for _, drift := range []bool{false, true} {
		t.Run(map[bool]string{false: "healthy", true: "drift"}[drift], func(t *testing.T) {
			n := &nightlyInput{TokenMS: []float64{100, 100, 100}, PIRate: []float64{1000, 1000, 1000}, BaselineToken: []float64{100, 100, 100, 100, 100, 100, 100}, BaselinePI: []float64{1000, 1000, 1000, 1000, 1000, 1000, 1000}}
			if drift {
				n.TokenMS = []float64{106, 106, 106}
			}
			f, fp, dir := serviceFixture(t, true, mockInput{Values: []float64{1, 1, 1}, Nightly: n})
			testRun(t, f, fp, dir, 0)
			log := fakePC(t, f.dir)
			for i := 0; i < 2; i++ {
				var out, errs bytes.Buffer
				code := run([]string{"report", dir, "--post"}, &out, &errs)
				want := 0
				if drift {
					want = 1
				}
				if code != want {
					t.Fatal(code, errs.String())
				}
				if !drift && out.Len() != 0 {
					t.Fatal(out.String())
				}
			}
			b, e := os.ReadFile(log)
			if drift {
				if e != nil || strings.Count(string(b), "issue comment") != 1 {
					t.Fatal(string(b), e)
				}
			} else if !os.IsNotExist(e) {
				t.Fatalf("healthy posted: %s %v", b, e)
			}
		})
	}
}

func TestReportRejectsCaptureTampering(t *testing.T) {
	f, fp, dir := serviceFixture(t, false, mockInput{Values: []float64{1, 2, 3, 4, 5, 6}})
	testRun(t, f, fp, dir, 0)
	if err := os.WriteFile(filepath.Join(dir, "capture-001.json"), []byte("changed"), 0600); err != nil {
		t.Fatal(err)
	}
	var out, errs bytes.Buffer
	if code := run([]string{"report", dir}, &out, &errs); code != 7 {
		t.Fatal(code, errs.String())
	}
	if v := readVerdict(t, dir); v.Status != "partial" {
		t.Fatal(v.Status)
	}
}

func TestV1SchemaCopyMatchesPublished(t *testing.T) {
	b, err := os.ReadFile("../../codesign/schemas/hil_manifest_v1.schema.json")
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(b, schemaV1) {
		t.Fatal("embedded v1 schema differs from published schema")
	}
}
