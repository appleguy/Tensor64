package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"testing"
)

func TestEmbeddedSchemasMatchCanonical(t *testing.T) {
	files, err := layoutSchemas.ReadDir("schemas")
	if err != nil {
		t.Fatal(err)
	}
	for _, file := range files {
		got, _ := layoutSchemas.ReadFile("schemas/" + file.Name())
		want, err := os.ReadFile("../../codesign/schemas/" + file.Name())
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("embedded %s differs from canonical schema; refresh snapshot", file.Name())
		}
	}
}

func TestEveryLayoutV2Fixture(t *testing.T) {
	paths, err := filepath.Glob("../../codesign/layout_v2_fixtures/*.json")
	if err != nil || len(paths) < 13 {
		t.Fatalf("fixtures: %v (%d)", err, len(paths))
	}
	for _, path := range paths {
		t.Run(filepath.Base(path), func(t *testing.T) {
			data, err := os.ReadFile(path)
			if err != nil {
				t.Fatal(err)
			}
			var f struct {
				ID       string `json:"id"`
				Expected struct {
					Schema     string   `json:"schema"`
					Mechanical string   `json:"mechanical"`
					Errors     []string `json:"errors"`
					Peak       int64    `json:"rdram_high_water_bytes"`
				} `json:"expected"`
				Layout json.RawMessage `json:"layout"`
			}
			if err := json.Unmarshal(data, &f); err != nil {
				t.Fatal(err)
			}
			payload, version, err := layoutPayload(data)
			if err != nil {
				t.Fatal(err)
			}
			if version == layoutVersion {
				l, issues := DecodeLayoutV1(payload)
				if len(issues) > 0 {
					t.Fatal(issues)
				}
				r := CheckLayoutV1(l)
				if !r.Valid || r.RDRAM.PredictedBytes != f.Expected.Peak {
					t.Fatalf("legacy fixture: %+v", r)
				}
				return
			}
			if version == "deployment-layout-v3" {
				r3 := CheckLayoutV3(payload, 0)
				got := []string{}
				for _, e := range r3.Errors {
					got = append(got, e.Code)
				}
				got = uniqueSorted(got)
				want := uniqueSorted(f.Expected.Errors)
				if !reflect.DeepEqual(got, want) {
					t.Fatalf("codes=%v want=%v; errors=%+v", got, want, r3.Errors)
				}
				if r3.Valid != (f.Expected.Mechanical == "PASS") {
					t.Fatalf("valid=%t want verdict=%s", r3.Valid, f.Expected.Mechanical)
				}
				if f.Expected.Peak > 0 && (len(r3.Tiers) == 0 || r3.Tiers[0].HighWater != f.Expected.Peak) {
					t.Fatalf("peak=%+v want=%d", r3.Tiers, f.Expected.Peak)
				}
				if f.Expected.Schema == "FAIL" && len(r3.Tiers) != 0 {
					t.Fatal("mechanical checks ran after schema failure")
				}
				var out, stderr bytes.Buffer
				code := runLayout([]string{path, "--json"}, &out, &stderr)
				if (code == 0) != r3.Valid || stderr.Len() != 0 {
					t.Fatalf("CLI code=%d stderr=%s", code, stderr.String())
				}
				if !json.Valid(out.Bytes()) {
					t.Fatal("invalid JSON")
				}
				again := new(bytes.Buffer)
				runLayout([]string{path, "--json"}, again, &stderr)
				if !bytes.Equal(out.Bytes(), again.Bytes()) {
					t.Fatal("unstable JSON")
				}
				return
			}
			r := CheckLayoutV2(payload)
			got := []string{}
			for _, e := range r.Errors {
				got = append(got, e.Code)
			}
			got = uniqueSorted(got)
			want := uniqueSorted(f.Expected.Errors)
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("codes=%v want=%v; errors=%+v", got, want, r.Errors)
			}
			if r.Valid != (f.Expected.Mechanical == "PASS") {
				t.Fatalf("valid=%t want verdict=%s", r.Valid, f.Expected.Mechanical)
			}
			if f.Expected.Peak > 0 && (len(r.Tiers) == 0 || r.Tiers[0].HighWater != f.Expected.Peak) {
				t.Fatalf("peak=%+v want=%d", r.Tiers, f.Expected.Peak)
			}
			if f.Expected.Schema == "FAIL" && len(r.Tiers) != 0 {
				t.Fatal("mechanical checks ran after schema failure")
			}
			var out, stderr bytes.Buffer
			code := runLayout([]string{path, "--json"}, &out, &stderr)
			if (code == 0) != r.Valid || stderr.Len() != 0 {
				t.Fatalf("CLI code=%d stderr=%s", code, stderr.String())
			}
			if !json.Valid(out.Bytes()) {
				t.Fatal("invalid JSON")
			}
			again := new(bytes.Buffer)
			runLayout([]string{path, "--json"}, again, &stderr)
			if !bytes.Equal(out.Bytes(), again.Bytes()) {
				t.Fatal("unstable JSON")
			}
		})
	}
}

func uniqueSorted(a []string) []string {
	s := stringSet(a)
	out := []string{}
	for v := range s {
		out = append(out, v)
	}
	sort.Strings(out)
	return out
}

func TestV2MeasuredHighWaterAndTolerance(t *testing.T) {
	for _, tc := range []struct {
		name     string
		measured int64
	}{{"good_l110", 7226072}, {"good_cdb3", 8126704}} {
		t.Run(tc.name, func(t *testing.T) {
			path := "../../codesign/layout_v2_fixtures/" + tc.name + ".json"
			for _, delta := range []int64{0, -1, 1} {
				var out, stderr bytes.Buffer
				measured := tc.measured + delta
				code := runLayout([]string{path, "--measured", fmt.Sprint(measured), "--json"}, &out, &stderr)
				var r LayoutV2Report
				if err := json.Unmarshal(out.Bytes(), &r); err != nil {
					t.Fatal(err)
				}
				if r.AbsDelta == nil || *r.AbsDelta != absTest(delta) || r.Delta == nil || *r.Delta != -delta || (code == 0) != (delta == 0) {
					t.Fatalf("measurement code=%d report=%+v", code, r)
				}
			}
			var out, stderr bytes.Buffer
			if code := runLayout([]string{path, "--measured", fmt.Sprint(tc.measured - 1), "--tolerance", "1"}, &out, &stderr); code != 0 || !strings.Contains(out.String(), "absolute delta 1 B; tolerance 1 B") {
				t.Fatalf("text comparison: %d %s %s", code, out.String(), stderr.String())
			}
		})
	}
}
func absTest(n int64) int64 {
	if n < 0 {
		return -n
	}
	return n
}

func TestV2AddressExtentAndAliases(t *testing.T) {
	l := v2FixtureObject(t)
	l["regions"].([]any)[0].(map[string]any)["offset_bytes"] = float64(0xa0000000)
	data, _ := json.Marshal(l)
	r := CheckLayoutV2(data)
	if !r.Valid || r.Tiers[0].HighWater != 7226072 {
		t.Fatalf("KSEG1 alias was not normalized: %+v", r.Errors)
	}
	for _, raw := range l["regions"].([]any) {
		region := raw.(map[string]any)
		if region["id"] == "historical_residual" {
			region["offset_bytes"] = float64(1000000)
		}
	}
	data, _ = json.Marshal(l)
	r = CheckLayoutV2(data)
	if r.Valid || *r.Tiers[0].PolicyMargin <= 0 || *r.Tiers[0].PolicyExtentMargin >= 0 {
		t.Fatalf("address extent must fail independently of live-byte peak: %+v", r.Tiers[0])
	}
}

func TestCacheAuditUsesLineUnionAndReportsPressure(t *testing.T) {
	conflict := cacheConflict{A: "a", B: "b", Lines: 1, Edge: true}
	a := v2Audit{Phase: "decode_head", Report: cacheAudit{Functions: map[string]cacheFunction{"a": {Address: "0x80010000", Size: 32}, "b": {Address: "0x80014000", Size: 32}}, Count: 2, Bytes: 64, Lines: 1, Footprint: 32, Fraction: 0.002, ConflictLines: 1, Conflicts: []cacheConflict{conflict}, Edges: []cacheConflict{conflict}}}
	issues := []LayoutIssue{}
	add := func(c, m string) { issues = append(issues, LayoutIssue{c, m}) }
	r := checkCacheAudit(a, add)
	if len(issues) > 0 || r.HotBytes != 64 || r.Footprint != 32 || r.CallEdges != 1 {
		t.Fatalf("pressure below capacity: %+v %+v", r, issues)
	}
	// Overlapping symbols describe the same physical line, charged only once.
	a.Report.Functions["b"] = cacheFunction{Address: "0x80010001", Size: 1}
	a.Report.Bytes = 33
	issues = nil
	r = checkCacheAudit(a, add)
	if len(issues) > 0 || r.HotBytes != 32 {
		t.Fatalf("deduplicated rounded lines: %+v %+v", r, issues)
	}
	a.Report.Functions = map[string]cacheFunction{"huge": {Address: "0x80010000", Size: 1048576}}
	a.Report.Count = 1
	a.Report.Bytes = 1048576
	a.Report.Lines = 512
	a.Report.Footprint = 16384
	a.Report.Fraction = 1
	a.Report.ConflictLines = 0
	a.Report.Conflicts = nil
	a.Report.Edges = nil
	issues = nil
	r = checkCacheAudit(a, add)
	if r.HotBytes != 1048576 || len(issues) != 1 || issues[0].Code != "E_ICACHE_HOTSET" {
		t.Fatalf("large interval exact count: %+v %+v", r, issues)
	}
}

func TestLayoutInvalidToleranceAndInput(t *testing.T) {
	for _, args := range [][]string{{"--tolerance"}, {"--tolerance", "-1", "--measured", "0"}, {"--tolerance", "0"}, {"--tolerance", "0", "--tolerance", "0", "--measured", "0"}} {
		var out, stderr bytes.Buffer
		args = append(args, "--json")
		if code := runLayout(args, &out, &stderr); code != 2 || !json.Valid(out.Bytes()) || stderr.Len() != 0 {
			t.Fatalf("bad args %v: code=%d stdout=%s stderr=%s", args, code, out.String(), stderr.String())
		}
	}
}

func v2FixtureObject(t *testing.T) map[string]any {
	t.Helper()
	data, err := os.ReadFile("../../codesign/layout_v2_fixtures/good_l110.json")
	if err != nil {
		t.Fatal(err)
	}
	var f map[string]any
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatal(err)
	}
	return f["layout"].(map[string]any)
}
func TestV2AdditionalMechanicalChecks(t *testing.T) {
	for _, tc := range []struct {
		name, code string
		mutate     func(map[string]any)
	}{
		{"missing_source", "E_REFERENCE", func(l map[string]any) { delete(l["sources"].(map[string]any), "hardware") }},
		{"missing_layer_phase", "E_REFERENCE", func(l map[string]any) { p := l["phases"].([]any); l["phases"] = append(p[:5], p[6:]...) }},
		{"duplicate_output_kind", "E_REFERENCE", func(l map[string]any) { o := l["outputs"].([]any); o[1].(map[string]any)["kind"] = "logits_f32" }},
		{"usable_exceeds_reserved", "E_RESERVATION", func(l map[string]any) { l["regions"].([]any)[0].(map[string]any)["size_bytes"] = float64(32769) }},
		{"non_power_alignment", "E_ALIGNMENT", func(l map[string]any) { l["regions"].([]any)[0].(map[string]any)["alignment_bytes"] = float64(3) }},
		{"last_dma_slot", "E_DMA_SLOT", func(l map[string]any) { l["transfers"].([]any)[0].(map[string]any)["slot_count"] = float64(2) }},
		{"padded_source_tail", "E_DMA_SLOT", func(l map[string]any) {
			l["transfers"].([]any)[0].(map[string]any)["transfer_bytes"] = float64(1048577)
		}},
		{"dma_lifetime", "E_DMA_LIFETIME", func(l map[string]any) {
			l["regions"].([]any)[5].(map[string]any)["lifetime"] = map[string]any{"kind": "phases", "phases": []any{"boot"}}
		}},
		{"kv_context", "E_KV_CACHE", func(l map[string]any) { l["kv_cache"].(map[string]any)["context_length"] = float64(129) }},
		{"cache_summary", "E_ICACHE_REPORT", func(l map[string]any) {
			l["icache"].([]any)[0].(map[string]any)["report"].(map[string]any)["hot_bytes"] = float64(1)
		}},
		{"source_bound_without_evidence", "E_COVERAGE", func(l map[string]any) { l["coverage"] = "source_bound" }},
		{"unknown_property", "E_SCHEMA", func(l map[string]any) { l["invented"] = true }},
		{"wrong_dcache_line_size", "E_SCHEMA", func(l map[string]any) { l["dcache"].(map[string]any)["line_bytes"] = float64(32) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			l := v2FixtureObject(t)
			tc.mutate(l)
			data, _ := json.Marshal(l)
			r := CheckLayoutV2(data)
			found := false
			for _, e := range r.Errors {
				if e.Code == tc.code {
					found = true
				}
			}
			if r.Valid || !found {
				t.Fatalf("missing %s: %+v", tc.code, r.Errors)
			}
		})
	}
}
