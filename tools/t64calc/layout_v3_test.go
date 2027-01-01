package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"testing"
)

const v3FixturePath = "../../codesign/layout_v2_fixtures/good_core63_v3.json"

// v3FixtureObject returns the layout subobject of the v3 accounting fixture.
func v3FixtureObject(t *testing.T) map[string]any {
	t.Helper()
	data, err := os.ReadFile(v3FixturePath)
	if err != nil {
		t.Fatal(err)
	}
	var f map[string]any
	if err := json.Unmarshal(data, &f); err != nil {
		t.Fatal(err)
	}
	return f["layout"].(map[string]any)
}

// v3FixturePayload returns the unwrapped layout payload for CheckLayoutV3.
func v3FixturePayload(t *testing.T) []byte {
	t.Helper()
	data, err := os.ReadFile(v3FixturePath)
	if err != nil {
		t.Fatal(err)
	}
	payload, version, err := layoutPayload(data)
	if err != nil {
		t.Fatal(err)
	}
	if version != "deployment-layout-v3" {
		t.Fatalf("fixture version %q", version)
	}
	return payload
}

// TestV3StreamedPILadder verifies the streamed-tier ms/token ladder: the
// fixture declares 2,014,464 B/token and the schema report points 23.0
// (recorded PWD3), 30.0 (PWD2 estimate) and 51.8 MB/s (PWD0 console ceiling),
// giving 87.6 / 67.1 / 38.9 ms per token. The effective rate is the
// fixture's own 23,000,000 B/s when no CLI override is given.
func TestV3StreamedPILadder(t *testing.T) {
	r := CheckLayoutV3(v3FixturePayload(t), 0)
	if !r.Valid {
		t.Fatalf("fixture must PASS: %+v", r.Errors)
	}
	if r.Streamed == nil {
		t.Fatal("streamed cost missing")
	}
	if r.Streamed.BytesPerToken != 2014464 {
		t.Fatalf("bytes_per_token=%d", r.Streamed.BytesPerToken)
	}
	if r.Streamed.EffectiveRate != 23000000 || r.Streamed.Effective.MBPS != 23.0 {
		t.Fatalf("effective %+v", r.Streamed.Effective)
	}
	wantMs := 2014464.0 / 23000000 * 1000
	if r.Streamed.Effective.Ms != wantMs {
		t.Fatalf("effective ms=%v want=%v", r.Streamed.Effective.Ms, wantMs)
	}
	want := []struct {
		mbps, ms float64
		label    string
	}{
		{23.0, 2014464.0 / 23e6 * 1000, "pwd3_recorded"},
		{30.0, 2014464.0 / 30e6 * 1000, "pwd2_estimate"},
		{51.8, 2014464.0 / 51.8e6 * 1000, "pwd0_ceiling"},
	}
	if len(r.Streamed.ReportPoints) != len(want) {
		t.Fatalf("report points=%d", len(r.Streamed.ReportPoints))
	}
	for i, w := range want {
		p := r.Streamed.ReportPoints[i]
		if p.MBPS != w.mbps || p.Label != w.label || p.Ms != w.ms {
			t.Fatalf("point %d: %+v want %+.1f %s %.6f", i, p, w.mbps, w.label, w.ms)
		}
	}
	// Displayed at %.3f these are 87.585 / 67.149 / 38.889 ms/token.
	text := runV3Text(t, nil)
	for _, frag := range []string{"87.585 ms/token", "67.149 ms/token", "38.889 ms/token", "effective rate 23000000 B/s: 87.585 ms/token"} {
		if !strings.Contains(text, frag) {
			t.Fatalf("text output missing %q:\n%s", frag, text)
		}
	}
}

func runV3Text(t *testing.T, args []string) string {
	t.Helper()
	var out, stderr bytes.Buffer
	full := append([]string{v3FixturePath}, args...)
	if code := runLayout(full, &out, &stderr); code != 0 || stderr.Len() != 0 {
		t.Fatalf("code=%d stderr=%s", code, stderr.String())
	}
	return out.String()
}

// TestV3PIRatePrecedence checks the rate precedence: CLI --pi-rate wins over
// the schema pi_rate, which wins over the PWD0 default. The report
// points always come from the schema and never change.
func TestV3PIRatePrecedence(t *testing.T) {
	// CLI override beats the schema default.
	r := CheckLayoutV3(v3FixturePayload(t), 46e6)
	if r.Streamed.EffectiveRate != 46e6 || r.Streamed.Effective.MBPS != 46.0 {
		t.Fatalf("override effective %+v", r.Streamed.Effective)
	}
	if want := 2014464.0 / 46e6 * 1000; r.Streamed.Effective.Ms != want {
		t.Fatalf("override ms=%v want=%v", r.Streamed.Effective.Ms, want)
	}
	if len(r.Streamed.ReportPoints) != 3 || r.Streamed.ReportPoints[0].MBPS != 23.0 || r.Streamed.ReportPoints[2].MBPS != 51.8 {
		t.Fatalf("override must leave report points untouched: %+v", r.Streamed.ReportPoints)
	}

	// Schema pi_rate beats the default; CLI still beats the schema.
	l := v3FixtureObject(t)
	l["pi_rate"].(map[string]any)["bytes_per_second"] = float64(3e7)
	data, _ := json.Marshal(l)
	r = CheckLayoutV3(data, 0)
	if r.Streamed.EffectiveRate != 3e7 {
		t.Fatalf("schema rate effective %+v", r.Streamed.Effective)
	}
	r = CheckLayoutV3(data, 4.6e7)
	if r.Streamed.EffectiveRate != 4.6e7 {
		t.Fatalf("CLI must beat schema rate: %+v", r.Streamed.Effective)
	}
}

// TestV3AdditionalMechanicalChecks mutates the v3 fixture and asserts the
// intended error code fires (extra codes are allowed, matching the v2 pattern).
func TestV3AdditionalMechanicalChecks(t *testing.T) {
	for _, tc := range []struct {
		name, code string
		mutate     func(map[string]any)
	}{
		{"overlay_live_unloaded_phase", "E_OVERLAY_SLOT", func(l map[string]any) {
			for _, raw := range l["regions"].([]any) {
				if raw.(map[string]any)["id"] == "ui_overlay" {
					raw.(map[string]any)["lifetime"] = map[string]any{"kind": "phases", "phases": []any{"prefill"}}
				}
			}
		}},
		{"shared_slot_overlapping_lifetimes", "E_OVERLAY_SLOT", func(l map[string]any) {
			l["regions"] = append(l["regions"].([]any), map[string]any{
				"id": "second_overlay", "tier": "rsp_dmem", "offset_bytes": float64(0), "size_bytes": float64(512),
				"reserved_bytes": float64(512), "alignment_bytes": float64(512), "role": "second overlay on the shared slot",
				"lifetime":   map[string]any{"kind": "static"},
				"residency":  map[string]any{"class": "overlay", "load_phase": "on_demand", "slot_region_id": "overlay_slot", "backing_tier": "cart_rom", "overlap": "none"},
				"source_ref": "core63_geometry",
			})
		}},
		{"sd_region_not_sector_aligned", "E_ALIGNMENT", func(l map[string]any) {
			for _, raw := range l["regions"].([]any) {
				if raw.(map[string]any)["id"] == "tok_backing" {
					raw.(map[string]any)["alignment_bytes"] = float64(3)
				}
			}
		}},
		{"bulk_load_without_rate", "E_UNPRICED", func(l map[string]any) {
			for _, raw := range l["transfers"].([]any) {
				if raw.(map[string]any)["id"] == "pi_stems" {
					raw.(map[string]any)["rate_ref"] = "no_such_rate"
				}
			}
		}},
		{"tiering_freed_mismatch", "E_TIERING_REF", func(l map[string]any) {
			l["tiering"].(map[string]any)["report"].(map[string]any)["freed_bytes"] = float64(4258305)
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			l := v3FixtureObject(t)
			tc.mutate(l)
			data, _ := json.Marshal(l)
			r := CheckLayoutV3(data, 0)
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

// TestV3CLIPIRate covers the --pi-rate CLI plumbing: both "--pi-rate N" and
// "--pi-rate=N" forms price the streamed tier; malformed arguments exit 2
// with valid JSON and empty stderr before the file is read.
func TestV3CLIPIRate(t *testing.T) {
	for _, args := range [][]string{
		{"--pi-rate", "46000000"},
		{"--pi-rate=46000000"},
	} {
		t.Run(strings.Join(args, " "), func(t *testing.T) {
			var out, stderr bytes.Buffer
			full := append(append([]string{v3FixturePath}, args...), "--json")
			if code := runLayout(full, &out, &stderr); code != 0 || stderr.Len() != 0 {
				t.Fatalf("code=%d stderr=%s out=%s", code, stderr.String(), out.String())
			}
			var r LayoutV3Report
			if err := json.Unmarshal(out.Bytes(), &r); err != nil {
				t.Fatal(err)
			}
			if r.Streamed == nil || r.Streamed.EffectiveRate != 46e6 {
				t.Fatalf("effective rate not applied: %+v", r.Streamed)
			}
		})
	}
	for _, args := range [][]string{
		{"--pi-rate"},
		{"--pi-rate", "0"},
		{"--pi-rate", "abc"},
		{"--pi-rate", "10", "--pi-rate", "10"},
		{"--pi-rate=0", "--pi-rate=10"},
		{"--pi-rate", "10", "--tolerance", "0"},
	} {
		t.Run(strings.Join(args, " "), func(t *testing.T) {
			var out, stderr bytes.Buffer
			full := append(append([]string{v3FixturePath}, args...), "--json")
			if code := runLayout(full, &out, &stderr); code != 2 || !json.Valid(out.Bytes()) || stderr.Len() != 0 {
				t.Fatalf("bad args %v: code=%d stdout=%s stderr=%s", args, code, out.String(), stderr.String())
			}
		})
	}
}

// TestV3MeasuredHighWaterAndTolerance mirrors the v2 measured/tolerance
// behavior for v3: the predicted RDRAM high-water is compared against the
// measured byte count.
func TestV3MeasuredHighWaterAndTolerance(t *testing.T) {
	const predicted = int64(7362048)
	for _, delta := range []int64{0, -1, 1} {
		var out, stderr bytes.Buffer
		measured := predicted + delta
		code := runLayout([]string{v3FixturePath, "--measured", fmt.Sprint(measured), "--json"}, &out, &stderr)
		var r LayoutV3Report
		if err := json.Unmarshal(out.Bytes(), &r); err != nil {
			t.Fatal(err)
		}
		if r.AbsDelta == nil || *r.AbsDelta != absTest(delta) || r.Delta == nil || *r.Delta != -delta || (code == 0) != (delta == 0) {
			t.Fatalf("measurement code=%d report=%+v", code, r)
		}
	}
	var out, stderr bytes.Buffer
	if code := runLayout([]string{v3FixturePath, "--measured", fmt.Sprint(predicted - 1), "--tolerance", "1"}, &out, &stderr); code != 0 || !strings.Contains(out.String(), "absolute delta 1 B; tolerance 1 B") {
		t.Fatalf("text comparison: %d %s %s", code, out.String(), stderr.String())
	}
	var out2, stderr2 bytes.Buffer
	if code := runLayout([]string{v3FixturePath, "--measured", fmt.Sprint(predicted - 6), "--tolerance", "1"}, &out2, &stderr2); code != 1 {
		t.Fatalf("tolerance breach must fail: code=%d stderr=%s", code, stderr2.String())
	}
}

// TestPWD0Default: the stock bus rate is the shared PWD0 price, in the constants and in a layout without pi_rate.
func TestPWD0Default(t *testing.T) {
	data, err := os.ReadFile("../../codesign/pwd0.json")
	if err != nil {
		t.Fatal(err)
	}
	var price struct {
		Rate float64 `json:"rate_MBps"`
	}
	if err := json.Unmarshal(data, &price); err != nil {
		t.Fatal(err)
	}
	if price.Rate != pwd0MBps {
		t.Fatalf("pwd0MBps=%v, codesign/pwd0.json says %v", pwd0MBps, price.Rate)
	}
	for _, c := range Constants {
		if strings.HasPrefix(c.Name, "pi_") && strings.HasSuffix(c.Name, "_mbps") &&
			!strings.HasPrefix(c.Name, "pi_replay_") && c.Value < pwd0MBps {
			t.Fatalf("%s=%v is slower than PWD0", c.Name, c.Value)
		}
	}
	l := v3FixtureObject(t)
	delete(l, "pi_rate")
	layout, _ := json.Marshal(l)
	if r := CheckLayoutV3(layout, 0); r.Streamed == nil || r.Streamed.EffectiveRate != pwd0MBps*1e6 {
		t.Fatalf("default rate: %+v, errors %+v", r.Streamed, r.Errors)
	}
}
