// Analyze validated physical paging A/B captures without operating hardware.
// Positive deltas mean paged is slower; positive savings mean paged is faster.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

const countPerMS = 46875.0
const rspPerMS = 62500.0 // nominal RCP clock, not calibrated by the startup probe
var fields = []string{"wall_count", "prep_count", "kernel_dpc", "compute_dpc", "load_wait_count", "load_enqueue_count", "load_observed_count"}

type sample map[string]uint64
type arm struct {
	Passed   bool     `json:"passed"`
	Evidence string   `json:"evidence"`
	Variant  string   `json:"variant"`
	Dataset  string   `json:"dataset"`
	Source   string   `json:"source_sha"`
	ROMSHA   string   `json:"rom_sha256"`
	RawPath  string   `json:"raw_log_path"`
	RawSHA   string   `json:"raw_log_sha256"`
	Samples  []sample `json:"samples"`
}
type receipt struct {
	Schema   string `json:"schema"`
	Passed   bool   `json:"passed"`
	Baseline arm    `json:"baseline"`
	Paged    arm    `json:"paged"`
}
type source struct {
	Path string `json:"path"`
	SHA  string `json:"sha256"`
}
type conditional struct {
	Calls int                `json:"calls"`
	Delta map[string]float64 `json:"mean_paged_minus_generic"`
}
type fixture struct {
	ID          uint64             `json:"fixture"`
	Rows        uint64             `json:"rows"`
	Cols        uint64             `json:"cols"`
	Calls       int                `json:"calls"`
	Reloads     int                `json:"reloads"`
	Baseline    map[string]uint64  `json:"baseline_totals"`
	Paged       map[string]uint64  `json:"paged_totals"`
	Delta       map[string]float64 `json:"mean_paged_minus_generic"`
	Percent     float64            `json:"wall_delta_percent"`
	CPUResidual float64            `json:"nominal_non_kernel_non_prep_delta_count"`
	Hit         conditional        `json:"hit"`
	Miss        conditional        `json:"miss"`
}
type tax struct {
	Mode     string  `json:"mode"`
	Count    float64 `json:"count_ticks"`
	Min      float64 `json:"fixture_min"`
	Max      float64 `json:"fixture_max"`
	Fixtures int     `json:"mixed_fixtures"`
}
type command struct {
	Matrix int    `json:"matrix"`
	Rows   int    `json:"rows"`
	Cols   int    `json:"cols"`
	Mode   string `json:"mode"`
}
type estimate struct {
	Capture struct {
		Order []command `json:"command_order"`
	} `json:"capture"`
}
type asset struct {
	Bytes int `json:"bytes"`
}

// Manifest has no dim/head_rank scalar fields. Pin its architecture fingerprint
// and packed asset sizes rather than silently assuming those hidden dimensions.
const championArchitecture = "e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92"
const championEngram = "1024x512 fused K/V INT4 (K = Q6[0..511], V = Q6[512..1023])"

type trained struct {
	Groups       int    `json:"groups"`
	Layers       int    `json:"layers_per_group"`
	Loops        int    `json:"loops_per_group"`
	Passes       int    `json:"passes_per_step"`
	Shared       int    `json:"moe_shared"`
	Expert       int    `json:"moe_expert"`
	TopK         int    `json:"moe_top_k"`
	Vocab        int    `json:"vocab_size"`
	Router       *bool  `json:"moe_router_gemv"`
	Context      int    `json:"context_tokens"`
	Engram       string `json:"engram"`
	EngramLayout struct {
		GEMV string `json:"gemv"`
	} `json:"engram_layout"`
	Assets  map[string]asset `json:"asset_layout"`
	Runtime struct {
		Synthetic  *bool  `json:"synthetic"`
		Layout     string `json:"gemv_layout"`
		FFN        bool   `json:"ffn_expert_overlap"`
		Head       string `json:"head"`
		Attention  bool   `json:"attention_pipeline"`
		RouterOnly bool   `json:"trained_router_only"`
		Export     struct {
			Architecture string `json:"architecture_sha256"`
		} `json:"trained_export"`
	} `json:"g3_runtime"`
}
type scheduleRow struct {
	Matrix  int    `json:"matrix"`
	Name    string `json:"name"`
	Rows    int    `json:"rows"`
	Cols    int    `json:"cols"`
	Calls   int    `json:"calls"`
	Reloads int    `json:"conditional_paged_loads"`
	Fixture int    `json:"fixture"`
}
type exposure struct {
	Fraction float64 `json:"kernel_critical_path_fraction"`
	Saving   float64 `json:"net_saving_ms_if_load_tax_fully_exposed"`
}
type projection struct {
	Evidence              string             `json:"evidence"`
	MatchedCalls          int                `json:"exact_shape_matched_calls"`
	DirectWallSaving      float64            `json:"fixture_mix_wall_saving_ms"`
	KernelSaving          float64            `json:"matched_kernel_service_saving_ms"`
	HitKernelSaving       float64            `json:"matched_hit_kernel_service_saving_ms"`
	AdjustedHarnessSaving float64            `json:"reload_adjusted_harness_saving_ms_matched_calls"`
	EngramSaving          float64            `json:"extrapolated_engram_kernel_saving_ms"`
	HeadScalar            int                `json:"head_removed_scalar_instructions"`
	HeadSensitivity       []float64          `json:"head_saving_ms_for_0_half_1_exposed_cycles"`
	ExtraLoads            int                `json:"incremental_loads_vs_attention_invalidated_generic"`
	ExtraLoadsByMode      map[string]int     `json:"incremental_loads_by_mode"`
	ExtraTax              float64            `json:"incremental_load_tax_ms"`
	PortableSaving        float64            `json:"conditional_kernel_service_net_saving_ms"`
	Sensitivity           []float64          `json:"conditional_service_sensitivity_ms"`
	Scope                 string             `json:"scope"`
	KernelByRole          map[string]float64 `json:"gross_kernel_service_saving_by_role_ms"`
	GrossService          float64            `json:"gross_kernel_service_saving_ms"`
	BreakEvenExposure     float64            `json:"break_even_kernel_critical_path_fraction"`
	Exposure              []exposure         `json:"critical_path_scenarios"`
}
type run struct {
	Receipt        source            `json:"receipt"`
	GenericROM     string            `json:"generic_rom_sha256"`
	PagedROM       string            `json:"paged_rom_sha256"`
	BaselineRaw    source            `json:"baseline_raw"`
	PagedRaw       source            `json:"paged_raw"`
	Calls          int               `json:"calls"`
	Reloads        int               `json:"reloads"`
	BaselineTotals map[string]uint64 `json:"baseline_totals"`
	PagedTotals    map[string]uint64 `json:"paged_totals"`
	WallSaving     float64           `json:"measured_wall_saving_ms"`
	Fixtures       []fixture         `json:"fixtures"`
	Taxes          []tax             `json:"conditional_reload_tax"`
	Projection     projection        `json:"projection"`
}
type report struct {
	Schema       string        `json:"schema"`
	Sign         string        `json:"sign_convention"`
	Inputs       []source      `json:"inputs"`
	Schedule     []scheduleRow `json:"trained_schedule"`
	Commands     int           `json:"commands_per_token"`
	PagedLoads   int           `json:"conditional_paged_loads"`
	GenericLoads int           `json:"conditional_generic_loads"`
	Runs         []run         `json:"runs"`
	Notes        []string      `json:"limitations"`
}

func readJSON(p string, out any) (source, error) {
	b, e := os.ReadFile(p)
	if e != nil {
		return source{}, e
	}
	s := sha256.Sum256(b)
	if e = json.Unmarshal(b, out); e != nil {
		return source{}, e
	}
	a, e := filepath.Abs(p)
	return source{a, hex.EncodeToString(s[:])}, e
}
func verifyFile(p, want string) (source, error) {
	b, e := os.ReadFile(p)
	if e != nil {
		return source{}, e
	}
	h := sha256.Sum256(b)
	got := hex.EncodeToString(h[:])
	if got != want {
		return source{}, fmt.Errorf("raw capture hash mismatch: %s", p)
	}
	return source{p, got}, nil
}
func validate(r receipt) error {
	if r.Schema != "tensor64-rsp-g3-paging-ab-v1" || !r.Passed || !r.Baseline.Passed || !r.Paged.Passed {
		return errors.New("a passing joint validator receipt is required")
	}
	a, b := r.Baseline, r.Paged
	if a.Dataset != "077212bf" || a.Source != "e0df57c9" {
		return errors.New("receipt is outside the pinned turn3 fixture/source domain")
	}
	if !strings.HasPrefix(a.Evidence, "MEASURED-PHYS") || !strings.HasPrefix(b.Evidence, "MEASURED-PHYS") {
		return errors.New("physical evidence required; Ares timing is not calibrated")
	}
	if a.Variant != "generic" || b.Variant != "paged" || a.Dataset != b.Dataset || a.Source != b.Source || len(a.Samples) < 1000 || len(a.Samples) != len(b.Samples) {
		return errors.New("arm identity/count mismatch")
	}
	for i, x := range a.Samples {
		y := b.Samples[i]
		for _, k := range []string{"index", "fixture", "rows", "cols", "input_crc", "expected_crc", "output_crc", "groups_seen"} {
			if x[k] != y[k] {
				return fmt.Errorf("paired identity mismatch %d/%s", i, k)
			}
		}
		if x["index"] != uint64(i) || x["rows"] == 0 || x["cols"] == 0 || y["reload"] > 1 {
			return fmt.Errorf("invalid sample %d", i)
		}
		for _, s := range []sample{x, y} {
			if s["timing_valid"] != 1 || s["errors"] != 0 || s["guard_errors"] != 0 || s["output_crc"] != s["expected_crc"] {
				return fmt.Errorf("invalid exactness/timing sample %d", i)
			}
		}
	}
	return nil
}
func sums() map[string]uint64 {
	r := map[string]uint64{}
	for _, k := range fields {
		r[k] = 0
	}
	return r
}
func deltas() map[string]float64 {
	r := map[string]float64{}
	for _, k := range fields {
		r[k] = 0
	}
	return r
}
func addTotals(dst map[string]uint64, s sample) {
	for _, k := range fields {
		dst[k] += s[k]
	}
}
func addDelta(dst map[string]float64, a, b sample) {
	for _, k := range fields {
		dst[k] += float64(b[k]) - float64(a[k])
	}
}
func normalize(dst map[string]float64, n int) {
	if n > 0 {
		for _, k := range fields {
			dst[k] /= float64(n)
		}
	}
}
func analyze(r receipt) ([]fixture, []tax, error) {
	if e := validate(r); e != nil {
		return nil, nil, e
	}
	fm := map[uint64]*fixture{}
	for i, a := range r.Baseline.Samples {
		b := r.Paged.Samples[i]
		id := a["fixture"]
		f := fm[id]
		if f == nil {
			f = &fixture{ID: id, Rows: a["rows"], Cols: a["cols"], Baseline: sums(), Paged: sums(), Delta: deltas(), Hit: conditional{Delta: deltas()}, Miss: conditional{Delta: deltas()}}
			fm[id] = f
		}
		if f.Rows != a["rows"] || f.Cols != a["cols"] {
			return nil, nil, errors.New("fixture changes shape")
		}
		f.Calls++
		f.Reloads += int(b["reload"])
		addTotals(f.Baseline, a)
		addTotals(f.Paged, b)
		addDelta(f.Delta, a, b)
		c := &f.Hit
		if b["reload"] != 0 {
			c = &f.Miss
		}
		c.Calls++
		addDelta(c.Delta, a, b)
	}
	fs := []fixture{}
	for _, f := range fm {
		normalize(f.Delta, f.Calls)
		normalize(f.Hit.Delta, f.Hit.Calls)
		normalize(f.Miss.Delta, f.Miss.Calls)
		f.Percent = (float64(f.Paged["wall_count"])/float64(f.Baseline["wall_count"]) - 1) * 100
		f.CPUResidual = f.Delta["wall_count"] - f.Delta["prep_count"] - f.Delta["kernel_dpc"]*countPerMS/rspPerMS
		fs = append(fs, *f)
	}
	sort.Slice(fs, func(i, j int) bool { return fs[i].ID < fs[j].ID })
	ts := []tax{}
	for _, mode := range []string{"cached", "wide", "all"} {
		t := tax{Mode: mode}
		totalWeight := 0.0
		for _, f := range fs {
			// Exclude fixture0's single cold startup miss; there is no steady comparison.
			if f.ID == 0 || f.Hit.Calls == 0 || f.Miss.Calls == 0 || mode == "cached" && f.Cols > 512 || mode == "wide" && f.Cols <= 512 {
				continue
			}
			d := f.Miss.Delta["wall_count"] - f.Hit.Delta["wall_count"]
			w := float64(f.Hit.Calls*f.Miss.Calls) / float64(f.Calls)
			t.Count += d * w
			totalWeight += w
			if t.Fixtures == 0 || d < t.Min {
				t.Min = d
			}
			if t.Fixtures == 0 || d > t.Max {
				t.Max = d
			}
			t.Fixtures++
		}
		if totalWeight == 0 {
			return nil, nil, fmt.Errorf("reload tax not identified for %s", mode)
		}
		t.Count /= totalWeight
		ts = append(ts, t)
	}
	return fs, ts, nil
}

func schedule(t trained, order []command) ([]scheduleRow, int, int, error) {
	if t.Runtime.Synthetic == nil || *t.Runtime.Synthetic || t.Router == nil || *t.Router ||
		t.Runtime.Export.Architecture != championArchitecture || !t.Runtime.Attention || !t.Runtime.RouterOnly ||
		t.Context != 256 || t.Engram != "real" || t.EngramLayout.GEMV != championEngram ||
		t.Runtime.Head != "z3_head.bin" || t.Assets["z3_head.bin"].Bytes != 1089792 || t.Assets["engram_kv_fused.bin"].Bytes != 264192 ||
		t.Runtime.Layout != "paired-centered-v1" || !t.Runtime.FFN || t.TopK != 1 ||
		t.Groups != 5 || t.Layers != 2 || t.Loops != 2 || t.Groups*t.Layers*t.Loops != t.Passes || t.Shared != 704 || t.Expert != 640 || t.Vocab != 16384 {
		return nil, 0, 0, errors.New("trained manifest is outside the verified champion schedule")
	}
	names := []string{"WQ", "WK", "WV", "WO", "shared_gate", "shared_up", "shared_down", "expert_gate", "expert_up", "expert_down", "head_a", "head_b", "Engram_KV"}
	rows := []int{512, 128, 128, 512, t.Shared, t.Shared, 512, t.Expert, t.Expert, 512, 128, t.Vocab, 1024}
	cols := []int{512, 512, 512, 512, 512, 512, t.Shared, 512, 512, t.Expert, 512, 128, 512}
	counts := []int{t.Passes, t.Groups * t.Layers, t.Groups * t.Layers, t.Passes, t.Passes, t.Passes, t.Passes, t.Passes, t.Passes, t.Passes, 1, 1, 1}
	fixtures := []int{3, 2, 2, 3, 4, 4, 5, 6, 6, 7, 2, -1, -1}
	out := make([]scheduleRow, len(names))
	total := 0
	for i, n := range names {
		out[i] = scheduleRow{i, n, rows[i], cols[i], counts[i], 0, fixtures[i]}
		total += counts[i]
	}
	if len(order) != total {
		return nil, 0, 0, errors.New("captured schedule command count disagrees with trained geometry")
	}
	seen := make([]int, len(out))
	previous := order[len(order)-1].Mode
	ploads, gloads := 0, 0
	for _, c := range order {
		if c.Matrix < 0 || c.Matrix >= len(out) || c.Rows != rows[c.Matrix] || c.Cols != cols[c.Matrix] {
			return nil, 0, 0, errors.New("captured command does not match trained matrix shape")
		}
		mode := "cached"
		if c.Cols > 512 {
			mode = "wide"
		}
		if c.Mode != mode {
			return nil, 0, 0, errors.New("captured mode does not match shape")
		}
		seen[c.Matrix]++
		if c.Matrix == 3 {
			previous = ""
			gloads++
		} // attention displaces GEMV before every WO
		if previous != mode {
			out[c.Matrix].Reloads++
			ploads++
		}
		previous = mode
	}
	for i, n := range seen {
		if n != counts[i] {
			return nil, 0, 0, errors.New("captured matrix counts disagree with trained source")
		}
	}
	return out, ploads, gloads, nil
}
func project(fs []fixture, ts []tax, sch []scheduleRow, ploads, gloads int) (projection, error) {
	p := projection{Evidence: "SIM using MEASURED-PHYS paired fixture deltas; nominal RSP frequency", ExtraLoads: ploads - gloads, Scope: "Kernel-service equivalent for an assumed retained-resident production adapter; not measured trained-token wall saving. It assumes the measured hit-kernel deltas transfer, useful CPU preparation hides DMA, the common setup tax transfers, and all affected kernel service is on the critical path. CPU/harness hit savings are excluded from the central estimate."}
	p.KernelByRole = map[string]float64{}
	// All generic attention reloads return to cached WO. Assign their common
	// adapter tax to the cached stratum; this transfer assumption stays explicit.
	p.ExtraLoadsByMode = map[string]int{"cached": -gloads, "wide": 0}
	for _, r := range sch {
		mode := "cached"
		if r.Cols > 512 {
			mode = "wide"
		}
		p.ExtraLoadsByMode[mode] += r.Reloads
	}
	if p.ExtraLoadsByMode["cached"] < 0 || p.ExtraLoadsByMode["wide"] < 0 || p.ExtraLoadsByMode["cached"]+p.ExtraLoadsByMode["wide"] != p.ExtraLoads {
		return p, errors.New("incremental mode counts disagree with schedule")
	}
	fm := map[int]fixture{}
	for _, f := range fs {
		fm[int(f.ID)] = f
	}
	tm := map[string]tax{}
	for _, t := range ts {
		tm[t.Mode] = t
	}
	for _, r := range sch {
		if r.Fixture < 0 {
			continue
		}
		f, ok := fm[r.Fixture]
		if !ok || int(f.Rows) != r.Rows || int(f.Cols) != r.Cols || f.Hit.Calls == 0 {
			return p, errors.New("missing matched shape or hit stratum")
		}
		p.MatchedCalls += r.Calls
		p.DirectWallSaving -= float64(r.Calls) * f.Delta["wall_count"] / countPerMS
		// Average service remains a diagnostic. Central service uses hits because
		// the full hit-to-miss wall tax below already includes miss kernel effects.
		p.KernelSaving -= float64(r.Calls) * f.Delta["kernel_dpc"] / rspPerMS
		service := -float64(r.Calls) * f.Hit.Delta["kernel_dpc"] / rspPerMS
		p.HitKernelSaving += service
		role := "attention_projections"
		if r.Matrix >= 4 && r.Matrix <= 6 {
			role = "shared_ffn"
		}
		if r.Matrix >= 7 && r.Matrix <= 9 {
			role = "expert_ffn"
		}
		if r.Matrix == 10 {
			role = "head_a"
		}
		p.KernelByRole[role] += service
		mode := "cached"
		if r.Cols > 512 {
			mode = "wide"
		}
		p.AdjustedHarnessSaving -= (float64(r.Calls)*f.Hit.Delta["wall_count"] + float64(r.Reloads)*tm[mode].Count) / countPerMS
	}
	// Missing Engram shape: same K=512, row-chunk scaling from the largest measured cached shape.
	f, ok := fm[4]
	if !ok || f.Hit.Calls == 0 {
		return p, errors.New("missing Engram hit surrogate")
	}
	p.EngramSaving = -f.Hit.Delta["kernel_dpc"] * (1024.0 / float64(f.Rows)) / rspPerMS
	// Head B is never row-scale extrapolated from fixture1's CPU-dominated wall delta.
	// Source-manifest branch elision:4/command +4/32-row chunk +1/K64 group.
	p.HeadScalar = 4 + 4*(16384/32) + (16384/32)*(128/64)
	for _, cycles := range []float64{0, 0.5, 1} {
		p.HeadSensitivity = append(p.HeadSensitivity, float64(p.HeadScalar)*cycles/rspPerMS)
	}
	taxLow, taxHigh := 0.0, 0.0
	for _, mode := range []string{"cached", "wide"} {
		n := float64(p.ExtraLoadsByMode[mode])
		p.ExtraTax += n * tm[mode].Count / countPerMS
		taxLow += n * tm[mode].Min / countPerMS
		taxHigh += n * tm[mode].Max / countPerMS
	}
	p.KernelByRole["engram_row_scaled_SIM"] = p.EngramSaving
	p.KernelByRole["head_b_instruction_SIM"] = p.HeadSensitivity[1]
	p.GrossService = p.HitKernelSaving + p.EngramSaving + p.HeadSensitivity[1]
	if p.GrossService > 0 {
		p.BreakEvenExposure = p.ExtraTax / p.GrossService
	}
	for _, fraction := range []float64{0, 0.25, 0.5, 1} {
		p.Exposure = append(p.Exposure, exposure{fraction, fraction*p.GrossService - p.ExtraTax})
	}
	p.PortableSaving = p.GrossService - p.ExtraTax
	p.Sensitivity = []float64{p.HitKernelSaving + p.EngramSaving + p.HeadSensitivity[0] - taxHigh, p.HitKernelSaving + p.EngramSaving + p.HeadSensitivity[2] - taxLow}
	return p, nil
}

type paths []string

func (p *paths) String() string     { return strings.Join(*p, ",") }
func (p *paths) Set(s string) error { *p = append(*p, s); return nil }
func build(receipts []string, manifest, prior string) (report, error) {
	out := report{Schema: "tensor64-rsp-g3-paging-physical-analysis-v1", Sign: "mean_paged_minus_generic >0 is slower; *_saving_ms >0 is faster"}
	var t trained
	src, e := readJSON(manifest, &t)
	if e != nil {
		return out, e
	}
	out.Inputs = append(out.Inputs, src)
	var est estimate
	src, e = readJSON(prior, &est)
	if e != nil {
		return out, e
	}
	out.Inputs = append(out.Inputs, src)
	out.Schedule, out.PagedLoads, out.GenericLoads, e = schedule(t, est.Capture.Order)
	if e != nil {
		return out, e
	}
	for _, s := range out.Schedule {
		out.Commands += s.Calls
	}
	for _, p := range receipts {
		var r receipt
		src, e := readJSON(p, &r)
		if e != nil {
			return out, e
		}
		fs, ts, e := analyze(r)
		if e != nil {
			return out, fmt.Errorf("%s: %w", p, e)
		}
		a, e := verifyFile(r.Baseline.RawPath, r.Baseline.RawSHA)
		if e != nil {
			return out, e
		}
		b, e := verifyFile(r.Paged.RawPath, r.Paged.RawSHA)
		if e != nil {
			return out, e
		}
		pr, e := project(fs, ts, out.Schedule, out.PagedLoads, out.GenericLoads)
		if e != nil {
			return out, e
		}
		rr := run{Receipt: src, GenericROM: r.Baseline.ROMSHA, PagedROM: r.Paged.ROMSHA, BaselineRaw: a, PagedRaw: b, Calls: len(r.Baseline.Samples), BaselineTotals: sums(), PagedTotals: sums(), Fixtures: fs, Taxes: ts, Projection: pr}
		for _, s := range r.Baseline.Samples {
			addTotals(rr.BaselineTotals, s)
		}
		for _, s := range r.Paged.Samples {
			addTotals(rr.PagedTotals, s)
			rr.Reloads += int(s["reload"])
		}
		rr.WallSaving = (float64(rr.BaselineTotals["wall_count"]) - float64(rr.PagedTotals["wall_count"])) / countPerMS
		out.Runs = append(out.Runs, rr)
	}
	out.Notes = []string{
		"MEASURED-PHYS statements apply to the isolated same-unroll generic/paged fixture pair, not the trained ROM. The analyzer requires passing validator receipts and byte-identical raw logs.",
		"Reload-conditional deltas pair the same call index between arms. Reload status is not randomized within shape: order, cache and history can confound the fixed-effect tax; fixture extrema are sensitivity inputs, not confidence intervals.",
		"Counter differences use CPU Count 46.875 MHz. DPC service conversions use nominal 62.5 MHz; startup CLOCK is explicitly uncalibrated and is not used to fit clocks. The nominal residual is diagnostic only.",
		"load_observed_count encloses useful CPU prep before the completion poll; it is an upper bound on DMA duration, not a measured completion edge. Preserve raw v1 observations; validator receipts carry canonical endpoint differences.",
		"Zero load_wait says DMA completed before the post-prep poll in this harness. It does not remove issue/fence/cache/interference tax or establish overlap with production PI/DMEM traffic.",
		"Production counts are checked against the trained manifest. Conditional order reuses the source-validated synthetic capture in the earlier SIM estimate; Engram's exact trained retirement position is not measured. Each attention phase invalidates GEMV before WO. Common attention traffic cancels only under the stated shared-adapter assumption.",
		"Direct 181-call fixture weighting preserves the artificial fixture reload mixture and is not the production estimate. Reload-adjusted harness weighting covers 181 calls, keeps observed CPU-placement benefits, and excludes generic attention reload cost; it is a diagnostic, not a porting promise.",
		"Central service uses hit-only kernel deltas and excludes the CPU/harness hit benefit, so subtracting full hit-to-miss wall tax does not also retain its miss-kernel component in the service baseline. Engram scales hit-kernel row chunks from fixture4 (10 hits per run). Head assumes 0.5 exposed cycles per removed scalar instruction. Incremental tax is 20 cached and 20 wide loads at their respective within-fixture mean miss taxes. The 20 generic reloads after attention are assumed to share the cached tax; that transfer was not measured by this pair.",
		"Two production shapes were not measured: Engram 1024x512 and head 16384x128. Head sensitivity 0..1 exposed cycle per scalar elision is an explicit SIM assumption, not a measured bound. The displayed sensitivity varies this assumption and observed mixed-fixture reload taxes; it does not bound runtime integration risk.",
		"The full trained-token wall gain is unidentified: PI overlap, CPU work and queue barriers may hide saved RSP service. Exposure scenarios use saving=f*gross_kernel_service-incremental_tax, with all tax exposed; they are assumptions, not fitted exposure fractions. No absolute trained-ROM ms/token or <=750ms outcome is inferred.",
		"Kernel roles split the source-derived demand only. Q/K/V/WO being available in RDRAM does not establish critical-path exposure: next-layer PI can overlap them too. No resident-role-only critical-path assumption is promoted.",
		"Do not change Tick's transport default from this A/B. v4 rsp_load_code wrapper, running loader and raw asynchronous MMIO cover different intervals. The earlier estimator's positive net_saving means a win; its halted +0.057978 and v4 -0.058592 predictions have opposite signs to a latency delta.",
	}
	return out, nil
}
func main() {
	var ps paths
	flag.Var(&ps, "receipt", "passing physical joint receipt; repeat per run")
	m := flag.String("trained-manifest", "", "trained champion build manifest")
	s := flag.String("schedule-estimate", "", "source-validated turn3 SIM estimate with command order")
	flag.Parse()
	if len(ps) == 0 || *m == "" || *s == "" {
		fmt.Fprintln(os.Stderr, "require --receipt, --trained-manifest and --schedule-estimate")
		os.Exit(2)
	}
	out, e := build(ps, *m, *s)
	if e != nil {
		fmt.Fprintln(os.Stderr, e)
		os.Exit(1)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if e = enc.Encode(out); e != nil {
		fmt.Fprintln(os.Stderr, e)
		os.Exit(1)
	}
}
