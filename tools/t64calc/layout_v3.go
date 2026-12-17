package main

import (
	"encoding/json"
	"fmt"
	"io"
	"sort"
	"strconv"
	"strings"
)

// Layout v3 (deployment-layout-v3) builds on the v2 accounting and adds the
// tiering residency model of integrated-20261214/sdtier spec section 5:
// a per-region residency descriptor, a declared load_rates table with
// evidence classes, per-phase load budgets, a freed-vs-free tier report and
// the PI-rate streamed-tier cost model. The USB logger stays off (no usb
// tier exists in the schema).

type v3Residency struct {
	Class          string `json:"class"`
	LoadPhase      string `json:"load_phase"`
	OverlayGroup   string `json:"overlay_group"`
	SlotRegionID   string `json:"slot_region_id"`
	BackingTier    string `json:"backing_tier"`
	LoadBytes      int64  `json:"load_bytes"`
	LoadsPerPrompt int64  `json:"loads_per_prompt"`
	LoadsPerToken  int64  `json:"loads_per_token"`
	Overlap        string `json:"overlap"`
}
type v3Region struct {
	ID        string     `json:"id"`
	Tier      string     `json:"tier"`
	Offset    int64      `json:"offset_bytes"`
	Size      int64      `json:"size_bytes"`
	Reserved  int64      `json:"reserved_bytes"`
	Alignment int64      `json:"alignment_bytes"`
	Role      string     `json:"role"`
	Lifetime  v2Lifetime `json:"lifetime"`
	Residency v3Residency
	Source    string `json:"source_ref"`
}
type v3Tier struct {
	ID        string `json:"id"`
	Capacity  int64  `json:"capacity_bytes"`
	Alignment int64  `json:"alignment_bytes"`
	Source    string `json:"source_ref"`
}
type v3Transfer struct {
	ID           string   `json:"id"`
	Engine       string   `json:"engine"`
	SourceRegion string   `json:"source_region"`
	Destination  string   `json:"destination_region"`
	Chunk        int64    `json:"chunk_bytes"`
	Bytes        int64    `json:"transfer_bytes"`
	Rate         string   `json:"rate_ref"`
	Phases       []string `json:"live_phases"`
	Source       string   `json:"source_ref"`
}
type v3Rate struct {
	ID     string  `json:"id"`
	Engine string  `json:"engine"`
	Rate   float64 `json:"bytes_per_second"`
	Chunk  int64   `json:"measured_chunk_bytes"`
	Source string  `json:"source_ref"`
}
type v3Budget struct {
	Phase     string `json:"phase"`
	Requests  int64  `json:"requests"`
	Bytes     int64  `json:"bytes"`
	TimeNS    int64  `json:"time_ns"`
	ExposedNS int64  `json:"exposed_time_ns"`
	Overlap   string `json:"overlap"`
	Rate      string `json:"rate_ref"`
	Source    string `json:"source_ref"`
}
type v3PIRate struct {
	Rate         float64 `json:"bytes_per_second"`
	ReportPoints []struct {
		MBPS   float64 `json:"mbps"`
		Label  string  `json:"label"`
		Source string  `json:"source_ref"`
	} `json:"report_points"`
	Source string `json:"source_ref"`
}
type v3Tiering struct {
	Report struct {
		FreedBytes int64 `json:"freed_bytes"`
		FreeBytes  int64 `json:"free_bytes"`
	} `json:"report"`
}
type DeploymentLayoutV3 struct {
	Version     string              `json:"schema_version"`
	Label       string              `json:"label"`
	Coverage    string              `json:"coverage"`
	Limitations []string            `json:"limitations"`
	Sources     map[string]v2Source `json:"sources"`
	Model       struct {
		Vocab   int64 `json:"vocab_size"`
		Rank    int64 `json:"head_rank"`
		Context int64 `json:"context_length"`
	} `json:"model"`
	Phases    []string     `json:"phases"`
	Tiers     []v3Tier     `json:"tiers"`
	Regions   []v3Region   `json:"regions"`
	Transfers []v3Transfer `json:"transfers"`
	Rates     []v3Rate     `json:"load_rates"`
	Budgets   []v3Budget   `json:"load_budgets"`
	Streamed  int64        `json:"streamed_bytes_per_token"`
	PIRate    *v3PIRate    `json:"pi_rate"`
	Policy    struct {
		Limit  int64  `json:"limit_bytes"`
		Source string `json:"source_ref"`
	} `json:"rdram_policy"`
	Tiering *v3Tiering `json:"tiering"`
}

// StreamedCostPoint is one PI rate point with its streamed ms/token.
type StreamedCostPoint struct {
	MBPS   float64 `json:"mbps"`
	Label  string  `json:"label,omitempty"`
	Ms     float64 `json:"ms_per_token"`
	Source string  `json:"source_ref,omitempty"`
}

// StreamedCost is the streamed-tier ms/token at the schema report points and
// at the effective PI rate (CLI --pi-rate override or the schema default).
type StreamedCost struct {
	BytesPerToken int64               `json:"bytes_per_token"`
	EffectiveRate float64             `json:"effective_rate_bps"`
	ReportPoints  []StreamedCostPoint `json:"report_points"`
	Effective     StreamedCostPoint   `json:"effective"`
}

// TieringReport is the freed-vs-free summary (schema scalars).
type TieringReport struct {
	FreedBytes int64 `json:"freed_bytes"`
	FreeBytes  int64 `json:"free_bytes"`
}

// LayoutV3Report is the v3 mechanical-check report.
type LayoutV3Report struct {
	Version   string             `json:"schema_version"`
	Valid     bool               `json:"valid"`
	Verdict   string             `json:"verdict"`
	Coverage  string             `json:"coverage"`
	Label     string             `json:"label"`
	Tiers     []TierLayoutReport `json:"tiers"`
	Streamed  *StreamedCost      `json:"streamed_cost,omitempty"`
	Tiering   *TieringReport     `json:"tiering_report,omitempty"`
	Warnings  []string           `json:"warnings"`
	Errors    []LayoutIssue      `json:"errors"`
	Measured  *int64             `json:"measured_high_water_bytes,omitempty"`
	Delta     *int64             `json:"predicted_minus_measured_bytes,omitempty"`
	AbsDelta  *int64             `json:"absolute_delta_bytes,omitempty"`
	Tolerance *int64             `json:"tolerance_bytes,omitempty"`
}

// defaultPIRateBps is the streamed-tier PI rate default: 23,000,000 B/s
// (measured PWD3 cadence ~22.9 MB/s; N1-INPUTS conflict X2 labels 23 MB/s an
// optimistic analytic assumption).
const defaultPIRateBps = 23000000.0

// streamedMs is bytes / (rate B/s) * 1000.
func streamedMs(bytes int64, rate float64) float64 {
	return float64(bytes) / rate * 1000
}

func CheckLayoutV3(data []byte, piRateOverride float64) LayoutV3Report {
	report := LayoutV3Report{Version: "deployment-layout-v3", Verdict: "FAIL", Tiers: []TierLayoutReport{}, Warnings: []string{}, Errors: []LayoutIssue{}}
	add := func(code, message string) { report.Errors = append(report.Errors, LayoutIssue{code, message}) }
	if err := validateV3Schema(data); err != nil {
		add("E_SCHEMA", err.Error())
		return report
	}
	var l DeploymentLayoutV3
	if err := json.Unmarshal(data, &l); err != nil {
		add("E_SCHEMA", err.Error())
		return report
	}
	for i := range l.Regions {
		r := &l.Regions[i]
		if r.Tier == "rdram" {
			for _, base := range []int64{0x80000000, 0xa0000000} {
				if r.Offset >= base && r.Offset < base+8388608 {
					r.Offset -= base
					break
				}
			}
		}
	}
	report.Coverage = l.Coverage
	report.Label = l.Label
	phases := stringSet(l.Phases)
	for _, p := range []string{"boot", "load", "prefill", "decode_token", "display", "idle"} {
		if !phases[p] {
			add("E_REFERENCE", "missing phase "+p)
		}
	}
	// Layer phases are validated canonically; v3 has no executed_layers to
	// compare a count against.
	for _, p := range l.Phases {
		if rest, ok := strings.CutPrefix(p, "decode_layer_"); ok {
			n, err := strconv.ParseInt(rest, 10, 64)
			if err != nil || n < 0 || p != fmt.Sprintf("decode_layer_%d", n) {
				add("E_REFERENCE", "invalid unrolled layer phase "+p)
			}
		}
	}
	source := func(id string) {
		if _, ok := l.Sources[id]; !ok {
			add("E_REFERENCE", "unresolved source "+id)
		}
	}
	checkPhases := func(ps []string) {
		for _, p := range ps {
			if !phases[p] {
				add("E_REFERENCE", "unresolved phase "+p)
			}
		}
	}
	tiers := map[string]v3Tier{}
	for i, t := range l.Tiers {
		if _, ok := tiers[t.ID]; ok {
			add("E_REFERENCE", "duplicate tier "+t.ID)
		}
		tiers[t.ID] = t
		source(t.Source)
		if !powerOfTwo(t.Alignment) || t.Alignment != 512 {
			add("E_ALIGNMENT", "tier "+t.ID+" alignment must be 512 (SD sector granularity)")
		}
		if t.ID == "rdram" && i != 0 {
			add("E_REFERENCE", "rdram tier must be first (Tiers[0]) for measured comparisons")
		}
	}
	for _, id := range []string{"rdram", "rsp_dmem", "rsp_imem", "cart_rom", "sd"} {
		if _, ok := tiers[id]; !ok {
			add("E_REFERENCE", "missing tier "+id)
		}
	}
	rates := map[string]v3Rate{}
	for _, rate := range l.Rates {
		if _, ok := rates[rate.ID]; ok {
			add("E_REFERENCE", "duplicate load rate "+rate.ID)
		}
		rates[rate.ID] = rate
		source(rate.Source)
		if _, ok := l.Sources[rate.Source]; !ok {
			add("E_LOAD_RATE", "load rate "+rate.ID+" has no resolvable source")
		} else if l.Sources[rate.Source].Class == "" {
			add("E_LOAD_RATE", "load rate "+rate.ID+" source carries no evidence class")
		}
	}
	regions := map[string]v3Region{}
	neverResident := map[string]bool{}
	var nonResidentBytes int64
	for _, r := range l.Regions {
		if _, ok := regions[r.ID]; ok {
			add("E_REFERENCE", "duplicate region "+r.ID)
		}
		regions[r.ID] = r
		source(r.Source)
		checkPhases(r.Lifetime.Phases)
		t, ok := tiers[r.Tier]
		if !ok {
			add("E_REFERENCE", "unresolved tier "+r.Tier)
			continue
		}
		if r.Size > r.Reserved {
			add("E_RESERVATION", r.ID+" usable size exceeds reservation")
		}
		if !powerOfTwo(r.Alignment) || r.Offset%r.Alignment != 0 || t.Alignment < 1 || r.Offset%t.Alignment != 0 {
			add("E_ALIGNMENT", r.ID+" region/tier alignment violated")
		}
		end, ok := safeAdd(r.Offset, r.Reserved)
		if !ok || end > t.Capacity {
			add("E_TIER_BOUNDS", r.ID+" reserved end exceeds "+r.Tier)
		}
		if (r.Tier == "cart_rom" || r.Tier == "sd") && r.Lifetime.Kind != "static" {
			add("E_TIER_BOUNDS", r.ID+" storage must remain static")
		}
		// Residency descriptor rules (sdtier spec section 5).
		switch r.Residency.Class {
		case "resident":
			if r.Residency.LoadPhase == "never" {
				add("E_NEVER_RESIDENT", r.ID+" resident region cannot have load_phase never")
			}
		case "streamed":
			if r.Residency.LoadPhase == "" || r.Residency.LoadPhase == "never" {
				add("E_NEVER_RESIDENT", r.ID+" streamed region needs a load phase other than never")
			}
			if r.Residency.BackingTier == "" {
				add("E_TIERING_REF", r.ID+" streamed region must declare backing_tier")
			}
		case "overlay":
			if r.Residency.LoadPhase == "" || r.Residency.LoadPhase == "never" {
				add("E_NEVER_RESIDENT", r.ID+" overlay region needs a load phase other than never")
			}
			if r.Residency.SlotRegionID == "" {
				add("E_OVERLAY_SLOT", r.ID+" overlay must declare slot_region_id")
			}
			if r.Residency.BackingTier == "" {
				add("E_OVERLAY_SLOT", r.ID+" overlay must declare backing_tier")
			}
		case "backing":
			if r.Residency.LoadPhase != "never" {
				add("E_NEVER_RESIDENT", r.ID+" backing region must have load_phase never")
			}
		default:
			add("E_SCHEMA", r.ID+" unknown residency class")
		}
		if r.Residency.Class != "resident" {
			n, ok := safeAdd(nonResidentBytes, r.Size)
			if !ok {
				add("E_TIERING_REF", "non-resident byte sum overflows")
				nonResidentBytes = -1
			} else {
				nonResidentBytes = n
			}
		}
		if r.Residency.LoadPhase == "never" {
			neverResident[r.ID] = true
		}
	}
	// Streamed regions need a transfer from their declared backing tier.
	for _, r := range l.Regions {
		if r.Residency.Class != "streamed" || r.Residency.BackingTier == "" {
			continue
		}
		found := false
		for _, x := range l.Transfers {
			if x.Destination != r.ID {
				continue
			}
			if s, ok := regions[x.SourceRegion]; ok && s.Tier == r.Residency.BackingTier {
				found = true
				break
			}
		}
		if !found {
			add("E_TIERING_REF", r.ID+" streamed region has no transfer from its backing tier "+r.Residency.BackingTier)
		}
	}
	// Overlay slot rules: the slot is an RDRAM region, the overlay fits it,
	// overlays sharing a slot have disjoint lifetimes, and an overlay is only
	// live in phases its transfer actually loads it.
	slotUsers := map[string][]v3Region{}
	for _, r := range l.Regions {
		if r.Residency.Class != "overlay" {
			continue
		}
		slot := r.Residency.SlotRegionID
		if slot == "" {
			continue
		}
		slotUsers[slot] = append(slotUsers[slot], r)
		s, ok := regions[slot]
		if !ok || s.Tier != "rdram" {
			add("E_OVERLAY_SLOT", r.ID+" overlay slot "+slot+" is not an RDRAM region")
			continue
		}
		if r.Size > s.Reserved {
			add("E_OVERLAY_SLOT", r.ID+" overlay exceeds its slot reservation")
		}
		if r.Residency.BackingTier != "" {
			backed := false
			for _, x := range l.Transfers {
				if x.Destination == slot {
					if src, ok := regions[x.SourceRegion]; ok && src.Tier == r.Residency.BackingTier {
						backed = true
						break
					}
				}
			}
			if !backed {
				add("E_OVERLAY_SLOT", r.ID+" overlay has no transfer from its backing tier "+r.Residency.BackingTier)
			}
		}
		loaded := map[string]bool{}
		for _, x := range l.Transfers {
			if x.Destination == slot {
				for _, p := range x.Phases {
					loaded[p] = true
				}
			}
		}
		if !subset(r.Lifetime.Phases, keysOf(loaded)) {
			add("E_OVERLAY_SLOT", r.ID+" overlay is live in a phase it is not loaded")
		}
	}
	for slot, users := range slotUsers {
		for i, a := range users {
			for _, b := range users[i+1:] {
				if lifetimesOverlap(a.Lifetime, b.Lifetime) {
					add("E_OVERLAY_SLOT", "overlays "+a.ID+" and "+b.ID+" share slot "+slot+" with overlapping lifetimes")
				}
			}
		}
	}
	for i, a := range l.Regions {
		for _, b := range l.Regions[i+1:] {
			ae, aok := safeAdd(a.Offset, a.Reserved)
			be, bok := safeAdd(b.Offset, b.Reserved)
			if aok && bok && a.Tier == b.Tier && a.Offset < be && b.Offset < ae && lifetimesOverlap(a.Lifetime, b.Lifetime) {
				add("E_LIVE_OVERLAP", a.ID+" overlaps "+b.ID+" while reserved")
			}
		}
	}
	for _, id := range []string{"rdram", "rsp_dmem", "rsp_imem", "cart_rom", "sd"} {
		t, ok := tiers[id]
		if !ok {
			continue
		}
		tr := TierLayoutReport{Tier: id, Capacity: t.Capacity, PeakPhases: []string{}}
		for _, p := range l.Phases {
			var total int64
			for _, r := range l.Regions {
				if r.Tier != id {
					continue
				}
				end, ok := safeAdd(r.Offset, r.Reserved)
				if ok && end > tr.Extent {
					tr.Extent = end
				}
				if liveIn(r.Lifetime, p) {
					n, ok := safeAdd(total, r.Reserved)
					if !ok {
						add("E_RESERVATION", "live-byte sum overflows in "+id)
						total = -1
						break
					}
					total = n
				}
			}
			if total > tr.HighWater {
				tr.HighWater = total
				tr.PeakPhases = []string{p}
			} else if total == tr.HighWater && total > 0 {
				tr.PeakPhases = append(tr.PeakPhases, p)
			}
		}
		tr.PhysicalMargin = t.Capacity - tr.HighWater
		tr.ExtentMargin = t.Capacity - tr.Extent
		if tr.HighWater > t.Capacity {
			add("E_TIER_BOUNDS", id+" concurrent reservations exceed capacity")
		}
		if id == "rdram" {
			margin, extentMargin := l.Policy.Limit-tr.HighWater, l.Policy.Limit-tr.Extent
			tr.PolicyMargin = &margin
			tr.PolicyExtentMargin = &extentMargin
			if margin < 0 || extentMargin < 0 {
				add("E_RDRAM_POLICY", fmt.Sprintf("RDRAM peak %d B / extent %d B exceed policy %d B", tr.HighWater, tr.Extent, l.Policy.Limit))
			}
		}
		report.Tiers = append(report.Tiers, tr)
	}
	source(l.Policy.Source)
	transferIDs := map[string]bool{}
	for _, x := range l.Transfers {
		if _, ok := transferIDs[x.ID]; ok {
			add("E_REFERENCE", "duplicate transfer "+x.ID)
		}
		transferIDs[x.ID] = true
		checkPhases(x.Phases)
		source(x.Source)
		s, sok := regions[x.SourceRegion]
		d, dok := regions[x.Destination]
		if !sok || !dok {
			add("E_REFERENCE", "unresolved transfer endpoint "+x.ID)
			continue
		}
		if neverResident[d.ID] {
			add("E_NEVER_RESIDENT", x.ID+" delivers to never-resident region "+d.ID)
		}
		align := int64(8)
		if x.Engine == "SD" {
			align = 512
		}
		validPath := (x.Engine == "PI" && s.Tier == "cart_rom" && d.Tier == "rdram") || (x.Engine == "SD" && s.Tier == "sd" && d.Tier == "rdram") || (x.Engine == "SP" && ((s.Tier == "rdram" && (d.Tier == "rsp_dmem" || d.Tier == "rsp_imem")) || (s.Tier == "rsp_dmem" && d.Tier == "rdram")))
		if !validPath {
			add("E_REFERENCE", "invalid engine tier path "+x.ID)
		}
		if s.Offset%align != 0 || d.Offset%8 != 0 || x.Chunk%align != 0 {
			add("E_ALIGNMENT", x.ID+" engine addresses/chunk misaligned")
		}
		if x.Chunk > s.Size || x.Bytes > s.Size || x.Bytes > d.Reserved {
			add("E_DMA_SLOT", x.ID+" transfer exceeds usable/reserved storage")
		}
		if !covers(s.Lifetime, x.Phases) || !covers(d.Lifetime, x.Phases) {
			add("E_DMA_LIFETIME", x.ID+" source/destination ownership does not cover the live phases")
		}
		rate, known := rates[x.Rate]
		if !known {
			if x.Engine == "PI" || x.Engine == "SD" {
				add("E_UNPRICED", x.ID+" bulk transfer has no applicable rate (unpriced, never assumed zero)")
			} else {
				add("E_REFERENCE", x.ID+" unresolvable rate reference")
			}
			continue
		}
		if x.Engine != rate.Engine {
			add("E_LOAD_RATE", x.ID+" engine "+x.Engine+" does not match rate engine "+rate.Engine)
			continue
		}
		// SP moves no PI/SD bytes: its rate reference resolves but prices
		// nothing. PI/SD bulk transfers are priced from the byte rate.
		if x.Engine != "SP" && x.Chunk != rate.Chunk {
			report.Warnings = append(report.Warnings, x.ID+": rate extrapolates beyond measured chunk size")
		}
	}
	for _, b := range l.Budgets {
		checkPhases([]string{b.Phase})
		if b.Rate != "" {
			if _, ok := rates[b.Rate]; !ok {
				add("E_REFERENCE", "load budget "+b.Phase+" has unresolvable rate reference "+b.Rate)
			}
		}
		if b.Bytes > 0 && b.TimeNS == 0 {
			report.Warnings = append(report.Warnings, "load budget "+b.Phase+" declares bytes without time (unpriced)")
		}
	}
	if l.Tiering != nil {
		if l.Tiering.Report.FreedBytes != nonResidentBytes {
			add("E_TIERING_REF", fmt.Sprintf("tiering freed_bytes %d does not match the %d B of non-resident regions", l.Tiering.Report.FreedBytes, nonResidentBytes))
		}
		if len(report.Tiers) > 0 {
			free := l.Policy.Limit - report.Tiers[0].HighWater
			if l.Tiering.Report.FreeBytes != free {
				add("E_TIERING_REF", fmt.Sprintf("tiering free_bytes %d does not match the %d B of RDRAM headroom", l.Tiering.Report.FreeBytes, free))
			}
		}
		report.Tiering = &TieringReport{FreedBytes: l.Tiering.Report.FreedBytes, FreeBytes: l.Tiering.Report.FreeBytes}
	}
	// Streamed-tier ms/token from the PI rate: schema report points plus the
	// effective rate (CLI --pi-rate override or the schema default).
	effective := defaultPIRateBps
	if l.PIRate != nil && l.PIRate.Rate > 0 {
		effective = l.PIRate.Rate
	}
	if piRateOverride > 0 {
		effective = piRateOverride
	}
	cost := StreamedCost{BytesPerToken: l.Streamed, EffectiveRate: effective, ReportPoints: []StreamedCostPoint{}, Effective: StreamedCostPoint{MBPS: effective / 1e6, Ms: streamedMs(l.Streamed, effective)}}
	if l.PIRate != nil {
		for _, p := range l.PIRate.ReportPoints {
			source(p.Source)
			cost.ReportPoints = append(cost.ReportPoints, StreamedCostPoint{MBPS: p.MBPS, Label: p.Label, Ms: streamedMs(l.Streamed, p.MBPS*1e6), Source: p.Source})
		}
	}
	report.Streamed = &cost
	if l.Coverage == "accounting_fixture" {
		report.Warnings = append(report.Warnings, "Accounting consistency only; tiering and residency declarations do not verify deployment.")
	}
	report.Valid = len(report.Errors) == 0
	if report.Valid {
		report.Verdict = "PASS"
	}
	return report
}

func keysOf(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// runLayoutV3 validates a deployment-layout-v3 fixture and prints the report.
// piRate is the optional --pi-rate override in bytes/s (0 = use the fixture's
// pi_rate or the 23,000,000 default). measured/tolerance mirror runLayoutV2:
// the predicted RDRAM high-water (Tiers[0]) is compared against the measured
// byte count.
func runLayoutV3(data []byte, piRate float64, measured *int64, tolerance int64, jsonOutput bool, stdout, stderr io.Writer) int {
	r := CheckLayoutV3(data, piRate)
	if measured != nil && len(r.Tiers) > 0 {
		predicted := r.Tiers[0].HighWater
		delta := predicted - *measured
		abs := delta
		if abs < 0 {
			abs = -abs
		}
		r.Measured = measured
		r.Delta = &delta
		r.AbsDelta = &abs
		r.Tolerance = &tolerance
		if abs > tolerance {
			r.Valid = false
			r.Verdict = "FAIL"
			r.Errors = append(r.Errors, LayoutIssue{"E_MEASUREMENT_DELTA", fmt.Sprintf("absolute high-water delta %d B exceeds tolerance %d B", abs, tolerance)})
		}
	}
	if jsonOutput {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(r); err != nil {
			fmt.Fprintln(stderr, err)
			return 1
		}
	} else {
		fmt.Fprintf(stdout, "%s %s coverage=%s\n", r.Version, r.Verdict, r.Coverage)
		for _, t := range r.Tiers {
			fmt.Fprintf(stdout, "%s: high-water %d B; extent %d B; physical margin %d B; peak phases %v\n", t.Tier, t.HighWater, t.Extent, t.PhysicalMargin, t.PeakPhases)
			if t.PolicyMargin != nil {
				fmt.Fprintf(stdout, "RDRAM policy margin %d B; extent margin %d B\n", *t.PolicyMargin, *t.PolicyExtentMargin)
			}
		}
		if r.Streamed != nil {
			fmt.Fprintf(stdout, "streamed bytes/token %d\n", r.Streamed.BytesPerToken)
			for _, p := range r.Streamed.ReportPoints {
				if p.Label != "" {
					fmt.Fprintf(stdout, "  streamed cost @ %.1f MB/s (%s): %.3f ms/token\n", p.MBPS, p.Label, p.Ms)
				} else {
					fmt.Fprintf(stdout, "  streamed cost @ %.1f MB/s: %.3f ms/token\n", p.MBPS, p.Ms)
				}
			}
			fmt.Fprintf(stdout, "  effective rate %.0f B/s: %.3f ms/token\n", r.Streamed.EffectiveRate, r.Streamed.Effective.Ms)
		}
		if r.Tiering != nil {
			fmt.Fprintf(stdout, "tiering: freed %d B; free %d B\n", r.Tiering.FreedBytes, r.Tiering.FreeBytes)
		}
		if r.Measured != nil {
			fmt.Fprintf(stdout, "predicted %d B; measured %d B (%.2f MiB); delta %+d B; absolute delta %d B; tolerance %d B\n", r.Tiers[0].HighWater, *r.Measured, float64(*r.Measured)/1048576, *r.Delta, *r.AbsDelta, *r.Tolerance)
		}
		for _, w := range r.Warnings {
			fmt.Fprintln(stdout, "warning:", w)
		}
		for _, e := range r.Errors {
			fmt.Fprintf(stdout, "%s: %s\n", e.Code, e.Message)
		}
	}
	if !r.Valid {
		return 1
	}
	return 0
}
