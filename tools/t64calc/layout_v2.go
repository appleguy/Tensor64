package main

import (
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
)

type v2Lifetime struct {
	Kind   string   `json:"kind"`
	Phases []string `json:"phases"`
}
type v2Range struct {
	ID     string `json:"id"`
	Offset int64  `json:"offset_bytes"`
	Size   int64  `json:"size_bytes"`
	Source string `json:"source_ref"`
}
type v2Tier struct {
	ID        string    `json:"id"`
	Capacity  int64     `json:"capacity_bytes"`
	Alignment int64     `json:"alignment_bytes"`
	Source    string    `json:"source_ref"`
	Excluded  []v2Range `json:"excluded_ranges"`
}
type v2Region struct {
	ID        string     `json:"id"`
	Tier      string     `json:"tier"`
	Offset    int64      `json:"offset_bytes"`
	Size      int64      `json:"size_bytes"`
	Reserved  int64      `json:"reserved_bytes"`
	Alignment int64      `json:"alignment_bytes"`
	Role      string     `json:"role"`
	Lifetime  v2Lifetime `json:"lifetime"`
	Source    string     `json:"source_ref"`
	Bindings  []string   `json:"layout_binding_ids"`
}
type v2Binding struct {
	Kind   string `json:"kind"`
	Region string `json:"region_id"`
}
type v2Transfer struct {
	ID           string   `json:"id"`
	Engine       string   `json:"engine"`
	SourceRegion string   `json:"source_region"`
	Destination  string   `json:"destination_region"`
	Chunk        int64    `json:"chunk_bytes"`
	Bytes        int64    `json:"transfer_bytes"`
	Slots        int64    `json:"slot_count"`
	Stride       int64    `json:"slot_stride_bytes"`
	Phases       []string `json:"live_phases"`
	Completion   string   `json:"completion"`
	Cache        string   `json:"cache_protocol"`
	Source       string   `json:"source_ref"`
	Rate         string   `json:"rate_ref"`
}
type v2Command struct {
	ID      string   `json:"id"`
	Phases  []string `json:"live_phases"`
	IMEM    string   `json:"imem_region"`
	DMEM    []string `json:"dmem_regions"`
	Inputs  []string `json:"input_transfer_ids"`
	Outputs []string `json:"output_transfer_ids"`
}
type v2Window struct {
	ID       string `json:"id"`
	Backing  string `json:"backing_region"`
	Stage    string `json:"staging_region"`
	Transfer string `json:"transfer_id"`
	Purpose  string `json:"purpose"`
}
type v2Source struct {
	Class   string `json:"class"`
	Locator string `json:"locator"`
	Notes   string `json:"notes"`
}
type v2Audit struct {
	Phase  string     `json:"phase"`
	Report cacheAudit `json:"report"`
	Source string     `json:"source_ref"`
}
type cacheFunction struct {
	Address string `json:"addr"`
	Size    int64  `json:"size"`
	Why     string `json:"why"`
}
type cacheConflict struct {
	A     string `json:"a"`
	B     string `json:"b"`
	Lines int64  `json:"shared_lines"`
	Edge  bool   `json:"call_edge"`
}
type cacheAudit struct {
	Functions     map[string]cacheFunction `json:"functions"`
	Missing       []string                 `json:"missing_roots"`
	Count         int64                    `json:"hot_functions"`
	Bytes         int64                    `json:"hot_bytes"`
	Lines         int64                    `json:"distinct_lines"`
	Footprint     int64                    `json:"footprint_bytes"`
	Fraction      float64                  `json:"footprint_fraction"`
	ConflictLines int64                    `json:"lines_with_conflict"`
	Conflicts     []cacheConflict          `json:"conflicts"`
	Edges         []cacheConflict          `json:"call_edge_conflicts"`
	Indirect      json.RawMessage          `json:"unresolved_indirect_calls"`
}
type DeploymentLayoutV2 struct {
	Version  string              `json:"schema_version"`
	Coverage string              `json:"coverage"`
	Sources  map[string]v2Source `json:"sources"`
	Model    struct {
		Vocab   int64 `json:"vocab_size"`
		Rank    int64 `json:"head_rank"`
		Context int64 `json:"context_length"`
		Layers  int64 `json:"executed_layers"`
	} `json:"model"`
	Phases    []string       `json:"phases"`
	Tiers     []v2Tier       `json:"tiers"`
	Regions   []v2Region     `json:"regions"`
	Outputs   []v2Binding    `json:"outputs"`
	KV        *LayoutKVCache `json:"kv_cache"`
	KVRegions []v2Binding    `json:"kv_regions"`
	Transfers []v2Transfer   `json:"transfers"`
	Commands  []v2Command    `json:"rsp_commands"`
	Windows   []v2Window     `json:"stream_windows"`
	ICache    []v2Audit      `json:"icache"`
	DCache    struct {
		Source string `json:"source_ref"`
	} `json:"dcache"`
	Rate struct {
		ID             string  `json:"id"`
		BytesPerSecond float64 `json:"bytes_per_second"`
		Chunk          int64   `json:"measured_chunk_bytes"`
		Source         string  `json:"source_ref"`
	} `json:"pi_rate"`
	Policy struct {
		Limit  int64  `json:"limit_bytes"`
		Source string `json:"source_ref"`
	} `json:"rdram_policy"`
	Manifest *struct {
		Resources []struct {
			ID     string `json:"id"`
			Limits struct {
				Capacity  int64 `json:"capacity_bytes"`
				Alignment int64 `json:"alignment_bytes"`
			} `json:"constraints"`
		} `json:"resources"`
	} `json:"resource_manifest"`
	Overlay *struct {
		Bindings []struct {
			ID    string `json:"layout_id"`
			Range struct {
				Offset int64 `json:"offset"`
				Length int64 `json:"length"`
			} `json:"byte_range"`
		} `json:"bindings"`
	} `json:"layout_overlay"`
}

type TierLayoutReport struct {
	Tier               string   `json:"tier"`
	Capacity           int64    `json:"capacity_bytes"`
	HighWater          int64    `json:"high_water_bytes"`
	Extent             int64    `json:"extent_bytes"`
	PeakPhases         []string `json:"peak_phases"`
	PhysicalMargin     int64    `json:"physical_margin_bytes"`
	ExtentMargin       int64    `json:"extent_margin_bytes"`
	PolicyMargin       *int64   `json:"policy_margin_bytes,omitempty"`
	PolicyExtentMargin *int64   `json:"policy_extent_margin_bytes,omitempty"`
}
type CacheLayoutReport struct {
	Phase         string `json:"phase"`
	HotBytes      int64  `json:"unwrapped_hot_bytes"`
	Footprint     int64  `json:"wrapped_footprint_bytes"`
	ConflictLines int64  `json:"lines_with_conflict"`
	CallEdges     int    `json:"call_edge_conflicts"`
}
type TransferLayoutReport struct {
	ID               string   `json:"id"`
	ChunkSeconds     *float64 `json:"analytic_chunk_seconds,omitempty"`
	InMeasuredDomain bool     `json:"in_measured_chunk_domain"`
}
type LayoutV2Report struct {
	Version            string                 `json:"schema_version"`
	Valid              bool                   `json:"valid"`
	Verdict            string                 `json:"verdict"`
	Coverage           string                 `json:"coverage"`
	DeploymentVerified bool                   `json:"deployment_verified"`
	Tiers              []TierLayoutReport     `json:"tiers"`
	ICache             []CacheLayoutReport    `json:"icache"`
	Transfers          []TransferLayoutReport `json:"transfers"`
	Warnings           []string               `json:"warnings"`
	Errors             []LayoutIssue          `json:"errors"`
	Measured           *int64                 `json:"measured_high_water_bytes,omitempty"`
	Delta              *int64                 `json:"predicted_minus_measured_bytes,omitempty"`
	AbsDelta           *int64                 `json:"absolute_delta_bytes,omitempty"`
	Tolerance          *int64                 `json:"tolerance_bytes,omitempty"`
}

func CheckLayoutV2(data []byte) LayoutV2Report {
	report := LayoutV2Report{Version: "deployment-layout-v2", Verdict: "FAIL", Tiers: []TierLayoutReport{}, ICache: []CacheLayoutReport{}, Transfers: []TransferLayoutReport{}, Warnings: []string{}, Errors: []LayoutIssue{}}
	add := func(code, message string) { report.Errors = append(report.Errors, LayoutIssue{code, message}) }
	if err := validateV2Schema(data); err != nil {
		add("E_SCHEMA", err.Error())
		return report
	}
	var l DeploymentLayoutV2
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
	phases := stringSet(l.Phases)
	for _, p := range []string{"boot", "load", "prefill", "decode_embed", "decode_head", "decode_sample", "display", "idle"} {
		if !phases[p] {
			add("E_REFERENCE", "missing phase "+p)
		}
	}
	// Counting known layer phases avoids a loop controlled by an untrusted integer.
	var layers int64
	for _, p := range l.Phases {
		if strings.HasPrefix(p, "decode_layer_") {
			n, err := strconv.ParseInt(strings.TrimPrefix(p, "decode_layer_"), 10, 64)
			if err != nil || n >= l.Model.Layers || p != fmt.Sprintf("decode_layer_%d", n) {
				add("E_REFERENCE", "invalid unrolled layer phase "+p)
			}
			layers++
		}
	}
	if layers != l.Model.Layers {
		add("E_REFERENCE", "executed_layers does not match all unrolled layer phases")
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
	unique := func(ids map[string]bool, id, kind string) {
		if ids[id] {
			add("E_REFERENCE", "duplicate "+kind+" "+id)
		}
		ids[id] = true
	}
	tiers := map[string]v2Tier{}
	for _, t := range l.Tiers {
		if _, ok := tiers[t.ID]; ok {
			add("E_REFERENCE", "duplicate tier "+t.ID)
		}
		tiers[t.ID] = t
		source(t.Source)
		if !powerOfTwo(t.Alignment) {
			add("E_ALIGNMENT", "tier "+t.ID+" alignment is not a power of two")
		}
		ids := map[string]bool{}
		for _, r := range t.Excluded {
			unique(ids, r.ID, "excluded range")
			source(r.Source)
			end, ok := safeAdd(r.Offset, r.Size)
			if !ok || end > t.Capacity {
				add("E_TIER_BOUNDS", "excluded range outside "+t.ID)
			}
		}
	}
	for _, id := range []string{"rdram", "rsp_dmem", "rsp_imem", "cart_rom", "sd"} {
		if _, ok := tiers[id]; !ok {
			add("E_REFERENCE", "missing tier "+id)
		}
	}
	regions := map[string]v2Region{}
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
		for _, ex := range t.Excluded {
			exEnd, valid := safeAdd(ex.Offset, ex.Size)
			if ok && valid && r.Offset < exEnd && ex.Offset < end {
				add("E_TIER_BOUNDS", r.ID+" intersects excluded range "+ex.ID)
			}
		}
		if (r.Tier == "cart_rom" || r.Tier == "sd") && r.Lifetime.Kind != "static" {
			add("E_TIER_BOUNDS", r.ID+" storage must remain static")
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
						total = math.MaxInt64
						break
					}
					total = n
				}
			}
			if total > tr.HighWater {
				tr.HighWater = total
				tr.PeakPhases = []string{p}
			} else if total == tr.HighWater {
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
	source(l.Rate.Source)
	source(l.DCache.Source)
	if l.Sources[l.Rate.Source].Class != "PHYS" {
		add("E_REFERENCE", "pi_rate must reference PHYS evidence")
	}
	outputs, _ := outputBufferRequirements(l.Model.Vocab, l.Model.Rank)
	if outputs == nil {
		add("E_OUTPUT_SIZE", "output geometry overflows")
	}
	outputIDs := map[string]bool{}
	outputRegions := map[string]bool{}
	for _, o := range l.Outputs {
		unique(outputIDs, o.Kind, "output kind")
		unique(outputRegions, o.Region, "output allocation")
		r, ok := regions[o.Region]
		if !ok {
			add("E_REFERENCE", "unresolved output region "+o.Region)
			continue
		}
		for _, want := range outputs {
			if o.Kind != want.Region {
				continue
			}
			if r.Tier != "rdram" || r.Size < want.RequiredBytes || !covers(r.Lifetime, []string{"prefill", "decode_head", "decode_sample", "display"}) {
				add("E_OUTPUT_SIZE", fmt.Sprintf("%s requires %d usable RDRAM bytes covering all consumers", o.Kind, want.RequiredBytes))
			}
		}
	}
	for _, want := range outputs {
		if !outputIDs[want.Region] {
			add("E_REFERENCE", "missing output kind "+want.Region)
		}
	}
	checkV2KV(l, regions, add)
	transfers := map[string]v2Transfer{}
	for _, x := range l.Transfers {
		if _, ok := transfers[x.ID]; ok {
			add("E_REFERENCE", "duplicate transfer "+x.ID)
		}
		transfers[x.ID] = x
		checkPhases(x.Phases)
		source(x.Source)
		s, sok := regions[x.SourceRegion]
		d, dok := regions[x.Destination]
		if !sok || !dok {
			add("E_REFERENCE", "unresolved transfer endpoint "+x.ID)
			continue
		}
		align := int64(8)
		if x.Engine == "SD" {
			align = 512
		}
		validPath := (x.Engine == "PI" && s.Tier == "cart_rom" && d.Tier == "rdram") || (x.Engine == "SD" && s.Tier == "sd" && d.Tier == "rdram") || (x.Engine == "SP" && ((s.Tier == "rdram" && (d.Tier == "rsp_dmem" || d.Tier == "rsp_imem")) || (s.Tier == "rsp_dmem" && d.Tier == "rdram")))
		if !validPath {
			add("E_REFERENCE", "invalid engine tier path "+x.ID)
		}
		// SD logical offsets and lengths use sectors. RDRAM destinations obey
		// the declared buffer alignment and the 8-byte DMA address granularity.
		if s.Offset%align != 0 || d.Offset%8 != 0 || x.Chunk%align != 0 || x.Stride%align != 0 {
			add("E_ALIGNMENT", x.ID+" engine addresses/chunk/stride misaligned")
		}
		padded, ok := safeAlign(x.Bytes, align)
		slots, mok := safeMul(x.Slots-1, x.Stride)
		slotEnd, aok := safeAdd(slots, x.Chunk)
		if !ok || !mok || !aok || x.Chunk > x.Stride || slotEnd > d.Size || slotEnd > d.Reserved || padded > s.Reserved || x.Bytes > s.Size || ((x.Engine == "PI" || x.Engine == "SD") && x.Bytes != s.Size) || (x.Engine == "SP" && (x.Chunk > s.Size || x.Chunk > s.Reserved)) {
			add("E_DMA_SLOT", x.ID+" padded transfer or rotating slot exceeds usable/reserved storage")
		}
		if !covers(s.Lifetime, x.Phases) || !covers(d.Lifetime, x.Phases) || x.Completion != "complete_before_consume_or_reuse" || strings.TrimSpace(x.Cache) == "" {
			add("E_DMA_LIFETIME", x.ID+" source/destination ownership does not cover completion and reuse")
		}
		xr := TransferLayoutReport{ID: x.ID}
		if x.Rate != "" {
			if x.Rate != l.Rate.ID || x.Engine != "PI" {
				add("E_REFERENCE", x.ID+" invalid PI rate reference")
			} else {
				seconds := float64(x.Chunk) / l.Rate.BytesPerSecond
				xr.ChunkSeconds = &seconds
				xr.InMeasuredDomain = x.Chunk == l.Rate.Chunk
				if !xr.InMeasuredDomain {
					report.Warnings = append(report.Warnings, x.ID+": rate extrapolates beyond measured chunk size")
				}
			}
		}
		report.Transfers = append(report.Transfers, xr)
	}
	commands := map[string]bool{}
	for _, c := range l.Commands {
		unique(commands, c.ID, "command")
		checkPhases(c.Phases)
		im, ok := regions[c.IMEM]
		if !ok || im.Tier != "rsp_imem" {
			add("E_REFERENCE", c.ID+" invalid IMEM region")
		} else if !covers(im.Lifetime, c.Phases) {
			add("E_DMA_LIFETIME", c.ID+" IMEM reservation ends before command drains")
		}
		dmem := stringSet(c.DMEM)
		for _, id := range c.DMEM {
			r, ok := regions[id]
			if !ok || r.Tier != "rsp_dmem" {
				add("E_REFERENCE", c.ID+" invalid DMEM region "+id)
			} else if !covers(r.Lifetime, c.Phases) {
				add("E_DMA_LIFETIME", c.ID+" DMEM reservation ends before command drains")
			}
		}
		for _, r := range l.Regions {
			if r.Tier == "rsp_dmem" && lifetimesOverlap(r.Lifetime, v2Lifetime{Kind: "phases", Phases: c.Phases}) && !dmem[r.ID] {
				add("E_REFERENCE", c.ID+" omits concurrent DMEM allocation "+r.ID)
			}
		}
		upload := false
		for side, ids := range [][]string{c.Inputs, c.Outputs} {
			for _, id := range ids {
				x, ok := transfers[id]
				if !ok {
					add("E_REFERENCE", c.ID+" missing command transfer "+id)
					continue
				}
				if x.Engine != "SP" {
					add("E_REFERENCE", c.ID+" command transfer must use SP")
				}
				if !subset(c.Phases, x.Phases) {
					add("E_DMA_LIFETIME", c.ID+" transfer phases do not cover command")
				}
				endpoint := x.Destination
				if side == 1 {
					endpoint = x.SourceRegion
				}
				if side == 0 && endpoint == c.IMEM {
					upload = true
				} else if !dmem[endpoint] {
					add("E_REFERENCE", c.ID+" transfer endpoint absent from DMEM ledger")
				}
			}
		}
		if !upload || len(c.Inputs) == 0 || len(c.Outputs) == 0 {
			add("E_DMA_LIFETIME", c.ID+" requires microcode upload, inputs and outputs")
		}
	}
	for _, r := range l.Regions {
		if r.Tier == "rsp_imem" {
			used := false
			for _, c := range l.Commands {
				if c.IMEM == r.ID {
					used = true
				}
			}
			if !used {
				add("E_REFERENCE", r.ID+" IMEM overlay has no command/upload")
			}
		}
	}
	windows := map[string]bool{}
	for _, w := range l.Windows {
		unique(windows, w.ID, "stream window")
		x, ok := transfers[w.Transfer]
		if !ok || x.SourceRegion != w.Backing || x.Destination != w.Stage {
			add("E_REFERENCE", w.ID+" backing/stage/transfer disagree")
		}
		if _, ok := regions[w.Backing]; !ok {
			add("E_REFERENCE", w.ID+" backing missing")
		}
		if r, ok := regions[w.Stage]; !ok || r.Tier != "rdram" {
			add("E_REFERENCE", w.ID+" staging must be RDRAM")
		}
	}
	seenAudit := map[string]bool{}
	for _, a := range l.ICache {
		unique(seenAudit, a.Phase, "icache phase")
		checkPhases([]string{a.Phase})
		source(a.Source)
		report.ICache = append(report.ICache, checkCacheAudit(a, add))
	}
	for _, p := range l.Phases {
		if strings.HasPrefix(p, "decode_") && !seenAudit[p] {
			add("E_ICACHE_REPORT", "missing hot-set report for "+p)
		}
	}
	checkV2Coverage(l, regions, tiers, add)
	if l.Coverage == "accounting_fixture" {
		report.Warnings = append(report.Warnings, "Accounting consistency only; normalized placements and opaque historical remainder do not verify deployment.")
	}
	report.Valid = len(report.Errors) == 0
	if report.Valid {
		report.Verdict = "PASS"
	}
	return report
}

func powerOfTwo(n int64) bool { return n > 0 && n&(n-1) == 0 }
func stringSet(a []string) map[string]bool {
	m := map[string]bool{}
	for _, v := range a {
		m[v] = true
	}
	return m
}
func subset(a, b []string) bool {
	set := stringSet(b)
	for _, v := range a {
		if !set[v] {
			return false
		}
	}
	return true
}
func liveIn(l v2Lifetime, p string) bool   { return l.Kind == "static" || stringSet(l.Phases)[p] }
func covers(l v2Lifetime, p []string) bool { return l.Kind == "static" || subset(p, l.Phases) }
func lifetimesOverlap(a, b v2Lifetime) bool {
	if a.Kind == "static" || b.Kind == "static" {
		return true
	}
	for _, p := range a.Phases {
		if liveIn(b, p) {
			return true
		}
	}
	return false
}

func checkV2KV(l DeploymentLayoutV2, regions map[string]v2Region, add func(string, string)) {
	if l.KV == nil {
		return
	}
	k := *l.KV
	// Reuse the existing geometry/overflow checks without equating stored layers
	// to executed visits: parameter sharing is a separate source-bound assertion.
	model := LayoutModel{NGroups: 1, NPhysicalLayers: k.Layers, Loops: 1, KVShareLoops: true, NKVHeads: k.Heads, HeadDim: k.HeadDim, MaxSeqLen: l.Model.Context}
	v1regions := map[string]LayoutRegion{}
	seen := map[string]bool{}
	names := map[string]string{"committed": "kv_committed", "staged": "journal_stage", "undo": "journal_undo"}
	for _, b := range l.KVRegions {
		if seen[b.Kind] {
			add("E_REFERENCE", "duplicate KV binding "+b.Kind)
		}
		seen[b.Kind] = true
		r, ok := regions[b.Region]
		if !ok {
			add("E_REFERENCE", "missing KV region "+b.Region)
			continue
		}
		if r.Tier != "rdram" || (b.Kind == "committed" && r.Lifetime.Kind != "static") {
			add("E_KV_CACHE", "committed KV must persist in RDRAM")
		}
		v1regions[names[b.Kind]] = LayoutRegion{SizeBytes: r.Size}
	}
	if k.Layers > l.Model.Layers {
		add("E_KV_CACHE", "stored KV layers exceed executed visits")
	}
	checkKVCache(DeploymentLayoutV1{Model: model, ContextLength: l.Model.Context, KVCache: k}, v1regions, func(_, message string) { add("E_KV_CACHE", message) })
}

func checkV2Coverage(l DeploymentLayoutV2, regions map[string]v2Region, tiers map[string]v2Tier, add func(string, string)) {
	bindings := map[string]bool{}
	if l.Overlay != nil {
		for _, b := range l.Overlay.Bindings {
			if bindings[b.ID] {
				add("E_REFERENCE", "duplicate layout binding "+b.ID)
			}
			bindings[b.ID] = true
		}
	}
	for _, r := range l.Regions {
		for _, id := range r.Bindings {
			if !bindings[id] {
				add("E_REFERENCE", r.ID+" missing layout binding "+id)
			}
		}
	}
	if l.Manifest != nil {
		resources := map[string]bool{}
		for _, r := range l.Manifest.Resources {
			if resources[r.ID] {
				add("E_REFERENCE", "duplicate manifest resource "+r.ID)
			}
			resources[r.ID] = true
			if t, ok := tiers[r.ID]; ok {
				if r.Limits.Capacity != t.Capacity || r.Limits.Alignment != t.Alignment {
					add("E_COVERAGE", "manifest capacity/alignment disagree for "+r.ID)
				}
			}
		}
		for _, id := range []string{"rdram", "rsp_dmem", "rsp_imem", "cart_rom", "sd"} {
			if !resources[id] {
				add("E_REFERENCE", "tier missing from manifest resources: "+id)
			}
		}
	}
	if l.Coverage != "source_bound" {
		return
	}
	if l.Manifest == nil || l.Overlay == nil || l.KV == nil {
		add("E_COVERAGE", "source_bound requires manifest, layout overlay and KV inventory")
	}
	// The current schema has no machine-verifiable ELF/asset/lifetime evidence
	// attachments or sharing-policy contract. Do not accept prose as that proof.
	add("E_COVERAGE", "source_bound runtime lifetimes, parameter sharing, ELF allocations and per-tier assets cannot be verified from this contract alone")
	for _, r := range l.Regions {
		if strings.Contains(r.Role, "unitemized") || strings.Contains(l.Sources[r.Source].Locator, "synthetic://") {
			add("E_COVERAGE", r.ID+" has opaque/synthetic allocation evidence")
		}
	}
}

func checkCacheAudit(a v2Audit, add func(string, string)) CacheLayoutReport {
	r := a.Report
	names := make([]string, 0, len(r.Functions))
	for n := range r.Functions {
		names = append(names, n)
	}
	sort.Strings(names)
	type lineSpan struct{ start, end uint64 }
	spans := []lineSpan{}
	indexes := map[uint64]int{}
	funcs := map[string]map[uint64]bool{}
	var bytesTotal int64
	for _, n := range names {
		f := r.Functions[n]
		addr, err := strconv.ParseUint(strings.TrimPrefix(f.Address, "0x"), 16, 64)
		if err != nil || f.Size < 1 || uint64(f.Size) > math.MaxUint64-addr {
			add("E_ICACHE_REPORT", a.Phase+" invalid function span "+n)
			continue
		}
		end := addr + uint64(f.Size)
		lines := (end-1)/32 - addr/32 + 1
		spans = append(spans, lineSpan{addr / 32, (end-1)/32 + 1})
		set := map[uint64]bool{}
		// A wrapped index set needs at most 512 entries, even for large spans.
		for line := addr / 32; line-addr/32 < min(lines, 512); line++ {
			set[line&511] = true
		}
		funcs[n] = set
		for line := range set {
			indexes[line]++
		}
		sum, ok := safeAdd(bytesTotal, f.Size)
		if !ok {
			add("E_ICACHE_REPORT", a.Phase+" hot-byte sum overflows")
		} else {
			bytesTotal = sum
		}
	}
	sort.Slice(spans, func(i, j int) bool { return spans[i].start < spans[j].start })
	var totalLines, lastEnd uint64
	for _, span := range spans {
		start := max(span.start, lastEnd)
		if span.end > start {
			totalLines += span.end - start
		}
		lastEnd = max(lastEnd, span.end)
	}
	if totalLines > 512 {
		add("E_ICACHE_HOTSET", a.Phase+" unwrapped hot set exceeds 16384 B")
	}
	hotBytes := int64(math.MaxInt64)
	if totalLines <= math.MaxInt64/32 {
		hotBytes = int64(totalLines) * 32
	} else {
		add("E_ICACHE_REPORT", a.Phase+" line-rounded hot-byte count overflows")
	}
	conflictLines := int64(0)
	for _, count := range indexes {
		if count > 1 {
			conflictLines++
		}
	}
	wantPairs := map[string]int64{}
	for i, n := range names {
		for _, m := range names[i+1:] {
			var shared int64
			for idx := range funcs[n] {
				if funcs[m][idx] {
					shared++
				}
			}
			if shared > 0 {
				wantPairs[n+"\x00"+m] = shared
			}
		}
	}
	seen := map[string]bool{}
	edgeKeys := map[string]bool{}
	for _, c := range r.Conflicts {
		x, y := c.A, c.B
		if x > y {
			x, y = y, x
		}
		key := x + "\x00" + y
		if seen[key] || wantPairs[key] != c.Lines {
			add("E_ICACHE_REPORT", a.Phase+" inconsistent conflict pair")
		}
		seen[key] = true
		if c.Edge {
			edgeKeys[key] = true
		}
	}
	if len(seen) != len(wantPairs) {
		add("E_ICACHE_REPORT", a.Phase+" incomplete conflict pairs")
	}
	edges := map[string]bool{}
	for _, c := range r.Edges {
		x, y := c.A, c.B
		if x > y {
			x, y = y, x
		}
		key := x + "\x00" + y
		if edges[key] || !c.Edge || !edgeKeys[key] || wantPairs[key] != c.Lines {
			add("E_ICACHE_REPORT", a.Phase+" inconsistent call-edge conflict")
		}
		edges[key] = true
	}
	if len(edges) != len(edgeKeys) {
		add("E_ICACHE_REPORT", a.Phase+" incomplete call-edge conflicts")
	}
	footprint := int64(len(indexes)) * 32
	fraction := math.Round(float64(footprint)/16384*1000) / 1000
	if r.Count != int64(len(names)) || r.Bytes != bytesTotal || r.Lines != int64(len(indexes)) || r.Footprint != footprint || math.Abs(r.Fraction-fraction) > 1e-9 || r.ConflictLines != conflictLines || len(r.Missing) > 0 || (len(r.Indirect) > 0 && string(r.Indirect) != "[]" && string(r.Indirect) != "null" && string(r.Indirect) != "0") {
		add("E_ICACHE_REPORT", a.Phase+" inconsistent audit summary, missing roots or unresolved indirect calls")
	}
	return CacheLayoutReport{Phase: a.Phase, HotBytes: hotBytes, Footprint: footprint, ConflictLines: conflictLines, CallEdges: len(edges)}
}
