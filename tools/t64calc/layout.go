package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

const (
	layoutVersion       = "deployment-layout-v1"
	rdramAlignment      = int64(64)
	romAlignment        = int64(64)
	romDMAAlignment     = int64(8)
	romLimitBytes       = int64(66977792)
	usbWindowStartBytes = int64(58720256)
	usbWindowEndBytes   = int64(59768832)
)

var (
	layoutIDPattern       = regexp.MustCompile(`^[a-z][a-z0-9_]{0,47}$`)
	segmentIDPattern      = regexp.MustCompile(`^[a-z][a-z0-9_]{0,47}_[0-9]+$`)
	sha256Pattern         = regexp.MustCompile(`^[0-9a-f]{64}$`)
	expectedLivePhases    = []string{"fetch", "compute", "engram", "head", "commit", "abort"}
	expectedAddressRule   = "source=rom.base_address+segment.offset_bytes+i*chunk_bytes; destination=rdram.base_address+region.offset_bytes+(i%buffer_count)*buffer_stride_bytes"
	expectedTailRule      = "last chunk includes zero padding; consume only segment.size_bytes"
	expectedCacheProtocol = "writeback_invalidate_destination_before_read; wait_complete; invalidate_before_cpu_read"
)

// DeploymentLayoutV1 is the v1 object emitted by scripts/emit_deployment_layout_v1.py.
// Model deliberately accepts additional properties because the published schema does.
type DeploymentLayoutV1 struct {
	SchemaVersion    string        `json:"schema_version"`
	EvidenceClass    string        `json:"evidence_class"`
	DataStatus       string        `json:"data_status"`
	DeploymentFit    bool          `json:"deployment_fit"`
	Limitations      []string      `json:"limitations"`
	UncleanResiduals []string      `json:"unclean_residuals"`
	ConfigSHA256     string        `json:"config_sha256"`
	Model            LayoutModel   `json:"model"`
	ContextLength    int64         `json:"context_length"`
	KVCache          LayoutKVCache `json:"kv_cache"`
	RDRAM            LayoutRDRAM   `json:"rdram"`
	ROM              LayoutROM     `json:"rom"`
	DMA              LayoutDMA     `json:"dma"`
}

type LayoutModel struct {
	ModelID         string  `json:"model_id"`
	NGroups         int64   `json:"n_groups"`
	NPhysicalLayers int64   `json:"n_physical_layers"`
	Loops           int64   `json:"loops"`
	LoopsPerGroup   []int64 `json:"loops_per_group,omitempty"`
	KVShareLoops    bool    `json:"kv_share_loops"`
	NKVHeads        int64   `json:"n_kv_heads"`
	HeadDim         int64   `json:"head_dim"`
	MaxSeqLen       int64   `json:"max_seq_len"`
	VocabSize       int64   `json:"vocab_size"`
	HeadRank        int64   `json:"head_rank"`
	DModel          int64   `json:"d_model,omitempty"`
}

type LayoutKVCache struct {
	Layers             int64  `json:"layers"`
	Rings              int64  `json:"rings"`
	Heads              int64  `json:"heads"`
	HeadDim            int64  `json:"head_dim"`
	CodeBytes          int64  `json:"code_bytes"`
	ScaleBytes         int64  `json:"scale_bytes"`
	ScaleGroupElements int64  `json:"scale_group_elements"`
	BytesPerRingRow    int64  `json:"bytes_per_ring_row"`
	BytesPerPosition   int64  `json:"bytes_per_position"`
	ContextLength      int64  `json:"context_length"`
	CommittedBytes     int64  `json:"committed_bytes"`
	MaxStagedSteps     int64  `json:"max_staged_steps"`
	StagedBytes        int64  `json:"staged_bytes"`
	UndoBytes          int64  `json:"undo_bytes"`
	UndoPolicy         string `json:"undo_policy"`
}

type LayoutRDRAM struct {
	BaseAddress      int64          `json:"base_address"`
	PhysicalBytes    int64          `json:"physical_bytes"`
	SafetyLimitBytes int64          `json:"safety_limit_bytes"`
	ExtentBytes      int64          `json:"extent_bytes"`
	Regions          []LayoutRegion `json:"regions"`
}

type LayoutRegion struct {
	ID             string   `json:"id"`
	OffsetBytes    int64    `json:"offset_bytes"`
	SizeBytes      int64    `json:"size_bytes"`
	ReservedBytes  int64    `json:"reserved_bytes"`
	AlignmentBytes int64    `json:"alignment_bytes"`
	BufferCount    int64    `json:"buffer_count"`
	Role           string   `json:"role"`
	Basis          string   `json:"basis"`
	LivePhases     []string `json:"live_phases"`
}

type LayoutROM struct {
	BaseAddress        int64             `json:"base_address"`
	PrefixBytes        int64             `json:"prefix_bytes"`
	ImageBytes         int64             `json:"image_bytes"`
	SaveReservedBytes  int64             `json:"save_reserved_bytes"`
	ImagePlusSaveLimit int64             `json:"image_plus_save_limit_bytes"`
	ExcludedWindows    []LayoutROMWindow `json:"excluded_windows"`
	Assets             []LayoutAsset     `json:"assets"`
	Segments           []LayoutSegment   `json:"segments"`
}

type LayoutROMWindow struct {
	ID          string `json:"id"`
	OffsetBytes int64  `json:"offset_bytes"`
	SizeBytes   int64  `json:"size_bytes"`
}

type LayoutAsset struct {
	ID                string `json:"id"`
	SizeBytes         int64  `json:"size_bytes"`
	DestinationRegion string `json:"destination_region"`
}

type LayoutSegment struct {
	ID               string `json:"id"`
	AssetID          string `json:"asset_id"`
	AssetOffsetBytes int64  `json:"asset_offset_bytes"`
	OffsetBytes      int64  `json:"offset_bytes"`
	SizeBytes        int64  `json:"size_bytes"`
	StoredBytes      int64  `json:"stored_bytes"`
	AlignmentBytes   int64  `json:"alignment_bytes"`
}

type LayoutDMA struct {
	Engine         string          `json:"engine"`
	AlignmentBytes int64           `json:"alignment_bytes"`
	MaxChunkBytes  int64           `json:"max_chunk_bytes"`
	Execution      string          `json:"execution"`
	CacheProtocol  string          `json:"cache_protocol"`
	AddressRule    string          `json:"address_rule"`
	TailRule       string          `json:"tail_rule"`
	Plans          []LayoutDMAPlan `json:"plans"`
}

type LayoutDMAPlan struct {
	SegmentID         string `json:"segment_id"`
	DestinationRegion string `json:"destination_region"`
	ChunkBytes        int64  `json:"chunk_bytes"`
	ChunkCount        int64  `json:"chunk_count"`
	LastChunkBytes    int64  `json:"last_chunk_bytes"`
	BufferCount       int64  `json:"buffer_count"`
	BufferStrideBytes int64  `json:"buffer_stride_bytes"`
}

type LayoutIssue struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

type OutputBufferReport struct {
	Region        string `json:"region"`
	RequiredBytes int64  `json:"required_bytes"`
	ActualBytes   int64  `json:"actual_bytes"`
}

type RDRAMLayoutReport struct {
	PredictedBytes                    int64  `json:"predicted_bytes"`
	DeclaredExtentBytes               int64  `json:"declared_extent_bytes"`
	PhysicalBytes                     int64  `json:"physical_bytes"`
	MarginToPhysicalBytes             int64  `json:"margin_to_physical_bytes"`
	StrictLimitBytes                  int64  `json:"strict_limit_bytes"`
	MarginToStrictBytes               int64  `json:"margin_to_strict_bytes"`
	StretchLimitBytes                 int64  `json:"stretch_limit_bytes"`
	MarginToStretchBytes              int64  `json:"margin_to_stretch_bytes"`
	MeasuredOrSimulatedHighWaterBytes *int64 `json:"measured_or_simulated_high_water_bytes"`
	PredictedMinusMeasuredBytes       *int64 `json:"predicted_minus_measured_bytes"`
	SimulatorEstimateDeltaBytes       *int64 `json:"simulator_estimate_delta_bytes"`
}

type LayoutReport struct {
	Valid         bool                 `json:"valid"`
	Verdict       string               `json:"verdict"`
	SchemaVersion string               `json:"schema_version,omitempty"`
	ContextLength int64                `json:"context_length,omitempty"`
	RDRAM         RDRAMLayoutReport    `json:"rdram"`
	OutputBuffers []OutputBufferReport `json:"output_buffers,omitempty"`
	Errors        []LayoutIssue        `json:"errors"`
}

// DecodeLayoutV1 checks the schema's required/closed object shape and then decodes the typed contract.
func DecodeLayoutV1(data []byte) (DeploymentLayoutV1, []LayoutIssue) {
	issues := validateLayoutShape(data)
	if len(issues) != 0 {
		return DeploymentLayoutV1{}, issues
	}
	var layout DeploymentLayoutV1
	if err := json.Unmarshal(data, &layout); err != nil {
		return DeploymentLayoutV1{}, []LayoutIssue{{Code: "schema_type", Message: err.Error()}}
	}
	return layout, nil
}

func validateLayoutShape(data []byte) []LayoutIssue {
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	var value any
	if err := dec.Decode(&value); err != nil {
		return []LayoutIssue{{Code: "json_invalid", Message: err.Error()}}
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		if err == nil {
			return []LayoutIssue{{Code: "json_invalid", Message: "multiple JSON values"}}
		}
		return []LayoutIssue{{Code: "json_invalid", Message: err.Error()}}
	}
	var issues []LayoutIssue
	root := shapeObject(value, "$", []string{"schema_version", "evidence_class", "data_status", "deployment_fit", "limitations", "unclean_residuals", "config_sha256", "model", "context_length", "kv_cache", "rdram", "rom", "dma"}, false, &issues)
	if root == nil {
		return issues
	}
	model := shapeObject(root["model"], "$.model", []string{"model_id", "n_groups", "n_physical_layers", "loops", "kv_share_loops", "n_kv_heads", "head_dim", "max_seq_len"}, true, &issues)
	if model != nil {
		if raw, ok := model["loops_per_group"]; ok {
			shapeArray(raw, "$.model.loops_per_group", &issues)
		}
	}
	shapeObject(root["kv_cache"], "$.kv_cache", []string{"layers", "rings", "heads", "head_dim", "code_bytes", "scale_bytes", "scale_group_elements", "bytes_per_ring_row", "bytes_per_position", "context_length", "committed_bytes", "max_staged_steps", "staged_bytes", "undo_bytes", "undo_policy"}, false, &issues)
	rdram := shapeObject(root["rdram"], "$.rdram", []string{"base_address", "physical_bytes", "safety_limit_bytes", "extent_bytes", "regions"}, false, &issues)
	if rdram != nil {
		for i, item := range shapeArray(rdram["regions"], "$.rdram.regions", &issues) {
			shapeObject(item, fmt.Sprintf("$.rdram.regions[%d]", i), []string{"id", "offset_bytes", "size_bytes", "reserved_bytes", "alignment_bytes", "buffer_count", "role", "basis", "live_phases"}, false, &issues)
		}
	}
	rom := shapeObject(root["rom"], "$.rom", []string{"base_address", "prefix_bytes", "image_bytes", "save_reserved_bytes", "image_plus_save_limit_bytes", "excluded_windows", "assets", "segments"}, false, &issues)
	if rom != nil {
		for i, item := range shapeArray(rom["excluded_windows"], "$.rom.excluded_windows", &issues) {
			shapeObject(item, fmt.Sprintf("$.rom.excluded_windows[%d]", i), []string{"id", "offset_bytes", "size_bytes"}, false, &issues)
		}
		for i, item := range shapeArray(rom["assets"], "$.rom.assets", &issues) {
			shapeObject(item, fmt.Sprintf("$.rom.assets[%d]", i), []string{"id", "size_bytes", "destination_region"}, false, &issues)
		}
		for i, item := range shapeArray(rom["segments"], "$.rom.segments", &issues) {
			shapeObject(item, fmt.Sprintf("$.rom.segments[%d]", i), []string{"id", "asset_id", "asset_offset_bytes", "offset_bytes", "size_bytes", "stored_bytes", "alignment_bytes"}, false, &issues)
		}
	}
	dma := shapeObject(root["dma"], "$.dma", []string{"engine", "alignment_bytes", "max_chunk_bytes", "execution", "cache_protocol", "address_rule", "tail_rule", "plans"}, false, &issues)
	if dma != nil {
		for i, item := range shapeArray(dma["plans"], "$.dma.plans", &issues) {
			shapeObject(item, fmt.Sprintf("$.dma.plans[%d]", i), []string{"segment_id", "destination_region", "chunk_bytes", "chunk_count", "last_chunk_bytes", "buffer_count", "buffer_stride_bytes"}, false, &issues)
		}
	}
	return issues
}

func shapeObject(value any, path string, required []string, allowAdditional bool, issues *[]LayoutIssue) map[string]any {
	object, ok := value.(map[string]any)
	if !ok {
		*issues = append(*issues, LayoutIssue{Code: "schema_type", Message: path + " must be an object"})
		return nil
	}
	allowed := make(map[string]bool, len(required))
	for _, key := range required {
		allowed[key] = true
		value, ok := object[key]
		if !ok {
			*issues = append(*issues, LayoutIssue{Code: "schema_required", Message: path + " is missing " + key})
		} else if value == nil {
			*issues = append(*issues, LayoutIssue{Code: "schema_type", Message: path + "." + key + " must not be null"})
		}
	}
	if !allowAdditional {
		keys := make([]string, 0, len(object))
		for key := range object {
			keys = append(keys, key)
		}
		sort.Strings(keys)
		for _, key := range keys {
			if !allowed[key] {
				*issues = append(*issues, LayoutIssue{Code: "schema_unknown", Message: path + " has unknown property " + key})
			}
		}
	}
	return object
}

func shapeArray(value any, path string, issues *[]LayoutIssue) []any {
	array, ok := value.([]any)
	if !ok {
		*issues = append(*issues, LayoutIssue{Code: "schema_type", Message: path + " must be an array"})
		return nil
	}
	return array
}

// CheckLayoutV1 applies the v1 arithmetic and reference checks, including output memory from MEMORY_AUDIT §4.
func CheckLayoutV1(layout DeploymentLayoutV1) LayoutReport {
	report := LayoutReport{SchemaVersion: layout.SchemaVersion, ContextLength: layout.ContextLength}
	add := func(code, message string) {
		report.Errors = append(report.Errors, LayoutIssue{Code: code, Message: message})
	}
	physical, strict, stretch := rdramTierBytes("rdram_physical"), rdramTierBytes("rdram_strict"), rdramTierBytes("rdram_stretch")

	if layout.SchemaVersion != layoutVersion {
		add("version_unsupported", "schema_version must be deployment-layout-v1")
	}
	if layout.EvidenceClass != "HOST_SYNTHETIC" {
		add("evidence_class_invalid", "evidence_class must be HOST_SYNTHETIC")
	}
	if layout.DataStatus != "UNCLEAN" {
		add("data_status_invalid", "data_status must be UNCLEAN")
	}
	if layout.DeploymentFit {
		add("synthetic_fit_forbidden", "deployment_fit must remain false for a synthetic layout")
	}
	if !sha256Pattern.MatchString(layout.ConfigSHA256) {
		add("config_digest_invalid", "config_sha256 must be 64 lowercase hexadecimal characters")
	}
	if len(layout.Limitations) == 0 || hasEmpty(layout.Limitations) {
		add("limitations_missing", "limitations must contain nonempty notes")
	}
	if len(layout.UncleanResiduals) == 0 || hasEmpty(layout.UncleanResiduals) {
		add("residuals_missing", "unclean_residuals must contain nonempty notes")
	}

	model := layout.Model
	if model.ModelID == "" || model.NGroups < 1 || model.NGroups > 1024 || model.NPhysicalLayers < 1 || model.NPhysicalLayers > 1024 || model.Loops < 1 || model.Loops > 1024 || model.NKVHeads < 1 || model.NKVHeads > 1024 || model.HeadDim < 1 || model.HeadDim > 65536 || model.MaxSeqLen < 1 || model.MaxSeqLen > 65536 {
		add("model_geometry_invalid", "model identity and v1 geometry must be within schema bounds")
	}
	if layout.ContextLength < 1 || layout.ContextLength > model.MaxSeqLen || layout.ContextLength > 65536 {
		add("context_invalid", "context_length must be positive and no greater than model.max_seq_len")
	}
	if len(layout.RDRAM.Regions) < 2 {
		add("schema_range", "rdram.regions must contain at least two regions")
	}
	if layout.RDRAM.ExtentBytes < 1 || layout.RDRAM.ExtentBytes > strict {
		add("schema_range", "rdram.extent_bytes must be within the v1 safety-limit range")
	}

	regions := make(map[string]LayoutRegion, len(layout.RDRAM.Regions))
	ordered := append([]LayoutRegion(nil), layout.RDRAM.Regions...)
	sort.SliceStable(ordered, func(i, j int) bool {
		if ordered[i].OffsetBytes == ordered[j].OffsetBytes {
			return ordered[i].ID < ordered[j].ID
		}
		return ordered[i].OffsetBytes < ordered[j].OffsetBytes
	})
	computedEnd := int64(0)
	furthestEnd := int64(0)
	furthestID := ""
	for _, region := range ordered {
		if !layoutIDPattern.MatchString(region.ID) {
			add("region_id_invalid", "invalid RDRAM region id: "+region.ID)
		}
		if _, exists := regions[region.ID]; exists {
			add("region_id_duplicate", "duplicate RDRAM region id: "+region.ID)
		}
		regions[region.ID] = region
		if region.OffsetBytes < 0 || region.SizeBytes < 1 || region.ReservedBytes < 1 || region.BufferCount < 1 || region.BufferCount > 16 {
			add("region_bounds_invalid", "region "+region.ID+" must have nonnegative offset and positive size/reservation/count")
			continue
		}
		if region.OffsetBytes > strict || region.SizeBytes > romLimitBytes || region.ReservedBytes > strict || region.ReservedBytes < rdramAlignment || region.ReservedBytes%rdramAlignment != 0 {
			add("schema_range", "region "+region.ID+" has offset, size, or reservation outside v1 schema bounds")
		}
		if region.AlignmentBytes != rdramAlignment || region.OffsetBytes%rdramAlignment != 0 {
			add("region_misaligned", "region "+region.ID+" must use a 64-byte alignment and aligned offset")
		}
		if region.Role != "placeholder" && region.Role != "runtime" && region.Role != "kv" && region.Role != "journal" {
			add("region_role_invalid", "region "+region.ID+" has an unsupported role")
		}
		if region.Basis == "" || !sameStrings(region.LivePhases, expectedLivePhases) {
			add("region_metadata_invalid", "region "+region.ID+" needs a basis and the complete v1 live-phase list")
		}
		alignment, ok := safeMul(rdramAlignment, region.BufferCount)
		wantReserved, aligned := safeAlign(region.SizeBytes, alignment)
		if !ok || !aligned || region.ReservedBytes != wantReserved {
			add("region_reservation_mismatch", "region "+region.ID+" reserved_bytes must be size_bytes rounded to alignment_bytes × buffer_count")
		}
		end, ok := safeAdd(region.OffsetBytes, region.ReservedBytes)
		if !ok {
			add("region_extent_overflow", "region "+region.ID+" end overflows byte arithmetic")
			continue
		}
		if end > computedEnd {
			computedEnd = end
		}
		if region.OffsetBytes < furthestEnd {
			add("region_overlap", fmt.Sprintf("region %s overlaps %s", region.ID, furthestID))
		}
		if end > furthestEnd {
			furthestEnd, furthestID = end, region.ID
		}
		if end > physical {
			add("physical_overrun", fmt.Sprintf("region %s ends at %d B, beyond the %d B physical limit", region.ID, end, physical))
		}
	}
	if _, ok := regions["runtime"]; !ok {
		add("runtime_region_missing", "RDRAM map must include the runtime region")
	} else if regions["runtime"].OffsetBytes != 0 || regions["runtime"].Role != "runtime" {
		add("runtime_region_invalid", "runtime region must have role runtime and start at offset 0")
	}
	if layout.RDRAM.BaseAddress != 2147483648 || layout.RDRAM.PhysicalBytes != physical || layout.RDRAM.SafetyLimitBytes != strict {
		add("rdram_limits_changed", "RDRAM base, physical capacity, and safety limit must match the v1 contract")
	}
	if layout.RDRAM.ExtentBytes != computedEnd {
		add("rdram_extent_mismatch", fmt.Sprintf("declared extent is %d B, but region ends reach %d B", layout.RDRAM.ExtentBytes, computedEnd))
	}
	effectiveExtent := computedEnd
	if layout.RDRAM.ExtentBytes > effectiveExtent {
		effectiveExtent = layout.RDRAM.ExtentBytes
	}
	if layout.RDRAM.ExtentBytes > physical && computedEnd <= physical {
		add("physical_overrun", fmt.Sprintf("declared RDRAM extent is %d B, beyond the %d B physical limit", layout.RDRAM.ExtentBytes, physical))
	}
	if effectiveExtent > physical {
		// A physical overrun is the more specific fit failure; the report still shows the negative stretch margin.
	} else if effectiveExtent > stretch {
		add("rdram_over_stretch", fmt.Sprintf("RDRAM extent %d B exceeds the %d B stretch tier", effectiveExtent, stretch))
	}
	report.RDRAM = RDRAMLayoutReport{
		PredictedBytes: effectiveExtent, DeclaredExtentBytes: layout.RDRAM.ExtentBytes,
		PhysicalBytes: physical, MarginToPhysicalBytes: physical - effectiveExtent,
		StrictLimitBytes: strict, MarginToStrictBytes: strict - effectiveExtent,
		StretchLimitBytes: stretch, MarginToStretchBytes: stretch - effectiveExtent,
	}

	checkKVCache(layout, regions, add)
	checkOutputBuffers(layout, regions, &report, add)
	checkROMAndDMA(layout, regions, add)
	report.Valid = len(report.Errors) == 0
	report.Verdict = "FAIL"
	if report.Valid {
		report.Verdict = "PASS_LEGACY_ONLY"
	}
	if report.Errors == nil {
		report.Errors = []LayoutIssue{}
	}
	return report
}

func checkKVCache(layout DeploymentLayoutV1, regions map[string]LayoutRegion, add func(string, string)) {
	m, k := layout.Model, layout.KVCache
	loopCounts := m.LoopsPerGroup
	if len(loopCounts) == 0 && m.NGroups > 0 && m.NGroups <= 1024 {
		loopCounts = make([]int64, m.NGroups)
		for i := range loopCounts {
			loopCounts[i] = m.Loops
		}
	}
	if len(loopCounts) != int(m.NGroups) {
		add("kv_geometry_mismatch", "loops_per_group must contain one count per model group")
		return
	}
	var loopSum int64
	for _, count := range loopCounts {
		if count < 1 || count > 1024 {
			add("kv_geometry_mismatch", "loops_per_group values must be within schema bounds")
			return
		}
		loopSum += count
	}
	logicalLayers := m.NGroups
	if !m.KVShareLoops {
		logicalLayers = loopSum
	}
	layers, ok := safeMul(m.NPhysicalLayers, logicalLayers)
	if !ok {
		add("kv_geometry_overflow", "layer count overflows byte arithmetic")
		return
	}
	group := k.ScaleGroupElements
	if m.NKVHeads < 1 || m.HeadDim < 1 || k.CodeBytes < 1 || k.CodeBytes > 4 || k.ScaleBytes < 0 || k.ScaleBytes > 8 || group < 1 || group > 65536 {
		add("kv_geometry_invalid", "KV dimensions and code/scale sizes must be positive and within schema bounds")
		return
	}
	scaledDim, ok := safeMul(m.HeadDim, k.CodeBytes)
	if !ok {
		add("kv_geometry_overflow", "KV code row overflows byte arithmetic")
		return
	}
	groups := (m.HeadDim + group - 1) / group
	scaleRow, ok := safeMul(groups, k.ScaleBytes)
	if !ok {
		add("kv_geometry_overflow", "KV scale row overflows byte arithmetic")
		return
	}
	row, ok := safeMul(m.NKVHeads, scaledDim+scaleRow)
	if !ok {
		add("kv_geometry_overflow", "KV ring row overflows byte arithmetic")
		return
	}
	bytesPerPosition, ok := safeMul(2*layers, row)
	if !ok {
		add("kv_geometry_overflow", "KV bytes per position overflow byte arithmetic")
		return
	}
	committed, ok1 := safeMul(bytesPerPosition, layout.ContextLength)
	staged, ok2 := safeMul(bytesPerPosition, k.MaxStagedSteps)
	undo, ok3 := safeMul(bytesPerPosition, k.MaxStagedSteps)
	if !ok1 || !ok2 || !ok3 {
		add("kv_geometry_overflow", "KV allocation size overflows byte arithmetic")
		return
	}
	expect := LayoutKVCache{
		Layers: layers, Rings: 2 * layers, Heads: m.NKVHeads, HeadDim: m.HeadDim,
		CodeBytes: k.CodeBytes, ScaleBytes: k.ScaleBytes, ScaleGroupElements: group,
		BytesPerRingRow: row, BytesPerPosition: bytesPerPosition, ContextLength: layout.ContextLength,
		CommittedBytes: committed, MaxStagedSteps: k.MaxStagedSteps,
		StagedBytes: staged, UndoBytes: undo, UndoPolicy: "copied_payload",
	}
	if k.Layers != expect.Layers || k.Rings != expect.Rings || k.Heads != expect.Heads || k.HeadDim != expect.HeadDim || k.BytesPerRingRow != expect.BytesPerRingRow || k.BytesPerPosition != expect.BytesPerPosition || k.ContextLength != expect.ContextLength || k.UndoPolicy != expect.UndoPolicy || k.MaxStagedSteps < 0 || k.MaxStagedSteps > layout.ContextLength {
		add("kv_geometry_mismatch", "kv_cache geometry must match context × layers × KV dimensions and schema policy")
	}
	for _, field := range []struct {
		name     string
		actual   int64
		required int64
	}{
		{"committed_bytes", k.CommittedBytes, expect.CommittedBytes},
		{"staged_bytes", k.StagedBytes, expect.StagedBytes},
		{"undo_bytes", k.UndoBytes, expect.UndoBytes},
	} {
		if field.actual < field.required {
			add("kv_undersized", fmt.Sprintf("kv_cache.%s is %d B; geometry requires %d B", field.name, field.actual, field.required))
		} else if field.actual != field.required {
			add("kv_size_mismatch", fmt.Sprintf("kv_cache.%s is %d B; geometry requires %d B", field.name, field.actual, field.required))
		}
	}
	for _, requirement := range []struct {
		id       string
		required int64
	}{
		{"kv_committed", committed},
		{"journal_stage", staged},
		{"journal_undo", undo},
	} {
		region, exists := regions[requirement.id]
		if requirement.required == 0 {
			if exists {
				add("kv_region_mismatch", "zero-sized "+requirement.id+" region must be omitted")
			}
			continue
		}
		if !exists {
			add("kv_region_missing", "missing derived KV region: "+requirement.id)
		} else if region.SizeBytes < requirement.required {
			add("kv_undersized", fmt.Sprintf("region %s is %d B; KV geometry requires %d B", requirement.id, region.SizeBytes, requirement.required))
		} else if region.SizeBytes != requirement.required {
			add("kv_region_mismatch", fmt.Sprintf("region %s is %d B; KV geometry requires %d B", requirement.id, region.SizeBytes, requirement.required))
		}
	}
}

func checkOutputBuffers(layout DeploymentLayoutV1, regions map[string]LayoutRegion, report *LayoutReport, add func(string, string)) {
	vocab, rank := layout.Model.VocabSize, layout.Model.HeadRank
	required, err := outputBufferRequirements(vocab, rank)
	if err != nil {
		add("output_geometry_invalid", err.Error())
		return
	}
	for i := range required {
		region, exists := regions[required[i].Region]
		if !exists {
			add("output_region_missing", "missing explicit output region: "+required[i].Region)
			continue
		}
		required[i].ActualBytes = region.SizeBytes
		if region.SizeBytes < required[i].RequiredBytes {
			add("output_region_undersized", fmt.Sprintf("region %s is %d B; output contract requires at least %d B", region.ID, region.SizeBytes, required[i].RequiredBytes))
		}
	}
	report.OutputBuffers = required
}

func outputBufferRequirements(vocab, rank int64) ([]OutputBufferReport, error) {
	if vocab < 1 || rank < 1 {
		return nil, fmt.Errorf("model.vocab_size and model.head_rank must be positive")
	}
	vocabBytes, ok := safeMul(vocab, 4)
	if !ok {
		return nil, fmt.Errorf("vocabulary output size overflows byte arithmetic")
	}
	rawBytes := int64(65536)
	if vocabBytes > rawBytes {
		rawBytes = vocabBytes
	}
	factorBytes, ok := safeMul(rank, 8)
	if !ok {
		return nil, fmt.Errorf("factor intermediate size overflows byte arithmetic")
	}
	return []OutputBufferReport{
		{Region: "logits_f32", RequiredBytes: vocabBytes},
		{Region: "q6_i32", RequiredBytes: vocabBytes},
		{Region: "rsp_raw_i32", RequiredBytes: rawBytes},
		{Region: "rsp_guards", RequiredBytes: 128},
		{Region: "factor_intermediates", RequiredBytes: factorBytes},
	}, nil
}

func checkROMAndDMA(layout DeploymentLayoutV1, regions map[string]LayoutRegion, add func(string, string)) {
	rom, dma := layout.ROM, layout.DMA
	strict := rdramTierBytes("rdram_strict")
	if rom.BaseAddress != 268435456 || rom.ImagePlusSaveLimit != romLimitBytes {
		add("rom_limits_changed", "ROM base and image/save limit must match the v1 contract")
	}
	if rom.PrefixBytes < 4096 || rom.PrefixBytes > usbWindowStartBytes || rom.PrefixBytes%romAlignment != 0 {
		add("rom_prefix_invalid", "ROM prefix must be 64-byte aligned and outside the reserved USB window")
	}
	imageAndSave, sumOK := safeAdd(rom.ImageBytes, rom.SaveReservedBytes)
	if rom.SaveReservedBytes < 0 || rom.SaveReservedBytes > romLimitBytes || rom.ImageBytes < 4096 || rom.ImageBytes > romLimitBytes || rom.ImageBytes%romAlignment != 0 || !sumOK || imageAndSave > romLimitBytes {
		add("rom_capacity_exceeded", "ROM image plus save reservation exceeds the v1 cart limit")
	}
	if len(rom.ExcludedWindows) != 1 || rom.ExcludedWindows[0] != (LayoutROMWindow{ID: "usb", OffsetBytes: usbWindowStartBytes, SizeBytes: usbWindowEndBytes - usbWindowStartBytes}) {
		add("rom_usb_window_invalid", "ROM must reserve the v1 USB exclusion window")
	}
	if dma.Engine != "PI" || dma.AlignmentBytes != romDMAAlignment || dma.Execution != "serial_complete_before_reuse" || dma.CacheProtocol != expectedCacheProtocol || dma.AddressRule != expectedAddressRule || dma.TailRule != expectedTailRule {
		add("dma_protocol_invalid", "DMA engine, alignment, execution, cache, address, and tail rules must match v1")
	}
	if dma.MaxChunkBytes < 64 || dma.MaxChunkBytes > romLimitBytes || dma.MaxChunkBytes%rdramAlignment != 0 {
		add("dma_chunk_invalid", "dma.max_chunk_bytes must be a positive 64-byte multiple within ROM bounds")
	}
	assets := make(map[string]LayoutAsset, len(rom.Assets))
	if len(rom.Assets) == 0 || len(rom.Segments) == 0 {
		add("schema_range", "ROM assets and segments must be nonempty")
	}
	for _, asset := range rom.Assets {
		if !layoutIDPattern.MatchString(asset.ID) || asset.SizeBytes < 1 || asset.SizeBytes > romLimitBytes {
			add("rom_asset_invalid", "ROM asset must have a valid id and positive size")
		}
		if _, exists := assets[asset.ID]; exists {
			add("rom_asset_duplicate", "duplicate ROM asset: "+asset.ID)
		}
		region, exists := regions[asset.DestinationRegion]
		if !exists || asset.DestinationRegion == "runtime" || asset.DestinationRegion == "kv_committed" || asset.DestinationRegion == "journal_stage" || asset.DestinationRegion == "journal_undo" {
			add("rom_asset_destination_invalid", "asset "+asset.ID+" has an invalid DMA destination region")
		} else if region.BufferCount < 1 {
			add("rom_asset_destination_invalid", "asset "+asset.ID+" destination has no DMA buffer")
		}
		assets[asset.ID] = asset
	}
	if len(assets) == 0 {
		add("rom_assets_missing", "at least one ROM asset is required")
	}
	positions := make(map[string]int64, len(assets))
	segmentIDs := make(map[string]bool, len(rom.Segments))
	romEnd := rom.PrefixBytes
	if len(dma.Plans) != len(rom.Segments) {
		add("dma_plan_count_mismatch", "there must be exactly one DMA plan per ROM segment")
	}
	for i, segment := range rom.Segments {
		if !segmentIDPattern.MatchString(segment.ID) || segmentIDs[segment.ID] {
			add("rom_segment_id_invalid", "ROM segment id is invalid or duplicated: "+segment.ID)
		}
		segmentIDs[segment.ID] = true
		asset, exists := assets[segment.AssetID]
		if !exists {
			add("rom_segment_asset_missing", "segment "+segment.ID+" references unknown asset "+segment.AssetID)
		}
		if segment.OffsetBytes < 4096 || segment.OffsetBytes > romLimitBytes || segment.SizeBytes > romLimitBytes || segment.StoredBytes > romLimitBytes || segment.AssetOffsetBytes < 0 || segment.AssetOffsetBytes > romLimitBytes {
			add("rom_segment_bounds_invalid", "segment "+segment.ID+" has an offset or size outside v1 ROM bounds")
		}
		if segment.OffsetBytes%romAlignment != 0 || segment.AlignmentBytes != romAlignment {
			add("segment_misaligned", "segment "+segment.ID+" must declare and use 64-byte alignment")
		}
		if segment.SizeBytes < 1 || segment.StoredBytes < 1 {
			add("rom_segment_size_invalid", "segment "+segment.ID+" must have positive transfer and stored sizes")
			continue
		}
		wantStored, ok := safeAlign(segment.SizeBytes, romDMAAlignment)
		if !ok || segment.StoredBytes != wantStored {
			add("rom_padding_invalid", "segment "+segment.ID+" stored_bytes must be size_bytes rounded to 8")
		}
		if segment.OffsetBytes < romEnd {
			add("rom_segment_overlap", "segment "+segment.ID+" overlaps the ROM prefix or previous segment")
		}
		end, ok := safeAdd(segment.OffsetBytes, segment.StoredBytes)
		if !ok {
			add("rom_segment_extent_overflow", "segment "+segment.ID+" end overflows byte arithmetic")
			continue
		}
		if segment.OffsetBytes < usbWindowEndBytes && end > usbWindowStartBytes {
			add("rom_usb_window_overlap", "segment "+segment.ID+" overlaps the reserved USB window")
		}
		if end > romEnd {
			romEnd = end
		}
		if exists {
			if segment.AssetOffsetBytes != positions[segment.AssetID] {
				add("rom_asset_order_invalid", "asset "+segment.AssetID+" segments are not logically contiguous")
			}
			positions[segment.AssetID] += segment.SizeBytes
		}
		if i >= len(dma.Plans) {
			continue
		}
		plan := dma.Plans[i]
		if plan.SegmentID != segment.ID {
			add("dma_segment_reference_invalid", "DMA plan "+strconv.Itoa(i)+" must reference segment "+segment.ID)
		}
		if !exists {
			continue
		}
		if plan.DestinationRegion != asset.DestinationRegion {
			add("dma_destination_mismatch", "plan for segment "+segment.ID+" does not target its asset's destination region")
		}
		region, regionOK := regions[plan.DestinationRegion]
		if !regionOK || region.BufferCount < 1 {
			add("dma_staging_buffer_missing", "plan for segment "+segment.ID+" has no staging region")
			continue
		}
		stride := region.ReservedBytes / region.BufferCount
		if plan.ChunkBytes > stride {
			add("dma_chunk_exceeds_buffer", fmt.Sprintf("segment %s chunk is %d B, larger than its %d B staging buffer", segment.ID, plan.ChunkBytes, stride))
		}
		wantChunk := dma.MaxChunkBytes
		if stride < wantChunk {
			wantChunk = stride
		}
		if plan.BufferCount != region.BufferCount || plan.BufferStrideBytes != stride || plan.ChunkBytes != wantChunk {
			add("dma_plan_mismatch", "buffer count, stride, or chunk size does not match destination region")
		}
		if plan.ChunkBytes < 1 {
			add("dma_chunk_invalid", "DMA plan chunk size must be positive")
			continue
		}
		if plan.ChunkBytes > romLimitBytes || plan.ChunkBytes%rdramAlignment != 0 || plan.ChunkCount < 1 || plan.ChunkCount > romLimitBytes || plan.LastChunkBytes < romDMAAlignment || plan.LastChunkBytes > romLimitBytes || plan.LastChunkBytes%romDMAAlignment != 0 || plan.BufferStrideBytes < rdramAlignment || plan.BufferStrideBytes > strict || plan.BufferStrideBytes%rdramAlignment != 0 {
			add("schema_range", "DMA plan fields are outside the v1 schema bounds")
			continue
		}
		wantCount := (segment.StoredBytes + plan.ChunkBytes - 1) / plan.ChunkBytes
		wantLast := segment.StoredBytes - plan.ChunkBytes*(wantCount-1)
		if plan.ChunkCount != wantCount || plan.LastChunkBytes != wantLast {
			add("dma_tail_mismatch", "DMA chunk count or final chunk size does not cover the padded segment exactly")
		}
	}
	for _, asset := range rom.Assets {
		if positions[asset.ID] != asset.SizeBytes {
			add("rom_asset_coverage_incomplete", fmt.Sprintf("asset %s has %d B of segments, expected %d B", asset.ID, positions[asset.ID], asset.SizeBytes))
		}
	}
	imageEnd, ok := safeAlign(romEnd, romAlignment)
	if !ok || imageEnd != rom.ImageBytes {
		add("rom_image_extent_mismatch", "rom.image_bytes must be the 64-byte-aligned end of the final segment")
	}
}

func runLayout(args []string, stdout, stderr io.Writer) int {
	hasTolerance := containsArg(args, "--tolerance")
	args, tolerance, toleranceIssue := parseLayoutTolerance(args)
	if toleranceIssue != nil {
		return writeLayoutFailure(stdout, stderr, containsArg(args, "--json"), *toleranceIssue, 2)
	}
	args, piRate, piRateIssue := parseLayoutPIRate(args)
	if piRateIssue != nil {
		return writeLayoutFailure(stdout, stderr, containsArg(args, "--json"), *piRateIssue, 2)
	}
	jsonOutput, file, measured, parseIssue := parseLayoutArgs(args)
	if parseIssue != nil {
		return writeLayoutFailure(stdout, stderr, jsonOutput, *parseIssue, 2)
	}
	data, err := os.ReadFile(file)
	if err != nil {
		return writeLayoutFailure(stdout, stderr, jsonOutput, LayoutIssue{Code: "input_read", Message: err.Error()}, 1)
	}
	payload, version, err := layoutPayload(data)
	if err != nil {
		return writeLayoutFailure(stdout, stderr, jsonOutput, LayoutIssue{Code: "E_SCHEMA", Message: err.Error()}, 1)
	}
	if version == "deployment-layout-v3" {
		return runLayoutV3(payload, piRate, measured, tolerance, jsonOutput, stdout, stderr)
	}
	if version == "deployment-layout-v2" {
		return runLayoutV2(payload, measured, tolerance, jsonOutput, stdout, stderr)
	}
	if hasTolerance {
		return writeLayoutFailure(stdout, stderr, jsonOutput, LayoutIssue{Code: "argument_invalid", Message: "--tolerance is supported for v2 layouts only"}, 2)
	}
	data = payload
	layout, issues := DecodeLayoutV1(data)
	report := LayoutReport{}
	if len(issues) == 0 {
		report = CheckLayoutV1(layout)
	} else {
		report = LayoutReport{SchemaVersion: layout.SchemaVersion, ContextLength: layout.ContextLength, Errors: issues}
	}
	if measured != nil {
		delta := report.RDRAM.PredictedBytes - *measured
		report.RDRAM.MeasuredOrSimulatedHighWaterBytes = measured
		report.RDRAM.PredictedMinusMeasuredBytes = &delta
		report.RDRAM.SimulatorEstimateDeltaBytes = &delta
	}
	if jsonOutput {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(report); err != nil {
			fmt.Fprintln(stderr, err)
			return 1
		}
	} else {
		writeLayoutText(stdout, report)
	}
	if !report.Valid {
		return 1
	}
	return 0
}

func parseLayoutArgs(args []string) (jsonOutput bool, file string, measured *int64, issue *LayoutIssue) {
	for i := 0; i < len(args); i++ {
		arg := args[i]
		switch {
		case arg == "--json":
			jsonOutput = true
		case arg == "--measured":
			if measured != nil || i+1 >= len(args) {
				return jsonOutput, file, nil, &LayoutIssue{Code: "argument_invalid", Message: "--measured requires one nonnegative byte count"}
			}
			i++
			value, err := strconv.ParseInt(args[i], 10, 64)
			if err != nil || value < 0 {
				return jsonOutput, file, nil, &LayoutIssue{Code: "argument_invalid", Message: "--measured must be a nonnegative int64 byte count"}
			}
			measured = &value
		case strings.HasPrefix(arg, "--measured="):
			if measured != nil {
				return jsonOutput, file, nil, &LayoutIssue{Code: "argument_invalid", Message: "--measured may be provided only once"}
			}
			value, err := strconv.ParseInt(strings.TrimPrefix(arg, "--measured="), 10, 64)
			if err != nil || value < 0 {
				return jsonOutput, file, nil, &LayoutIssue{Code: "argument_invalid", Message: "--measured must be a nonnegative int64 byte count"}
			}
			measured = &value
		case strings.HasPrefix(arg, "-"):
			return jsonOutput, file, nil, &LayoutIssue{Code: "argument_invalid", Message: "unknown layout option: " + arg}
		default:
			if file != "" {
				return jsonOutput, file, nil, &LayoutIssue{Code: "argument_invalid", Message: "layout accepts one FILE.json"}
			}
			file = arg
		}
	}
	if file == "" {
		return jsonOutput, file, measured, &LayoutIssue{Code: "argument_invalid", Message: "usage: t64calc layout FILE.json [--measured BYTES] [--tolerance BYTES] [--pi-rate BPS] [--json]"}
	}
	return jsonOutput, file, measured, nil
}

func writeLayoutFailure(stdout, stderr io.Writer, jsonOutput bool, issue LayoutIssue, exitCode int) int {
	if jsonOutput {
		report := LayoutReport{Valid: false, Errors: []LayoutIssue{issue}}
		if err := json.NewEncoder(stdout).Encode(report); err != nil {
			fmt.Fprintln(stderr, err)
			return 1
		}
	} else {
		fmt.Fprintf(stderr, "%s: %s\n", issue.Code, issue.Message)
	}
	return exitCode
}

func writeLayoutText(w io.Writer, report LayoutReport) {
	state := "INVALID"
	if report.Valid {
		state = "PASS_LEGACY_ONLY"
	}
	fmt.Fprintf(w, "%s %s\n", state, report.SchemaVersion)
	fmt.Fprintf(w, "RDRAM predicted: %d B\n", report.RDRAM.PredictedBytes)
	fmt.Fprintf(w, "Margin to physical: %+d B\n", report.RDRAM.MarginToPhysicalBytes)
	fmt.Fprintf(w, "Margin to strict: %+d B\n", report.RDRAM.MarginToStrictBytes)
	fmt.Fprintf(w, "Margin to stretch: %+d B\n", report.RDRAM.MarginToStretchBytes)
	if report.RDRAM.PredictedMinusMeasuredBytes != nil {
		fmt.Fprintf(w, "Predicted - measured/simulated high-water: %+d B\n", *report.RDRAM.PredictedMinusMeasuredBytes)
	}
	for _, issue := range report.Errors {
		fmt.Fprintf(w, "- [%s] %s\n", issue.Code, issue.Message)
	}
}

func rdramTierBytes(name string) int64 {
	for _, constant := range Constants[:3] {
		if constant.Name == name {
			return int64(constant.Value)
		}
	}
	return 0
}

func hasEmpty(values []string) bool {
	for _, value := range values {
		if strings.TrimSpace(value) == "" {
			return true
		}
	}
	return false
}

func sameStrings(got, want []string) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range want {
		if got[i] != want[i] {
			return false
		}
	}
	return true
}

func safeMul(a, b int64) (int64, bool) {
	if a < 0 || b < 0 || (a != 0 && b > math.MaxInt64/a) {
		return 0, false
	}
	return a * b, true
}

func safeAdd(a, b int64) (int64, bool) {
	if a < 0 || b < 0 || a > math.MaxInt64-b {
		return 0, false
	}
	return a + b, true
}

func safeAlign(value, alignment int64) (int64, bool) {
	if value < 0 || alignment < 1 {
		return 0, false
	}
	remainder := value % alignment
	if remainder == 0 {
		return value, true
	}
	return safeAdd(value, alignment-remainder)
}
