package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const b07FixturePath = "../../codesign/layout_v2_fixtures/good_b07_ctx256_v1.json"

func b07LayoutForContext(t *testing.T, context int64) DeploymentLayoutV1 {
	t.Helper()
	data, err := os.ReadFile(fmt.Sprintf("../../codesign/layout_v2_fixtures/good_b07_ctx%d_v1.json", context))
	if err != nil {
		t.Fatalf("read saved B07 fixture: %v", err)
	}
	var envelope struct {
		Layout json.RawMessage `json:"layout"`
	}
	if err := json.Unmarshal(data, &envelope); err != nil {
		t.Fatalf("decode saved B07 fixture: %v", err)
	}
	layout, issues := DecodeLayoutV1(envelope.Layout)
	if len(issues) != 0 {
		t.Fatalf("decode B07 layout: %+v", issues)
	}
	if context != 128 && context != 256 {
		t.Fatalf("unsupported B07 test context %d", context)
	}
	layout.ContextLength = context
	layout.KVCache.ContextLength = context
	var ok bool
	layout.KVCache.CommittedBytes, ok = safeMul(layout.KVCache.BytesPerPosition, context)
	if !ok {
		t.Fatal("ctx-scaled committed KV overflow")
	}
	for i := range layout.RDRAM.Regions {
		switch layout.RDRAM.Regions[i].ID {
		case "kv_committed":
			layout.RDRAM.Regions[i].SizeBytes = layout.KVCache.CommittedBytes
			layout.RDRAM.Regions[i].ReservedBytes, ok = safeAlign(layout.KVCache.CommittedBytes, rdramAlignment)
			if !ok {
				t.Fatal("ctx-scaled committed KV alignment overflow")
			}
		}
	}
	return layout
}

func repackRegions(t *testing.T, layout *DeploymentLayoutV1) {
	t.Helper()
	var cursor int64
	for i := range layout.RDRAM.Regions {
		region := &layout.RDRAM.Regions[i]
		var ok bool
		region.OffsetBytes, ok = safeAlign(cursor, rdramAlignment)
		if !ok {
			t.Fatalf("align region %s", region.ID)
		}
		cursor, ok = safeAdd(region.OffsetBytes, region.ReservedBytes)
		if !ok {
			t.Fatalf("advance after region %s", region.ID)
		}
	}
	layout.RDRAM.ExtentBytes = cursor
}

func appendOutputRegions(t *testing.T, layout *DeploymentLayoutV1) {
	t.Helper()
	required, err := outputBufferRequirements(layout.Model.VocabSize, layout.Model.HeadRank)
	if err != nil {
		t.Fatalf("derive output sizes: %v", err)
	}
	var cursor int64
	for _, region := range layout.RDRAM.Regions {
		end, ok := safeAdd(region.OffsetBytes, region.ReservedBytes)
		if !ok {
			t.Fatalf("region %s overflow", region.ID)
		}
		if end > cursor {
			cursor = end
		}
	}
	for _, output := range required {
		reserved, ok := safeAlign(output.RequiredBytes, rdramAlignment)
		if !ok {
			t.Fatalf("align output region %s", output.Region)
		}
		cursor, ok = safeAlign(cursor, rdramAlignment)
		if !ok {
			t.Fatalf("align output offset %s", output.Region)
		}
		layout.RDRAM.Regions = append(layout.RDRAM.Regions, LayoutRegion{
			ID: output.Region, OffsetBytes: cursor, SizeBytes: output.RequiredBytes,
			ReservedBytes: reserved, AlignmentBytes: rdramAlignment, BufferCount: 1,
			Role: "placeholder", Basis: "study-v2 MEMORY_AUDIT section 4 output contract",
			LivePhases: append([]string(nil), expectedLivePhases...),
		})
		cursor, ok = safeAdd(cursor, reserved)
		if !ok {
			t.Fatalf("advance after output region %s", output.Region)
		}
	}
	layout.RDRAM.ExtentBytes = cursor
}

func removeOutputRegions(layout *DeploymentLayoutV1) {
	outputs := map[string]bool{
		"logits_f32": true, "q6_i32": true, "rsp_raw_i32": true,
		"rsp_guards": true, "factor_intermediates": true,
	}
	kept := layout.RDRAM.Regions[:0]
	for _, region := range layout.RDRAM.Regions {
		if !outputs[region.ID] {
			kept = append(kept, region)
		}
	}
	layout.RDRAM.Regions = kept
	var end int64
	for _, region := range layout.RDRAM.Regions {
		regionEnd := region.OffsetBytes + region.ReservedBytes
		if regionEnd > end {
			end = regionEnd
		}
	}
	layout.RDRAM.ExtentBytes = end
}

func cloneLayout(t *testing.T, source DeploymentLayoutV1) DeploymentLayoutV1 {
	t.Helper()
	data, err := json.Marshal(source)
	if err != nil {
		t.Fatal(err)
	}
	var clone DeploymentLayoutV1
	if err := json.Unmarshal(data, &clone); err != nil {
		t.Fatal(err)
	}
	return clone
}

func issueCodes(report LayoutReport) map[string]bool {
	codes := make(map[string]bool, len(report.Errors))
	for _, issue := range report.Errors {
		codes[issue.Code] = true
	}
	return codes
}

func TestB07ContextsValidateWithExplicitOutputRegions(t *testing.T) {
	for _, context := range []int64{128, 256} {
		t.Run(fmt.Sprintf("ctx%d", context), func(t *testing.T) {
			layout := b07LayoutForContext(t, context)
			report := CheckLayoutV1(layout)
			if !report.Valid {
				t.Fatalf("B07 ctx %d rejected: %+v", context, report.Errors)
			}
			if report.RDRAM.MarginToPhysicalBytes <= 0 || report.RDRAM.MarginToStretchBytes <= 0 {
				t.Fatalf("unexpected B07 margins: %+v", report.RDRAM)
			}
		})
	}
}

func TestOutputBufferGrowthAndOmissionFlip(t *testing.T) {
	eightK, err := outputBufferRequirements(8192, 128)
	if err != nil {
		t.Fatal(err)
	}
	thirtyTwoK, err := outputBufferRequirements(32768, 128)
	if err != nil {
		t.Fatal(err)
	}
	var smallOutput, largeOutput int64
	for i := 0; i < 3; i++ {
		smallOutput += eightK[i].RequiredBytes
		largeOutput += thirtyTwoK[i].RequiredBytes
	}
	if delta := largeOutput - smallOutput; delta != 262144 {
		t.Fatalf("8K to 32K output-region delta = %d B, want 262144 B", delta)
	}
	if eightK[3].RequiredBytes != thirtyTwoK[3].RequiredBytes || eightK[4].RequiredBytes != thirtyTwoK[4].RequiredBytes {
		t.Fatalf("fixed guards/factor workspace changed with vocab: 8K=%+v 32K=%+v", eightK[3:], thirtyTwoK[3:])
	}

	layout := b07LayoutForContext(t, 128)
	layout.Model.VocabSize = 8192
	removeOutputRegions(&layout)
	base := int64(8249984)
	fillerBytes := base - layout.RDRAM.ExtentBytes
	if fillerBytes <= 0 || fillerBytes%rdramAlignment != 0 {
		t.Fatalf("invalid filler size %d from current extent %d", fillerBytes, layout.RDRAM.ExtentBytes)
	}
	layout.RDRAM.Regions = append(layout.RDRAM.Regions, LayoutRegion{
		ID: "stretch_fixture_fill", OffsetBytes: layout.RDRAM.ExtentBytes,
		SizeBytes: fillerBytes, ReservedBytes: fillerBytes, AlignmentBytes: rdramAlignment,
		BufferCount: 1, Role: "placeholder", Basis: "output omission boundary fixture",
		LivePhases: append([]string(nil), expectedLivePhases...),
	})
	layout.RDRAM.ExtentBytes = base
	withoutOutputs := cloneLayout(t, layout)
	appendOutputRegions(t, &layout)
	withoutReport := CheckLayoutV1(withoutOutputs)
	fullReport := CheckLayoutV1(layout)
	if withoutReport.RDRAM.MarginToStretchBytes <= 0 {
		t.Fatalf("fixture without output buffers should appear to fit stretch: %+v", withoutReport.RDRAM)
	}
	if fullReport.RDRAM.MarginToStretchBytes >= 0 || !issueCodes(fullReport)["rdram_over_stretch"] {
		t.Fatalf("explicit output regions should turn the stretch pass into a fail: %+v", fullReport)
	}
	if issueCodes(withoutReport)["output_region_missing"] == false {
		t.Fatalf("omitting output regions did not fail validation: %+v", withoutReport.Errors)
	}
}

func TestInjectedFaultFixturesHaveDistinctNamedErrors(t *testing.T) {
	base := b07LayoutForContext(t, 256)
	faults := []struct {
		name   string
		code   string
		mutate func(*DeploymentLayoutV1)
	}{
		{"overlap", "region_overlap", func(layout *DeploymentLayoutV1) {
			regionByID(layout, "factor_intermediates").OffsetBytes = 0
		}},
		{"off_by_one_physical_overrun", "physical_overrun", func(layout *DeploymentLayoutV1) {
			physical := rdramTierBytes("rdram_physical")
			layout.RDRAM.Regions = append(layout.RDRAM.Regions, LayoutRegion{
				ID: "overrun_probe", OffsetBytes: physical - 63, SizeBytes: 64,
				ReservedBytes: 64, AlignmentBytes: rdramAlignment, BufferCount: 1,
				Role: "placeholder", Basis: "off-by-one physical overrun fixture",
				LivePhases: append([]string(nil), expectedLivePhases...),
			})
			layout.RDRAM.ExtentBytes = physical + 1
		}},
		{"misalignment", "region_misaligned", func(layout *DeploymentLayoutV1) {
			regionByID(layout, "stack").OffsetBytes++
		}},
		{"kv_undersize", "kv_undersized", func(layout *DeploymentLayoutV1) {
			layout.KVCache.CommittedBytes--
		}},
		{"chunk_larger_than_buffer", "dma_chunk_exceeds_buffer", func(layout *DeploymentLayoutV1) {
			layout.DMA.Plans[0].ChunkBytes = layout.DMA.Plans[0].BufferStrideBytes + rdramAlignment
		}},
		{"total_over_stretch", "rdram_over_stretch", func(layout *DeploymentLayoutV1) {
			last := &layout.RDRAM.Regions[len(layout.RDRAM.Regions)-1]
			delta := rdramTierBytes("rdram_stretch") + rdramAlignment - layout.RDRAM.ExtentBytes
			delta = ((delta + rdramAlignment - 1) / rdramAlignment) * rdramAlignment
			last.SizeBytes += delta
			last.ReservedBytes += delta
			layout.RDRAM.ExtentBytes += delta
		}},
	}
	seen := make(map[string]bool, len(faults))
	for _, fault := range faults {
		t.Run(fault.name, func(t *testing.T) {
			layout := cloneLayout(t, base)
			fault.mutate(&layout)
			report := CheckLayoutV1(layout)
			if report.Valid || !issueCodes(report)[fault.code] {
				t.Fatalf("fault %s did not produce named error %s: %+v", fault.name, fault.code, report.Errors)
			}
			if seen[fault.code] {
				t.Fatalf("fault error code %s was not distinct", fault.code)
			}
			seen[fault.code] = true
		})
	}
}

func regionByID(layout *DeploymentLayoutV1, id string) *LayoutRegion {
	for i := range layout.RDRAM.Regions {
		if layout.RDRAM.Regions[i].ID == id {
			return &layout.RDRAM.Regions[i]
		}
	}
	panic("missing fixture region " + id)
}

func TestLayoutJSONHighWaterDeltaAndExitCodes(t *testing.T) {
	layout := b07LayoutForContext(t, 128)
	data, err := json.Marshal(layout)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "layout.json")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	measured := CheckLayoutV1(layout).RDRAM.PredictedBytes - 671824
	var stdout, stderr bytes.Buffer
	code := runLayout([]string{path, "--measured", fmt.Sprint(measured), "--json"}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("valid JSON layout returned %d, stderr=%s json=%s", code, stderr.String(), stdout.String())
	}
	var report LayoutReport
	if err := json.Unmarshal(stdout.Bytes(), &report); err != nil {
		t.Fatalf("--json output is not JSON: %v; output=%s", err, stdout.String())
	}
	if !report.Valid || report.RDRAM.PredictedMinusMeasuredBytes == nil || *report.RDRAM.PredictedMinusMeasuredBytes != 671824 || report.RDRAM.SimulatorEstimateDeltaBytes == nil || *report.RDRAM.SimulatorEstimateDeltaBytes != 671824 {
		t.Fatalf("JSON high-water delta missing or wrong: %+v", report)
	}

	layout.RDRAM.ExtentBytes = rdramTierBytes("rdram_physical") + 1
	data, err = json.Marshal(layout)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	stdout.Reset()
	stderr.Reset()
	code = runLayout([]string{path, "--json"}, &stdout, &stderr)
	if code == 0 {
		t.Fatalf("invalid layout returned success: %s", stdout.String())
	}
	var failure LayoutReport
	if err := json.Unmarshal(stdout.Bytes(), &failure); err != nil {
		t.Fatalf("failed --json output is not JSON: %v; output=%s", err, stdout.String())
	}
	if failure.Valid || !issueCodes(failure)["physical_overrun"] {
		t.Fatalf("invalid JSON result lacks named physical-overrun error: %+v", failure)
	}
	if strings.TrimSpace(stderr.String()) != "" {
		t.Fatalf("JSON mode wrote non-JSON stderr: %s", stderr.String())
	}
}

func TestLayoutSchemaRejectsUnknownRootAndMissingRequiredFields(t *testing.T) {
	layout := b07LayoutForContext(t, 128)
	data, err := json.Marshal(layout)
	if err != nil {
		t.Fatal(err)
	}
	var root map[string]any
	if err := json.Unmarshal(data, &root); err != nil {
		t.Fatal(err)
	}
	root["unexpected"] = true
	data, _ = json.Marshal(root)
	_, issues := DecodeLayoutV1(data)
	if !hasIssue(issues, "schema_unknown") {
		t.Fatalf("unknown root key accepted: %+v", issues)
	}
	delete(root, "context_length")
	data, _ = json.Marshal(root)
	_, issues = DecodeLayoutV1(data)
	if !hasIssue(issues, "schema_required") {
		t.Fatalf("missing required root key accepted: %+v", issues)
	}
	root["context_length"] = layout.ContextLength
	root["deployment_fit"] = nil
	data, _ = json.Marshal(root)
	_, issues = DecodeLayoutV1(data)
	if !hasIssue(issues, "schema_type") {
		t.Fatalf("null boolean accepted for a required schema constant: %+v", issues)
	}
}

func hasIssue(issues []LayoutIssue, code string) bool {
	for _, issue := range issues {
		if issue.Code == code {
			return true
		}
	}
	return false
}
