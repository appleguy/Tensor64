package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strconv"
)

// EmitB07 emits the existing B07 example profile plus the five output allocations
// required by the checker. It creates no ROM, inference job or hardware activity.
func EmitB07(context int64) (DeploymentLayoutV1, error) {
	if context != 128 && context != 256 {
		return DeploymentLayoutV1{}, fmt.Errorf("B07 context must be 128 or 256")
	}
	l := DeploymentLayoutV1{
		SchemaVersion: layoutVersion, EvidenceClass: "HOST_SYNTHETIC", DataStatus: "UNCLEAN", DeploymentFit: false, ContextLength: context,
		Limitations:      []string{"Synthetic placeholders; actual decoder, trained assets and full state inventory absent", "Stack/heap/runtime high-water and journal metadata sufficiency unmeasured", "No physical run, DMA completion trace, inference, throughput or quality evidence", "Synthetic reservations do not reconcile or supersede the SCO-303 A2-anchored warning"},
		UncleanResiduals: []string{"178 train / 4 validation legacy locked-evaluation hits unresolved", "297 train / 2 selection lexical candidates excluded without independent disposition", "semantic, near-duplicate, source-family and SFT all-turn scans incomplete", "never train on or score lockbox"},
		Model:            LayoutModel{ModelID: "sco303_synthetic", DModel: 512, VocabSize: 16384, HeadRank: 128, NGroups: 5, NPhysicalLayers: 2, Loops: 2, KVShareLoops: true, NKVHeads: 2, HeadDim: 64, MaxSeqLen: 512},
		KVCache:          LayoutKVCache{Layers: 10, Rings: 20, Heads: 2, HeadDim: 64, CodeBytes: 1, ScaleBytes: 4, ScaleGroupElements: 64, BytesPerRingRow: 136, BytesPerPosition: 2720, ContextLength: context, CommittedBytes: 2720 * context, MaxStagedSteps: 8, StagedBytes: 21760, UndoBytes: 21760, UndoPolicy: "copied_payload"},
		RDRAM:            LayoutRDRAM{BaseAddress: 0x80000000, PhysicalBytes: rdramTierBytes("rdram_physical"), SafetyLimitBytes: rdramTierBytes("rdram_strict")},
		ROM:              LayoutROM{BaseAddress: 0x10000000, PrefixBytes: 1048576, SaveReservedBytes: 131072, ImagePlusSaveLimit: romLimitBytes, ExcludedWindows: []LayoutROMWindow{{ID: "usb", OffsetBytes: usbWindowStartBytes, SizeBytes: usbWindowEndBytes - usbWindowStartBytes}}},
		DMA:              LayoutDMA{Engine: "PI", AlignmentBytes: 8, MaxChunkBytes: 65536, Execution: "serial_complete_before_reuse", CacheProtocol: expectedCacheProtocol, AddressRule: expectedAddressRule, TailRule: expectedTailRule},
	}
	reserve := func(id string, size, count int64, role, basis string) {
		offset, _ := safeAlign(l.RDRAM.ExtentBytes, 64)
		reserved, _ := safeAlign(size, count*64)
		l.RDRAM.Regions = append(l.RDRAM.Regions, LayoutRegion{ID: id, OffsetBytes: offset, SizeBytes: size, ReservedBytes: reserved, AlignmentBytes: 64, BufferCount: count, Role: role, Basis: basis, LivePhases: append([]string(nil), expectedLivePhases...)})
		l.RDRAM.ExtentBytes = offset + reserved
	}
	reserve("runtime", 524288, 1, "runtime", "Synthetic ELF must link inside this reservation")
	for _, r := range []struct {
		id          string
		size, count int64
	}{
		{"resident_weights", 163840, 1}, {"stack", 131072, 1}, {"heap", 131072, 1}, {"framebuffer", 153600, 1}, {"tokenizer_work", 16384, 1}, {"activations", 125952, 1}, {"core_stream", 2625408, 2}, {"expert_bank", 495360, 1}, {"engram_work", 189440, 1}, {"pi_input", 512, 1}, {"head_stream", 65536, 1}, {"sd_stage", 65536, 1}, {"journal_metadata", 8192, 1}, {"other_state", 65536, 1},
	} {
		reserve(r.id, r.size, r.count, "placeholder", "SCO-303 explicit placeholder; sufficiency unproven")
	}
	reserve("kv_committed", l.KVCache.CommittedBytes, 1, "kv", "Derived KV codes and per-head group scales")
	reserve("journal_stage", l.KVCache.StagedBytes, 1, "journal", "Derived staged K/V payload only")
	reserve("journal_undo", l.KVCache.UndoBytes, 1, "journal", "Derived copied undo K/V payload only")
	outputs, _ := outputBufferRequirements(l.Model.VocabSize, l.Model.HeadRank)
	for _, o := range outputs {
		reserve(o.Region, o.RequiredBytes, 1, "placeholder", "study-v2 MEMORY_AUDIT section 4 output contract")
	}
	l.ROM.Assets = []LayoutAsset{{ID: "embedding", SizeBytes: 4456448, DestinationRegion: "pi_input"}, {ID: "head", SizeBytes: 1089792, DestinationRegion: "head_stream"}, {ID: "opaque_weights", SizeBytes: 58700032, DestinationRegion: "core_stream"}, {ID: "decode_table", SizeBytes: 169634, DestinationRegion: "pi_input"}}
	regions := map[string]LayoutRegion{}
	for _, r := range l.RDRAM.Regions {
		regions[r.ID] = r
	}
	cursor := l.ROM.PrefixBytes
	for _, a := range l.ROM.Assets {
		r := regions[a.DestinationRegion]
		stride := r.ReservedBytes / r.BufferCount
		chunk := min(l.DMA.MaxChunkBytes, stride)
		var consumed int64
		for part := 0; consumed < a.SizeBytes; part++ {
			cursor, _ = safeAlign(cursor, 64)
			if cursor >= usbWindowStartBytes && cursor < usbWindowEndBytes {
				cursor = usbWindowEndBytes
			}
			limit := romLimitBytes
			if cursor < usbWindowStartBytes {
				limit = usbWindowStartBytes
			}
			size := min(a.SizeBytes-consumed, limit-cursor)
			if size <= 0 {
				return DeploymentLayoutV1{}, fmt.Errorf("B07 ROM exceeds capacity")
			}
			stored, _ := safeAlign(size, 8)
			id := fmt.Sprintf("%s_%d", a.ID, part)
			count := (stored + chunk - 1) / chunk
			l.ROM.Segments = append(l.ROM.Segments, LayoutSegment{ID: id, AssetID: a.ID, AssetOffsetBytes: consumed, OffsetBytes: cursor, SizeBytes: size, StoredBytes: stored, AlignmentBytes: 64})
			l.DMA.Plans = append(l.DMA.Plans, LayoutDMAPlan{SegmentID: id, DestinationRegion: a.DestinationRegion, ChunkBytes: chunk, ChunkCount: count, LastChunkBytes: stored - chunk*(count-1), BufferCount: r.BufferCount, BufferStrideBytes: stride})
			cursor += stored
			consumed += size
		}
	}
	l.ROM.ImageBytes, _ = safeAlign(cursor, 64)
	// Hash the explicit emitted profile before the digest, including output storage.
	profile, _ := json.Marshal(l)
	l.ConfigSHA256 = fmt.Sprintf("%x", sha256.Sum256(profile))
	if report := CheckLayoutV1(l); !report.Valid {
		return DeploymentLayoutV1{}, fmt.Errorf("B07 generated layout rejected: %+v", report.Errors)
	}
	return l, nil
}

func runEmitB07(args []string, stdout, stderr io.Writer) int {
	context := int64(128)
	output := ""
	fixture := false
	seen := map[string]bool{}
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--fixture" && !seen[arg] {
			fixture = true
			seen[arg] = true
			continue
		}
		if (arg != "--context" && arg != "--output") || i+1 >= len(args) || seen[arg] {
			fmt.Fprintln(stderr, "usage: t64calc emit-b07 [--context 128|256] [--fixture] [--output FILE.json]")
			return 2
		}
		seen[arg] = true
		i++
		if arg == "--output" {
			output = args[i]
		} else {
			n, err := strconv.ParseInt(args[i], 10, 64)
			if err != nil {
				fmt.Fprintln(stderr, "invalid B07 context")
				return 2
			}
			context = n
		}
	}
	l, err := EmitB07(context)
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}
	var value any = l
	if fixture {
		value = map[string]any{"id": fmt.Sprintf("good_b07_ctx%d_v1", context), "description": "Go B07 example with explicit output regions; HOST_SYNTHETIC, UNCLEAN, legacy-only coverage, deployment_fit false.", "expected": map[string]any{"schema": "PASS", "mechanical": "PASS_LEGACY_ONLY", "errors": []string{}, "rdram_high_water_bytes": l.RDRAM.ExtentBytes}, "layout": l}
	}
	// Sorted object keys match the fixture convention, including nested structs.
	encoded, _ := json.Marshal(value)
	decoder := json.NewDecoder(bytes.NewReader(encoded))
	decoder.UseNumber()
	if err := decoder.Decode(&value); err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}
	data, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}
	data = append(data, '\n')
	if output != "" {
		err = os.WriteFile(output, data, 0o600)
	} else {
		_, err = stdout.Write(data)
	}
	if err != nil {
		fmt.Fprintln(stderr, err)
		return 1
	}
	return 0
}
