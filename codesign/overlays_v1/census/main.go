// Command census reads the preserved L110 ELF/map and physical heap receipt.
// It does not build a ROM, access a console, or infer timing from the host.
package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"debug/dwarf"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
)

type Row struct {
	Group   string `json:"group"`
	Phase   string `json:"phase"`
	Section string `json:"section"`
	Input   string `json:"input_section_or_symbol"`
	Object  string `json:"object"`
	Address uint64 `json:"address"`
	Bytes   int64  `json:"bytes"`
	Locator string `json:"locator"`
}
type Field struct {
	Name   string `json:"name"`
	Offset int64  `json:"offset"`
	Bytes  int64  `json:"bytes"`
}
type Struct struct {
	Bytes  int64   `json:"bytes"`
	Fields []Field `json:"fields"`
}
type Allocation struct {
	Name   string `json:"name"`
	Bytes  int64  `json:"bytes"`
	Class  string `json:"class"`
	Source string `json:"source"`
}
type Artifact struct {
	Path   string `json:"path"`
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

func check(e error) {
	if e != nil {
		panic(e)
	}
}
func require(ok bool, msg string) {
	if !ok {
		panic(msg)
	}
}
func read(path string) []byte { b, e := os.ReadFile(path); check(e); return b }
func digest(b []byte) string  { h := sha256.Sum256(b); return hex.EncodeToString(h[:]) }
func artifact(path string) Artifact {
	f, e := os.Open(path)
	check(e)
	defer f.Close()
	h := sha256.New()
	n, e := io.Copy(h, f)
	check(e)
	return Artifact{path, hex.EncodeToString(h.Sum(nil)), n}
}
func decode(path string) map[string]any {
	var m map[string]any
	check(json.Unmarshal(read(path), &m))
	return m
}
func num(x string) int64 { n, e := strconv.ParseInt(x, 0, 64); check(e); return n }
func writeJSON(path string, x any) {
	b, e := json.MarshalIndent(x, "", "  ")
	check(e)
	b = append(b, '\n')
	check(os.WriteFile(path, b, 0644))
}
func run(dir, name string, args ...string) []byte {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	c := exec.CommandContext(ctx, name, args...)
	c.Dir = dir
	var errout bytes.Buffer
	c.Stderr = &errout
	b, e := c.Output()
	if e != nil {
		panic(fmt.Sprintf("%s failed: %v: %s", name, e, errout.String()))
	}
	return b
}
func classify(obj, section string) (string, string) {
	switch {
	case strings.Contains(obj, "rsp_scaled_i4.o"), strings.Contains(obj, "rsp_attention_kv.o"), strings.Contains(obj, "(rsp_queue.o)"), strings.Contains(obj, "(rsp_crash.o)"):
		return "rsp_images", "resident-hot"
	case strings.Contains(obj, "crash_recovery.o"), strings.Contains(obj, "sc64aux.o"):
		return "crash_recovery_watchdog", "resident-hot"
	case strings.HasPrefix(section, ".bss.ref_q6"), strings.HasPrefix(section, ".bss.kref"), strings.HasPrefix(section, ".bss.vref"), section == ".text.cpu_gemv", section == ".text.cpu_key", section == ".text.cpu_val", strings.HasPrefix(section, ".rodata.e_cpu_backend"):
		return "diagnostics_calibration", "calibration"
	case section == ".text.load_asset", strings.HasPrefix(section, ".text.e_model_load"), strings.HasPrefix(section, ".rodata.e_model_load"), section == ".text.e_model_set_engram_tables":
		return "model_boot", "boot"
	case strings.Contains(obj, "e2e_core.o"):
		return "model_hot", "resident-hot"
	case strings.Contains(obj, "main.o") && (strings.HasPrefix(section, ".text.rsp_") || strings.HasPrefix(section, ".text.n64_cart_read") || strings.HasPrefix(section, ".text.clock_read") || strings.HasPrefix(section, ".text.guards_ok")):
		return "model_hot", "resident-hot"
	case strings.Contains(obj, "main.o"), strings.Contains(obj, "hardware_telemetry.o"):
		return "diagnostics_harness_control", "resident-hot/mixed"
	case strings.Contains(obj, "(console.o)"), strings.Contains(obj, "(graphics.o)"), strings.Contains(obj, "(sprite.o)"), strings.Contains(obj, "(display.o)"), strings.Contains(obj, "(surface.o)"):
		return "libdragon_text_graphics", "resident-hot/crash-reachable"
	case strings.Contains(obj, "libdragon.a"):
		return "libdragon_runtime", "resident-hot/mixed"
	default:
		return "libc_libm_system", "resident-hot/mixed"
	}
}

// Read only the linked memory map, excluding all discarded sections and debug.
func mapRows(path string, ef *elf.File) []Row {
	root := regexp.MustCompile(`^(\.\S+)\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)`)
	input := regexp.MustCompile(`^ (\.\S+)(?:\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)\s+(\S.*))?$`)
	cont := regexp.MustCompile(`^\s+0x([0-9a-fA-F]+)\s+0x([0-9a-fA-F]+)\s+(\S.*)$`)
	active := false
	outsec, pending := "", ""
	var rows []Row
	covered := map[string][]bool{}
	for _, s := range ef.Sections {
		if s.Flags&elf.SHF_ALLOC != 0 && s.Size > 0 {
			covered[s.Name] = make([]bool, s.Size)
		}
	}
	for i, line := range strings.Split(string(read(path)), "\n") {
		if line == "Linker script and memory map" {
			active = true
			continue
		}
		if !active {
			continue
		}
		if m := root.FindStringSubmatch(line); m != nil {
			outsec = m[1]
			pending = ""
			continue
		}
		if covered[outsec] == nil {
			continue
		}
		m := input.FindStringSubmatch(line)
		name, addr, size, obj := "", "", "", ""
		if m != nil {
			name = m[1]
			if m[2] == "" {
				pending = name
				continue
			}
			addr, size, obj = m[2], m[3], m[4]
		} else if m := cont.FindStringSubmatch(line); m != nil && pending != "" {
			name, addr, size, obj = pending, m[1], m[2], m[3]
		} else {
			continue
		}
		pending = ""
		if !strings.HasSuffix(obj, ".o") && !strings.HasSuffix(obj, ".o)") {
			continue
		}
		a, n := uint64(num("0x"+addr)), num("0x"+size)
		if n == 0 {
			continue
		}
		s := ef.Section(outsec)
		require(a >= s.Addr && a+uint64(n) <= s.Addr+s.Size, "map contribution outside ELF section")
		for j := a - s.Addr; j < a-s.Addr+uint64(n); j++ {
			require(!covered[outsec][j], "overlapping map contributions")
			covered[outsec][j] = true
		}
		obj = filepath.Base(obj)
		g, p := classify(obj, name)
		rows = append(rows, Row{g, p, outsec, name, obj, a, n, fmt.Sprintf("e2e_decoder_v1.map:%d", i+1)})
	}
	// Account for all linker fill, synthetic records and section alignment.
	for _, s := range ef.Sections {
		c := covered[s.Name]
		for i := 0; i < len(c); {
			if c[i] {
				i++
				continue
			}
			j := i
			for j < len(c) && !c[j] {
				j++
			}
			rows = append(rows, Row{"linker_padding_metadata", "resident-hot", s.Name, "linker fill/generated", "linker", s.Addr + uint64(i), int64(j - i), "ELF section minus mapped input contributions"})
			i = j
		}
	}
	sort.Slice(rows, func(i, j int) bool { return rows[i].Address < rows[j].Address })
	return rows
}

func types(ef *elf.File) map[string]Struct {
	d, e := ef.DWARF()
	check(e)
	r := d.Reader()
	out := map[string]Struct{}
	for {
		x, e := r.Next()
		check(e)
		if x == nil {
			break
		}
		if x.Tag != dwarf.TagTypedef {
			continue
		}
		n, _ := x.Val(dwarf.AttrName).(string)
		if n != "e_model" && n != "e_state" {
			continue
		}
		t, e := d.Type(x.Offset)
		check(e)
		td, ok := t.(*dwarf.TypedefType)
		if !ok {
			continue
		}
		s, ok := td.Type.(*dwarf.StructType)
		if !ok {
			continue
		}
		v := Struct{Bytes: s.Size()}
		for _, f := range s.Field {
			v.Fields = append(v.Fields, Field{f.Name, f.ByteOffset, f.Type.Size()})
		}
		out[n] = v
	}
	require(len(out) == 2, "missing target DWARF structs")
	return out
}

func main() {
	base := flag.String("assets", "/Volumes/NVM/Tensor64-Private/working/t64q1/e2e_L110_v1", "preserved build/capture directory")
	repo := flag.String("repo", "/Volumes/NVM/AI_Coding_Projects/Tensor64", "canonical source repository")
	calc := flag.String("calculator", "/Volumes/NVM/AI_Agent_Runtime/tmp/T21-t64calc/t64calc", "existing t64calc executable")
	out := flag.String("output", ".", "output directory")
	flag.Parse()
	check(os.MkdirAll(*out, 0755))
	build := filepath.Join(*base, "build_v2")
	obj := filepath.Join(build, "build/obj")
	capture := filepath.Join(*base, "hw_run_engram_v2")
	m := decode(filepath.Join(capture, "manifest.json"))
	strict := decode(filepath.Join(capture, "e2e_strict.json"))
	heap := strict["heap"].(map[string]any)
	art := map[string]Artifact{}
	for k, p := range map[string]string{"elf": filepath.Join(obj, "e2e_decoder_v1.elf"), "captured_elf": filepath.Join(capture, "e2e_decoder_v1.elf"), "map": filepath.Join(obj, "e2e_decoder_v1.map"), "manifest": filepath.Join(capture, "manifest.json"), "strict": filepath.Join(capture, "e2e_strict.json"), "rom": filepath.Join(capture, "e2e_decoder_v1.z64"), "weights": filepath.Join(obj, "fsroot/weights.bin"), "prompts": filepath.Join(obj, "fsroot/prompts.bin"), "sram": filepath.Join(capture, "capture/telemetry.sav")} {
		art[k] = artifact(p)
	}
	for _, k := range []string{"elf", "captured_elf", "rom", "weights", "prompts"} {
		want := m[k+"_sha256"]
		if k == "captured_elf" {
			want = m["elf_sha256"]
		}
		require(art[k].SHA256 == want, k+" manifest digest mismatch")
	}
	require(art["rom"].SHA256 == strict["rom_sha256"], "strict ROM mismatch")
	require(art["sram"].SHA256 == strict["sram_sha256"], "strict SRAM mismatch")
	// The captured manifest records the pre-integration HEAD. Match source bytes,
	// not that HEAD, to the integration commit before citing the source.
	rev := strings.TrimSpace(string(run(*repo, "git", "rev-parse", "6aed37e7")))
	sourceMatches := map[string]string{}
	for p, h := range m["source_sha256"].(map[string]any) {
		if !strings.Contains(p, "/") {
			continue
		}
		b := run(*repo, "git", "show", rev+":"+p)
		require(digest(b) == h, "source mismatch: "+p)
		sourceMatches[p] = rev
	}
	ef, e := elf.Open(art["elf"].Path)
	check(e)
	defer ef.Close()
	require(ef.Machine == elf.EM_MIPS && ef.Class == elf.ELFCLASS32, "wrong target ELF")
	rows := mapRows(art["map"].Path, ef)
	ts := types(ef)
	sections := map[string]int64{}
	groups := map[string]map[string]int64{}
	objects := map[string]map[string]int64{}
	var static int64
	for _, s := range ef.Sections {
		if s.Flags&elf.SHF_ALLOC != 0 {
			sections[s.Name] = int64(s.Size)
			static += int64(s.Size)
		}
	}
	for _, r := range rows {
		if groups[r.Group] == nil {
			groups[r.Group] = map[string]int64{}
		}
		groups[r.Group][r.Section] += r.Bytes
		if objects[r.Object] == nil {
			objects[r.Object] = map[string]int64{}
		}
		objects[r.Object][r.Section] += r.Bytes
	}
	var bssEnd uint64
	syms, e := ef.Symbols()
	check(e)
	var symbols []map[string]any
	for _, s := range syms {
		if s.Name == "__bss_end" {
			bssEnd = s.Value
		}
		if s.Size > 0 && s.Value >= 0x80000000 && s.Value < 0x80800000 {
			symbols = append(symbols, map[string]any{"name": s.Name, "address": s.Value, "bytes": s.Size, "section": ef.Sections[s.Section].Name})
		}
	}
	imageSpan := int64(bssEnd - 0x80000000)
	gaps := imageSpan - static
	require(gaps >= 0, "negative image gaps")
	peak := num(heap["rdram_accounted_highwater_bytes"].(string))
	heapUsed := num(heap["heap_peak_used_bytes"].(string))
	reserved := num(heap["nonheap_reserved_bytes"].(string))
	stack := reserved - imageSpan
	require(stack == 65536, "unexpected stack reservation")
	require(peak == reserved+heapUsed, "heap reconciliation failed")
	rom := read(art["rom"].Path)
	tableOffset := int(m["engram_tables_rom_offset"].(float64))
	tableBytes := int(m["engram_tables_bytes"].(float64))
	table := rom[tableOffset : tableOffset+tableBytes]
	require(digest(table) == m["engram_tables_sha256"], "compact table digest mismatch")
	mapBytes := int64(binary.BigEndian.Uint32(table[256:260])) * 8
	var dynamic []Allocation
	add := func(n string, b int64, c, s string) { dynamic = append(dynamic, Allocation{n, b, c, s}) }
	add("weights_blob", (art["weights"].Bytes+63)&^63, "ANALYTIC", "main.c:load_asset; actual weights.bin rounded to 64")
	add("prompt_ids", (art["prompts"].Bytes+63)&^63, "ANALYTIC", "main.c:load_asset; pretokenized prompts.bin rounded to 64")
	for _, n := range []string{"e_model", "e_state"} {
		add(n, ts[n].Bytes, "ANALYTIC", "target ELF DWARF sizeof("+n+"); main.c memalign(64)")
	}
	add("rsp_raw_output_and_guards", 65536+128, "ANALYTIC", "main.c:DOT_BYTES + 2*GUARD_BYTES")
	add("engram_compact_address_map", mapBytes, "ANALYTIC", "main.c:engram_map_init; count from digest-verified ROM table header")
	// Validate the request constants in this exact linked executable. These are
	// allocations inside rspq_init even though the workload never renders RDP.
	text, e := ef.Section(".text").Data()
	check(e)
	for a, word := range map[uint64]uint32{0x80020cf0: 0x24050200, 0x80020d18: 0x24050080, 0x80020d58: 0x3c040001, 0x80020d5c: 0x3c040001} {
		i := a - ef.Section(".text").Addr
		require(binary.BigEndian.Uint32(text[i:i+4]) == word, "rspq allocation instruction changed")
	}
	add("rspq_lowpri_double_queue", 2*512*4, "ANALYTIC", "ELF rspq_init 0x80020cf0: 512 words; rspq_init_context: two malloc_uncached requests")
	add("rspq_highpri_double_queue", 2*128*4, "ANALYTIC", "ELF rspq_init 0x80020d18: 128 words; rspq_init_context: two malloc_uncached requests")
	add("rspq_rdp_double_buffer", 2*65536, "ANALYTIC", "ELF rspq_init 0x80020d54..0x80020d64: two malloc_uncached(65536) requests")
	var known int64
	for _, a := range dynamic {
		known += a.Bytes
	}
	residual := heapUsed - known
	require(residual >= 0, "negative heap residual")
	add("runtime_heap_and_allocator_residual", residual, "PHYS-minus-ANALYTIC", "measured heap peak minus named requests; remaining libc/DFS/alignment/allocator costs not individually instrumented")
	require(residual*100 < peak, "independent named-byte reconstruction exceeds 1% residual")
	weightBlob := read(art["weights"].Path)
	require(string(weightBlob[:8]) == "T64E2E02", "unexpected weights format")
	var names []string
	for l := 0; l < 3; l++ {
		for _, m := range []string{"wq", "wk", "wv", "wo", "wg", "wu", "wd"} {
			for _, p := range []string{"codes", "scales"} {
				names = append(names, fmt.Sprintf("L%d.%s.%s", l, m, p))
			}
		}
	}
	for _, m := range []string{"emb", "head_a", "head_b", "engram_k_proj", "engram_v_proj"} {
		names = append(names, m+".codes", m+".scales")
	}
	names = append(names, "attn_norm", "ffn_norm", "final_norm", "step_embed", "rope_cos", "rope_sin", "engram_h_norm", "engram_k_norm")
	require(int(binary.BigEndian.Uint32(weightBlob[8:12])) == len(names), "unexpected weight directory")
	var weightEntries []map[string]any
	for i, n := range names {
		off := binary.BigEndian.Uint32(weightBlob[16+i*8 : 20+i*8])
		size := binary.BigEndian.Uint32(weightBlob[20+i*8 : 24+i*8])
		require(uint64(off)+uint64(size) <= uint64(len(weightBlob)), "weight entry out of bounds")
		weightEntries = append(weightEntries, map[string]any{"name": n, "offset": off, "bytes": size, "source": "weights.bin directory entry; ENTRY_NAMES_V2 at matched source revision"})
	}
	var frozen int64
	for _, r := range rows {
		if r.Group == "model_hot" || r.Group == "crash_recovery_watchdog" || r.Group == "rsp_images" {
			frozen += r.Bytes
		}
	}
	upper := imageSpan - frozen
	require(upper < 262144, "no-go upper bound no longer holds; review plan")
	phase := map[string]int64{}
	for _, r := range rows {
		if r.Phase == "boot" || r.Phase == "calibration" {
			phase[r.Phase] += r.Bytes
		}
	}
	largest := (max(phase["boot"], phase["calibration"]) + 63) &^ 63
	gross := phase["boot"] + phase["calibration"]
	// Reconstruct the selected successful RSP backend's overlay-ID sequence.
	var commands []string
	emit := func(n string, k int) {
		for i := 0; i < k; i++ {
			commands = append(commands, n)
		}
	}
	for r := 0; r < 4; r++ {
		for l := 0; l < 3; l++ {
			emit("scaled", 1)
			if r == 0 {
				emit("scaled", 2)
			}
			emit("kv", 16)
			emit("scaled", 4)
			if r == 0 && l == 0 {
				emit("scaled", 2)
			}
		}
	}
	emit("scaled", 2)
	switches := 0
	last := "scaled"
	for _, n := range commands {
		if n != last {
			switches++
		}
		last = n
	}
	var rsp []map[string]any
	for _, n := range []string{"rsp_scaled_i4", "rsp_attention_kv"} {
		p := filepath.Join(obj, n+".elf")
		f, e := elf.Open(p)
		check(e)
		text, data, bss := f.Section(".text").Size, f.Section(".data").Size, f.Section(".bss").Size
		ss, e := f.Symbols()
		check(e)
		sm := map[string]uint64{}
		for _, s := range ss {
			sm[s.Name] = s.Value
		}
		rsp = append(rsp, map[string]any{"name": n, "artifact": artifact(p), "imem_image_bytes": text, "dmem_initialized_image_bytes": data, "dmem_bss_bytes": bss, "rdram_source_image_bytes": text + data, "common_imem_prefix_bytes": sm["_ovl_text_start"] - 0xa4001000, "common_dmem_prefix_bytes": sm["_ovl_data_start"] - 0xa4000000, "saved_state_bytes": sm["_RSPQ_SAVED_STATE_END"] - sm["_RSPQ_SAVED_STATE_START"], "note": "ELF images include rspq common prefixes and saved state; maxima apply per overlay, never sum into 4KiB; saved state already lies within RDRAM source image"})
		check(f.Close())
	}
	writeJSON(filepath.Join(*out, "census.json"), map[string]any{
		"schema": "tensor64-resident-census-v1", "target": "L110 hw_run_engram_v2 (8192 vocab, ctx128, ffn1024, 3 layers x4 loops); historical baseline, not current T-13 16K",
		"manifest_build_sha": m["commit_sha"], "matched_source_sha": rev, "verified_source_files": sourceMatches, "rom_build_id": m["rom_build_id"], "artifacts": art,
		"elf_sections": sections, "linked_input_sections": rows, "per_object_sections": objects, "per_group_sections": groups, "target_structs": ts, "symbols": symbols,
		"reconciliation":   map[string]any{"elf_allocated_bytes": static, "inter_section_and_vector_gaps_bytes": gaps, "image_span_bytes": imageSpan, "stack_reserved_bytes": stack, "nonheap_bytes": reserved, "heap_peak_bytes": heapUsed, "named_heap_requests_bytes": known, "unattributed_runtime_heap_bytes": residual, "named_reconstructed_highwater_bytes": reserved + known, "named_reconstruction_error_fraction": float64(residual) / float64(peak), "highwater_bytes": peak, "error_bytes": peak - reserved - heapUsed, "instrumentation": "197 post-token samples; allocator use, not stack high-water or transient allocation trace"},
		"heap_allocations": dynamic, "weight_blob_entries": weightEntries, "absent_groups": map[string]any{"tokenizer_encode": 0, "tokenizer_decode": 0, "markdown_renderer": 0, "menu": 0}, "absence_basis": "all linked input sections and symbols inventoried; prompts are already token IDs; token IDs/CRCs are logged, no project text renderer linked",
		"rsp_images": rsp, "rsp_switches": map[string]any{"class": "ANALYTIC", "commands_per_successful_decode_token": len(commands), "overlay_id_transitions_per_steady_token": switches, "physical_switch_counter_available": false, "schedule": "per layer: scaled Q (+K,V on loop0), kv key/val x8 heads, scaled O/G/U/D; +2 Engram GEMVs; +2 head GEMVs", "extra_cpu_dso_switches_in_decode": 0},
		"overlay_decision": map[string]any{"verdict": "NO-GO", "threshold_bytes": 262144, "generous_static_recovery_upper_bound_bytes": upper, "bound_definition": "entire ELF image span minus only identified model-hot, crash/AUX and RSP source images; generously treats all remaining runtime, harness, graphics and padding as recoverable, with zero loader cost", "phase_candidates_bytes": phase, "phase_sum_bytes": gross, "logical_shared_region_payload_bytes": largest, "shared_region_net_before_loader_bytes": gross - largest, "steady_decode_release_upper_bytes": gross, "net_guaranteed_bytes": 0, "reason": "even the generous static recovery bound is below 256 KiB; no DSO implementation or claimed speedup"},
	})
	// Turn both the generous bound and the narrower phase candidates into explicit
	// stretch-tier ledgers using the existing calculator, preserving its receipts.
	var receipts []map[string]any
	for _, c := range []struct {
		name  string
		saved int64
	}{{"baseline", 0}, {"shared_phase_region", gross - largest}, {"all_phase_modules_closed", gross}, {"generous_bound", upper}} {
		available := int64(8357228) - peak + c.saved
		// L110: 3 layers * 2 KV heads * (K,V) * (64 int8 + float scale).
		// Include context-sized workspace, token history and both ROM-loaded
		// FP16 and e_model FP32 copies of RoPE tables, not just the KV arrays.
		kvBytes := int64(3*2*2*(64+4) + 8*2 + 8*4 + 4 + 32*2*(2+4))
		extraCtx := available / kvBytes
		// The selected backend requires cols % 64 == 0, hence rank increments
		// are 64, plus h_mid FP32 and q6_mid int32 storage for each extra rank.
		rank8 := int64((512+8192)*64*258/512 + 64*8)
		rankGroups := available / rank8
		for _, kind := range []string{"head_rank", "kv_context", "engram_rows", "expert"} {
			unit, count := int64(0), int64(0)
			switch kind {
			case "head_rank":
				unit, count = rank8, rankGroups
			case "kv_context":
				unit, count = kvBytes, extraCtx
			case "engram_rows":
				unit, count = 66, available/66
			case "expert":
				unit = 3 * 512 * 1024 * 258 / 512
				count = available / unit
			}
			alloc := []Allocation{{Name: "L110 measured highwater less hypothesized saving", Bytes: peak - c.saved, Class: "ANALYTIC"}, {Name: kind + " incremental capacity", Bytes: unit * count, Class: "ANALYTIC"}}
			ledgerPath := filepath.Join(*out, c.name+"_"+kind+".json")
			writeJSON(ledgerPath, alloc)
			b := run(*repo, *calc, "ledger", ledgerPath)
			var result map[string]any
			check(json.Unmarshal(b, &result))
			require(result["total"] != nil, "bad calculator ledger shape")
			receipts = append(receipts, map[string]any{"scenario": c.name, "saved_bytes": c.saved, "kind": kind, "unit_bytes": unit, "units_that_fit_stretch": count, "additional_units_from_saving": count - (8357228-peak)/unit, "unit_definition": map[string]string{"head_rank": "64 additional head ranks at V8192 D512, tiled INT4+Q15 plus FP32/int32 head workspace", "kv_context": "1 added position: 816B KV + 48B attention workspace + 4B token history + 384B FP16/FP32 RoPE copies", "engram_rows": "one 66-byte INT8+FP16 Engram row, hypothetical RDRAM row-cache slot", "expert": "one 1024-wide gated FFN expert at D512, tiled INT4+Q15 weights only; excludes new router metadata"}[kind], "ledger": filepath.Base(ledgerPath), "calculator_argv": []string{"t64calc", "ledger", filepath.Base(ledgerPath)}, "result": result})
		}
	}
	writeJSON(filepath.Join(*out, "capacity.json"), map[string]any{"class": "ANALYTIC", "calculator": artifact(*calc), "stretch_bytes": 8357228, "baseline_headroom_bytes": 8357228 - peak, "receipts": receipts, "limits": "alternatives, not simultaneous allocations; memory arithmetic only, no quality, executable geometry, transient-fit or throughput claim; cart/SD rows and streamed experts do not consume one full resident RDRAM row/expert"})
	fmt.Printf("HWM=%d; static=%d; stack=%d; named heap=%d; residual=%d; generous bound=%d; phases=%v; steady RSP transitions=%d; NO-GO\n", peak, imageSpan, stack, known, residual, upper, phase, switches)
}
