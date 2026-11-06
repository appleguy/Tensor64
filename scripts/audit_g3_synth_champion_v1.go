// Audit the artifacts left by a failed x5v6 synthetic build. This is a byte
// inventory, NOT a deployment-layout contract or a measured runtime high-water.
// Usage: go run scripts/audit_g3_synth_champion_v1.go -build DIR -context 128
package main

import (
	"debug/elf"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
)

type allocation struct {
	Name  string `json:"name"`
	Bytes uint64 `json:"bytes"`
	Basis string `json:"basis"`
}

func align64(n uint64) uint64 { return (n + 63) &^ 63 }

func must(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func size(path string) uint64 {
	s, err := os.Stat(path)
	must(err)
	if !s.Mode().IsRegular() {
		must(fmt.Errorf("not a regular file: %s", path))
	}
	return uint64(s.Size())
}

func main() {
	build := flag.String("build", "", "x5v6 g5l2 build directory")
	ctx := flag.Int("context", 0, "128 or 256")
	flag.Parse()
	if *build == "" || (*ctx != 128 && *ctx != 256) {
		flag.Usage()
		os.Exit(2)
	}
	root, err := filepath.Abs(*build)
	must(err)
	f, err := elf.Open(filepath.Join(root, "x5v6_g5l2.elf"))
	must(err)
	defer f.Close()
	if f.Machine != elf.EM_MIPS || f.ByteOrder != binary.BigEndian {
		must(fmt.Errorf("expected big-endian MIPS ELF"))
	}
	syms, err := f.Symbols()
	must(err)
	var staticEnd uint64
	selected := map[string]any{}
	for _, s := range syms {
		if s.Name == "__bss_end" {
			staticEnd = s.Value & 0x1fffffff
		}
		if s.Name == "state" || s.Name == "model" || s.Name == "x5v6_router_weight" {
			selected[s.Name] = map[string]any{"offset_bytes": s.Value & 0x1fffffff, "size_bytes": s.Size}
		}
	}
	if staticEnd == 0 {
		must(fmt.Errorf("ELF has no __bss_end"))
	}
	mapPath := filepath.Join(root, "build/obj/e2e_decoder_v1.map")
	mapBytes, err := os.ReadFile(mapPath)
	must(err)
	match := regexp.MustCompile(`(?m)^\s*(0x[0-9a-fA-F]+)\s+__bss_end = \.`).FindSubmatch(mapBytes)
	if match == nil {
		must(fmt.Errorf("linker map has no __bss_end assignment"))
	}
	mapEnd, err := strconv.ParseUint(string(match[1]), 0, 64)
	must(err)
	if mapEnd&0x1fffffff != staticEnd {
		must(fmt.Errorf("ELF/map __bss_end mismatch"))
	}
	sections := []map[string]any{}
	buildID := ""
	for _, s := range f.Sections {
		if s.Flags&elf.SHF_ALLOC != 0 && s.Size != 0 {
			sections = append(sections, map[string]any{"name": s.Name, "type": s.Type.String(), "offset_bytes": s.Addr & 0x1fffffff, "size_bytes": s.Size})
		}
		if s.Name == ".rodata" {
			b, err := s.Data()
			must(err)
			buildID = string(regexp.MustCompile(`t64rom1:[A-Za-z0-9]+`).Find(b))
		}
	}
	if buildID == "" {
		must(fmt.Errorf("build identity absent from ELF rodata"))
	}
	fsroot := filepath.Join(root, "build/obj/fsroot")
	var slot uint64
	for g := 0; g < 5; g++ {
		path := filepath.Join(fsroot, fmt.Sprintf("x5v6_core_%d.bin", g))
		h := make([]byte, 64)
		in, err := os.Open(path)
		must(err)
		_, err = io.ReadFull(in, h)
		must(err)
		must(in.Close())
		if string(h[:8]) != "T64MOE01" || binary.BigEndian.Uint32(h[8:12]) != 2 || binary.BigEndian.Uint32(h[12:16]) != 10 {
			must(fmt.Errorf("unexpected MoE header: %s", path))
		}
		for l := 0; l < 2; l++ {
			p := 16 + 16*l
			n := uint64(binary.BigEndian.Uint32(h[p+4 : p+8]))
			en := uint64(binary.BigEndian.Uint32(h[p+12 : p+16]))
			if n+en > slot {
				slot = n + en
			}
		}
	}
	slot = align64(slot)
	resident := filepath.Join(fsroot, "x5_resident.bin")
	file, err := os.Open(resident)
	must(err)
	h := make([]byte, 64)
	_, err = io.ReadFull(file, h)
	must(err)
	must(file.Close())
	if string(h[:8]) != "T64X5R01" || binary.BigEndian.Uint32(h[8:12]) != 5 {
		must(fmt.Errorf("unexpected resident header"))
	}
	for i, want := range []uint32{16384 * 512 / 2, 16384 / 8 * 8 * 2, 512 * 4, uint32(*ctx) * 32 * 4, uint32(*ctx) * 32 * 4} {
		if got := binary.BigEndian.Uint32(h[20+8*i : 24+8*i]); got != want {
			must(fmt.Errorf("resident section %d: got %d bytes, expected %d for requested shape/context", i, got, want))
		}
	}
	denseBytes := uint64(binary.BigEndian.Uint32(h[20:24])) + uint64(binary.BigEndian.Uint32(h[28:32]))
	allocs := []allocation{
		{"resident", align64(size(resident)), "load_asset: entire dense embedding/head, final norm, rope"},
		{"core_ring", 3 * slot, "three slots; max(shared_bytes + one expert_bytes) from all ten real records"},
		{"prompts", align64(size(filepath.Join(fsroot, "prompts.bin"))), "load_asset"},
		{"engram_kv", align64(size(filepath.Join(fsroot, "engram_kv_fused.bin"))), "load_asset"},
		{"norms_raw", align64(size(filepath.Join(fsroot, "engram_norms.bin"))), "load_asset; not freed during run"},
		{"norms_decoded", 4096, "main: 2 * 512 float32"},
		{"trace", (16384 + 2048) * 8, "main: trace_mem"},
		{"raw_rsp_and_guards", 65536 + 128, "main: DOT_BYTES + 2 * GUARD_BYTES"},
	}
	var dynamic uint64
	for _, a := range allocs {
		dynamic += a.Bytes
	}
	total := staticEnd + dynamic
	analytic := int64(7153128)
	if *ctx == 256 {
		analytic = 7523048
	}
	result := map[string]any{
		"schema": "tensor64-g3-synth-build-audit-v1", "deployment_fit": false,
		"data_status": "UNCLEAN", "context_length": *ctx, "rom_build_id": buildID,
		"actual_shape":                   "G5L2 D512 S704 E10 F640; resident dense 16K tied input/output; real Engram compiled, no SD in ares",
		"requested_rank128_head_present": false,
		"host":                           map[string]any{"static_prefix_including_vectors_gaps_and_bss_bytes": staticEnd, "linker_map": mapPath, "map_matches_elf": true, "sections": sections, "symbols": selected, "dense_table_bytes_in_resident": denseBytes},
		"analytic": map[string]any{
			"known_requested_heap_bytes": dynamic, "known_requested_heap_allocations": allocs,
			"static_plus_known_requested_heap_lower_bound_bytes": total,
			"above_task_8357228_bytes":                           int64(total) - 8357228, "above_physical_8388608_bytes": int64(total) - 8388608,
			"steady_state_additional_logits_bytes": 3 * 16384 * 4,
			"omitted":                              []string{"display surface", "stack", "allocator headers/alignment fragmentation", "DFS/RSP/libdragon runtime heap", "full SD-case allocations/lifetimes"},
			"not_runtime_highwater":                "core_ring allocation failed; these are requested co-live payloads, not successful allocations",
		},
		"sco885_analytic_only": map[string]any{"with_legacy_8k_retirement_bytes": analytic, "without_legacy_8k_retirement_bytes": analytic + 2113536, "legacy_retirement_credit_bytes": 2113536, "static_dynamic_split": "unavailable: historical high-water anchor is an aggregate, not an allocation inventory", "scope": "proposed streamed 16K input + rank128 head; not this dense diagnostic ROM"},
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	must(enc.Encode(result))
}
