// inspect_g3_linked_evidence_v1 inventories linked evidence. It is deliberately
// not a deployment layout emitter: missing allocator and tier evidence cannot
// be filled in by an accounting fixture.
package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

type region struct {
	Name   string `json:"name"`
	Offset uint64 `json:"offset_bytes"`
	Size   uint64 `json:"size_bytes"`
	Type   string `json:"elf_type"`
}
type asset struct {
	Name       string `json:"name"`
	Bytes      int    `json:"bytes"`
	SHA        string `json:"sha256"`
	ROMOffsets []int  `json:"exact_rom_offsets"`
}
type event struct {
	ID     string `json:"id"`
	Offset uint64 `json:"offset"`
	Bytes  uint64 `json:"bytes"`
	Live   bool   `json:"live"`
	Line   int    `json:"line"`
}

func digest(b []byte) string { h := sha256.Sum256(b); return hex.EncodeToString(h[:]) }
func read(path string) ([]byte, error) {
	b, e := os.ReadFile(path)
	if e != nil {
		return nil, fmt.Errorf("%s: %w", path, e)
	}
	return b, nil
}
func run() error {
	build := flag.String("build", "", "build directory")
	context := flag.Int("context", 0, "expected context")
	log := flag.String("log", "", "guest event log")
	mapOverride := flag.String("map", "", "optional linker map for consistency check")
	flag.Parse()
	if *build == "" || (*context != 128 && *context != 256) || *log == "" {
		return fmt.Errorf("usage: -build DIR -context 128|256 -log FILE")
	}
	elfPath := filepath.Join(*build, "x5v6_g5l2.elf")
	mapPath := filepath.Join(*build, "build/obj/e2e_decoder_v1.map")
	if *mapOverride != "" {
		mapPath = *mapOverride
	}
	romPath := filepath.Join(*build, "x5v6_g5l2.z64")
	eb, e := read(elfPath)
	if e != nil {
		return e
	}
	mb, e := read(mapPath)
	if e != nil {
		return e
	}
	rom, e := read(romPath)
	if e != nil {
		return e
	}
	lb, e := read(*log)
	if e != nil {
		return e
	}
	f, e := elf.NewFile(bytes.NewReader(eb))
	if e != nil {
		return e
	}
	defer f.Close()
	if f.Machine != elf.EM_MIPS || f.ByteOrder != binary.BigEndian {
		return fmt.Errorf("not big-endian MIPS")
	}
	mapSections := map[string][2]uint64{}
	re := regexp.MustCompile(`(?m)^(\.[\w.]+)\s+(0x[0-9a-fA-F]+)\s+(0x[0-9a-fA-F]+)\s*$`)
	for _, m := range re.FindAllSubmatch(mb, -1) {
		a, _ := strconv.ParseUint(string(m[2]), 0, 64)
		n, _ := strconv.ParseUint(string(m[3]), 0, 64)
		mapSections[string(m[1])] = [2]uint64{a, n}
	}
	sections := []region{}
	for _, s := range f.Sections {
		if s.Flags&elf.SHF_ALLOC == 0 || s.Size == 0 {
			continue
		}
		v, ok := mapSections[s.Name]
		if !ok || v[0] != s.Addr || v[1] != s.Size {
			return fmt.Errorf("ELF/map mismatch for %s: ELF %#x/%#x map %#x/%#x", s.Name, s.Addr, s.Size, v[0], v[1])
		}
		sections = append(sections, region{s.Name, s.Addr & 0x1fffffff, s.Size, s.Type.String()})
	}
	syms, e := f.Symbols()
	if e != nil {
		return e
	}
	var end uint64
	state := region{}
	for _, s := range syms {
		if s.Name == "__bss_end" {
			end = s.Value
		}
		if s.Name == "state" {
			state = region{s.Name, s.Value & 0x1fffffff, s.Size, "symbol_inside_section"}
		}
	}
	m := regexp.MustCompile(`(?m)^\s*(0x[0-9a-fA-F]+)\s+__bss_end = \.`).FindSubmatch(mb)
	if m == nil {
		return fmt.Errorf("missing map __bss_end")
	}
	mapEnd, _ := strconv.ParseUint(string(m[1]), 0, 64)
	if end == 0 || mapEnd != end || state.Size == 0 {
		return fmt.Errorf("ELF/map end or state missing/mismatch")
	}
	root := filepath.Join(*build, "build/obj/fsroot")
	resident, e := read(filepath.Join(root, "x5_resident.bin"))
	if e != nil {
		return e
	}
	if len(resident) < 64 || string(resident[:8]) != "T64X5R01" || binary.BigEndian.Uint32(resident[44:48]) != uint32(*context)*128 || binary.BigEndian.Uint32(resident[52:56]) != uint32(*context)*128 {
		return fmt.Errorf("resident asset disagrees with requested context")
	}
	entries, e := os.ReadDir(root)
	if e != nil {
		return e
	}
	assets := []asset{}
	for _, entry := range entries {
		if !entry.Type().IsRegular() {
			continue
		}
		b, e := read(filepath.Join(root, entry.Name()))
		if e != nil {
			return e
		}
		if len(b) == 0 {
			continue
		}
		offsets := []int{}
		for pos := 0; pos+len(b) <= len(rom); {
			i := bytes.Index(rom[pos:], b)
			if i < 0 {
				break
			}
			offsets = append(offsets, pos+i)
			pos += i + 1
		}
		assets = append(assets, asset{entry.Name(), len(b), digest(b), offsets})
	}
	events := []event{}
	live := map[string]event{}
	scanner := bufio.NewScanner(bytes.NewReader(lb))
	scanner.Buffer(make([]byte, 4096), 1024*1024)
	line := 0
	for scanner.Scan() {
		line++
		s := scanner.Text()
		i := strings.Index(s, "T64ALLOC,")
		if i < 0 {
			continue
		}
		fields := strings.Split(strings.TrimSpace(s[i:]), ",")
		if len(fields) != 5 {
			return fmt.Errorf("line %d: malformed allocation event", line)
		}
		values := map[string]string{}
		for _, p := range fields[1:] {
			k, v, ok := strings.Cut(p, "=")
			if !ok || values[k] != "" {
				return fmt.Errorf("line %d: malformed allocation field", line)
			}
			values[k] = v
		}
		id := values["id"]
		if !regexp.MustCompile(`^[a-z][a-z0-9_]{0,63}$`).MatchString(id) {
			return fmt.Errorf("line %d: invalid id", line)
		}
		off, er := strconv.ParseUint(values["offset"], 0, 64)
		if er != nil {
			return er
		}
		n, er := strconv.ParseUint(values["bytes"], 0, 64)
		if er != nil || n == 0 || off > 8388608 || n > 8388608-off {
			return fmt.Errorf("line %d: invalid allocation extent", line)
		}
		on := values["live"] == "1"
		if !on && values["live"] != "0" {
			return fmt.Errorf("line %d: invalid live", line)
		}
		ev := event{id, off, n, on, line}
		if on {
			if _, ok := live[id]; ok {
				return fmt.Errorf("line %d: duplicate live id", line)
			}
			for _, old := range live {
				if off < old.Offset+old.Bytes && old.Offset < off+n {
					return fmt.Errorf("line %d: live allocation overlap", line)
				}
			}
			live[id] = ev
		} else {
			old, ok := live[id]
			if !ok || old.Offset != off || old.Bytes != n {
				return fmt.Errorf("line %d: unmatched free", line)
			}
			delete(live, id)
		}
		events = append(events, ev)
	}
	if e = scanner.Err(); e != nil {
		return e
	}
	out := map[string]any{"schema": "g3-linked-evidence-inventory-v1", "context_length": *context, "status": "INCOMPLETE_NOT_A_DEPLOYMENT_LAYOUT", "elf_sha256": digest(eb), "map_sha256": digest(mb), "rom_sha256": digest(rom), "guest_log_sha256": digest(lb), "sections": sections, "static_end_bytes": end & 0x1fffffff, "state_symbol_inside_bss_not_additional_allocation": state, "assets": assets, "events": events, "limitations": []string{"Not a v1 or v2 layout; no checker verdict.", "Stack, allocator overhead, alignment, runtime gaps, full lifetime and tier evidence are unverified.", "An asset with zero or multiple byte matches has no established cart extent.", "Failed allocation requests are not placements.", "v1 repacks offsets and separately generates KV, which would double count KV already inside state."}}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if e = enc.Encode(out); e != nil {
		return e
	}
	return fmt.Errorf("incomplete evidence: no deployment layout produced")
}
func main() {
	if e := run(); e != nil {
		fmt.Fprintln(os.Stderr, e)
		os.Exit(1)
	}
}
