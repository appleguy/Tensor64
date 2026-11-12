// pack places mutually exclusive RSP pages from a final ELF at one fixed IMEM
// window. It certifies declared placement and symbol ownership, not arbitrary
// computed control flow or runtime DMA ownership/completion.
package main

import (
	"bytes"
	"crypto/sha256"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

const imemBytes = 4096
const descriptorBytes = 16
const expectedBase = 0xA4001000

// All offsets and lengths are bytes. Pages are packed in the declared order.
type interval struct {
	Name   string `json:"name"`
	Offset uint32 `json:"offset"`
	Size   uint32 `json:"size"`
}
type window struct {
	Offset uint32 `json:"offset"`
	Size   uint32 `json:"size"`
}
type residentPlan struct {
	Section       string `json:"section"`
	ReservedBytes uint32 `json:"reserved_bytes"`
}
type pagePlan struct {
	ID      uint32 `json:"id"`
	Section string `json:"section"`
	Entry   string `json:"entry"`
}
type plan struct {
	SchemaVersion uint32       `json:"schema_version"`
	IMEMBase      string       `json:"imem_base"`
	ABIVersion    uint16       `json:"abi_version"`
	Resident      residentPlan `json:"resident"`
	Window        window       `json:"window"`
	Protected     []interval   `json:"protected_ranges"`
	Executing     []interval   `json:"executing_ranges"`
	Pages         []pagePlan   `json:"pages"`
}
type residentManifest struct {
	Section       string `json:"section"`
	LinkAddress   string `json:"link_address"`
	Bytes         uint32 `json:"bytes"`
	ReservedBytes uint32 `json:"reserved_bytes"`
	SHA256        string `json:"sha256"`
}
type pageManifest struct {
	TableIndex  int    `json:"table_index"`
	ID          uint32 `json:"id"`
	Section     string `json:"section"`
	Entry       string `json:"entry"`
	LinkAddress string `json:"link_address"`
	BlobOffset  uint32 `json:"blob_offset"`
	Bytes       uint32 `json:"bytes"`
	EntryPC     uint16 `json:"entry_pc"`
	SHA256      string `json:"sha256"`
}
type manifest struct {
	SchemaVersion     uint32           `json:"schema_version"`
	ABIVersion        uint16           `json:"abi_version"`
	IMEMBase          string           `json:"imem_base"`
	Window            window           `json:"window"`
	Protected         []interval       `json:"protected_ranges"`
	Executing         []interval       `json:"executing_ranges"`
	Resident          residentManifest `json:"resident"`
	Pages             []pageManifest   `json:"pages"`
	BlobBytes         int              `json:"blob_bytes"`
	BlobSHA256        string           `json:"blob_sha256"`
	DescriptorsSHA256 string           `json:"descriptors_sha256"`
	ELFSHA256         string           `json:"elf_sha256"`
	ControlFlowLimit  string           `json:"control_flow_limit"`
}

func digest(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
func overlaps(a, n, b, m uint64) bool { return a < b+m && b < a+n }

func readPlan(data []byte) (plan, error) {
	var p plan
	d := json.NewDecoder(bytes.NewReader(data))
	d.DisallowUnknownFields()
	if err := d.Decode(&p); err != nil {
		return p, fmt.Errorf("plan: %w", err)
	}
	if err := d.Decode(new(any)); err != io.EOF {
		return p, errors.New("plan: expected exactly one JSON object")
	}
	return p, nil
}

func validatePlan(p plan) error {
	base, err := strconv.ParseUint(p.IMEMBase, 0, 32)
	if err != nil || base != expectedBase {
		return errors.New("plan: imem_base must be 0xA4001000")
	}
	if p.SchemaVersion != 1 || p.ABIVersion != 1 {
		return errors.New("plan: unsupported schema_version or abi_version")
	}
	w := p.Window
	if w.Size == 0 || w.Offset == 0 || w.Offset%8 != 0 || w.Size%8 != 0 || uint64(w.Offset)+uint64(w.Size) > imemBytes {
		return errors.New("plan: window must be nonempty, DMA aligned and contained in IMEM")
	}
	r := p.Resident
	if r.Section == "" || r.ReservedBytes == 0 || r.ReservedBytes%8 != 0 || r.ReservedBytes > w.Offset {
		return errors.New("plan: resident reservation overlaps window or is invalid")
	}
	if len(p.Protected) == 0 || len(p.Executing) == 0 {
		return errors.New("plan: explicit protected and executing ranges are required")
	}
	covered := false
	for _, group := range [][]interval{p.Protected, p.Executing} {
		for _, v := range group {
			if v.Name == "" || v.Size == 0 || uint64(v.Offset)+uint64(v.Size) > imemBytes {
				return fmt.Errorf("plan: invalid range %q", v.Name)
			}
			if overlaps(uint64(v.Offset), uint64(v.Size), uint64(w.Offset), uint64(w.Size)) {
				return fmt.Errorf("plan: protected/executing range %q intersects replacement window", v.Name)
			}
		}
	}
	for _, v := range p.Protected {
		if v.Offset == 0 && v.Size >= r.ReservedBytes {
			covered = true
		}
	}
	if !covered {
		return errors.New("plan: protected ranges must cover the resident reservation")
	}
	if len(p.Pages) == 0 {
		return errors.New("plan: no pages")
	}
	ids, sections := map[uint32]bool{}, map[string]bool{r.Section: true}
	for _, v := range p.Pages {
		if v.ID == 0 || ids[v.ID] || v.Section == "" || sections[v.Section] || v.Entry == "" {
			return errors.New("plan: page IDs and sections must be unique, with nonzero ID and named entry")
		}
		ids[v.ID], sections[v.Section] = true, true
	}
	return nil
}

func buildArtifacts(input []byte, p plan) (map[string][]byte, error) {
	if err := validatePlan(p); err != nil {
		return nil, err
	}
	f, err := elf.NewFile(bytes.NewReader(input))
	if err != nil {
		return nil, fmt.Errorf("ELF: %w", err)
	}
	defer f.Close()
	if f.Class != elf.ELFCLASS32 || f.Data != elf.ELFDATA2MSB || f.Machine != elf.EM_MIPS || f.Type != elf.ET_EXEC {
		return nil, errors.New("ELF: require ELF32 big-endian MIPS ET_EXEC")
	}
	declared := map[string]bool{p.Resident.Section: true}
	for _, v := range p.Pages {
		declared[v.Section] = true
	}
	byName := map[string]*elf.Section{}
	indices := map[string]elf.SectionIndex{}
	for i, s := range f.Sections {
		if s.Name != "" && byName[s.Name] != nil {
			return nil, fmt.Errorf("ELF: duplicate section %q", s.Name)
		}
		byName[s.Name], indices[s.Name] = s, elf.SectionIndex(i)
		// Final images must be fully linked. Even resolved --emit-relocs output
		// is rejected rather than pretending it is a supported relocation format.
		if s.Size != 0 && (s.Type == elf.SHT_REL || s.Type == elf.SHT_RELA) {
			return nil, fmt.Errorf("ELF: retained relocations in %s are unsupported", s.Name)
		}
		if s.Size != 0 && s.Flags&elf.SHF_ALLOC != 0 && !declared[s.Name] {
			return nil, fmt.Errorf("ELF: undeclared allocated section %s", s.Name)
		}
	}
	readCode := func(name string, address, capacity uint64) ([]byte, error) {
		s := byName[name]
		if s == nil {
			return nil, fmt.Errorf("ELF: missing section %s", name)
		}
		if s.Type != elf.SHT_PROGBITS || s.Flags&(elf.SHF_ALLOC|elf.SHF_EXECINSTR) != elf.SHF_ALLOC|elf.SHF_EXECINSTR || s.Flags&(elf.SHF_COMPRESSED|elf.SHF_WRITE) != 0 {
			return nil, fmt.Errorf("ELF: %s must be uncompressed read-only executable PROGBITS", name)
		}
		if s.Addr != address || s.Addr%8 != 0 {
			return nil, fmt.Errorf("ELF: wrong link address or alignment for %s", name)
		}
		if s.Size == 0 || s.Size%8 != 0 || s.Size > capacity {
			return nil, fmt.Errorf("ELF: %s size is empty, misaligned or over capacity", name)
		}
		if s.Offset > uint64(len(input)) || s.Size > uint64(len(input))-s.Offset {
			return nil, fmt.Errorf("ELF: truncated %s data", name)
		}
		data, err := s.Data()
		if err != nil || uint64(len(data)) != s.Size {
			return nil, fmt.Errorf("ELF: cannot read complete %s data: %v", name, err)
		}
		return data, nil
	}
	resident, err := readCode(p.Resident.Section, expectedBase, uint64(p.Resident.ReservedBytes))
	if err != nil {
		return nil, err
	}
	if f.Entry < expectedBase || f.Entry >= expectedBase+uint64(len(resident)) || f.Entry%4 != 0 {
		return nil, errors.New("ELF: entry must name an instruction in resident code")
	}
	syms, err := f.Symbols()
	if err != nil {
		return nil, fmt.Errorf("ELF: symbols required: %w", err)
	}
	entries := map[string]elf.Symbol{}
	ambiguous := map[string]bool{}
	for _, s := range syms {
		if s.Section == elf.SHN_UNDEF {
			return nil, fmt.Errorf("ELF: unresolved symbol %q", s.Name)
		}
		if _, exists := entries[s.Name]; exists {
			ambiguous[s.Name] = true
		}
		entries[s.Name] = s
	}
	m := manifest{
		SchemaVersion: 1, ABIVersion: p.ABIVersion, IMEMBase: "0xA4001000", Window: p.Window,
		Protected: p.Protected, Executing: p.Executing,
		Resident:         residentManifest{p.Resident.Section, "0xA4001000", uint32(len(resident)), p.Resident.ReservedBytes, digest(resident)},
		ELFSHA256:        digest(input),
		ControlFlowLimit: "Placement and entry-symbol ownership are checked; numeric/encoded and computed jumps, return lifetimes, runtime physical base, DMA ownership and completion are not certified. Link mutually exclusive pages with NOCROSSREFS.",
	}
	var blob, descriptors []byte
	fileSpans := []struct{ offset, size uint64 }{{byName[p.Resident.Section].Offset, uint64(len(resident))}}
	for i, v := range p.Pages {
		address := uint64(expectedBase) + uint64(p.Window.Offset)
		data, err := readCode(v.Section, address, uint64(p.Window.Size))
		if err != nil {
			return nil, err
		}
		s := byName[v.Section]
		for _, span := range fileSpans {
			if overlaps(s.Offset, s.Size, span.offset, span.size) {
				return nil, fmt.Errorf("ELF: overlapping file payload for %s", v.Section)
			}
		}
		fileSpans = append(fileSpans, struct{ offset, size uint64 }{s.Offset, s.Size})
		entry, ok := entries[v.Entry]
		if !ok || ambiguous[v.Entry] || entry.Section != indices[v.Section] || entry.Value < s.Addr || entry.Value >= s.Addr+s.Size || entry.Value%4 != 0 {
			return nil, fmt.Errorf("ELF: entry %q does not uniquely belong to an instruction in %s", v.Entry, v.Section)
		}
		// Every page starts on a separate aligned source boundary; no source
		// address is substituted into or written back to the descriptor table.
		padding := (-len(blob)) & 15
		if uint64(len(blob))+uint64(padding)+s.Size > 1<<24 {
			return nil, errors.New("ELF: packed blob exceeds physical-address offset capacity")
		}
		blob = append(blob, make([]byte, padding)...)
		offset := uint32(len(blob))
		blob = append(blob, data...)
		d := make([]byte, descriptorBytes)
		binary.BigEndian.PutUint32(d[0:4], offset)
		binary.BigEndian.PutUint16(d[4:6], uint16(0x1000|p.Window.Offset))
		binary.BigEndian.PutUint16(d[6:8], uint16(len(data)-1))
		binary.BigEndian.PutUint16(d[8:10], uint16(entry.Value&0xFFF))
		binary.BigEndian.PutUint16(d[10:12], p.ABIVersion)
		binary.BigEndian.PutUint32(d[12:16], v.ID)
		descriptors = append(descriptors, d...)
		m.Pages = append(m.Pages, pageManifest{i, v.ID, v.Section, v.Entry, fmt.Sprintf("0x%08X", s.Addr), offset, uint32(len(data)), uint16(entry.Value & 0xFFF), digest(data)})
	}
	m.BlobBytes, m.BlobSHA256, m.DescriptorsSHA256 = len(blob), digest(blob), digest(descriptors)
	manifestJSON, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return nil, err
	}
	manifestJSON = append(manifestJSON, '\n')
	return map[string][]byte{
		"resident.bin": resident, "pages.bin": blob, "descriptors.bin": descriptors,
		"manifest.json": manifestJSON, "generated.h": makeHeader(p, resident, blob, descriptors),
	}, nil
}

func makeHeader(p plan, resident, blob, descriptors []byte) []byte {
	var b strings.Builder
	b.WriteString("/* Generated deterministically by pack; immutable offsets, not physical pointers. */\n#ifndef RSP_IMEM_PAGING_GENERATED_H\n#define RSP_IMEM_PAGING_GENERATED_H\n#include <stdint.h>\n")
	for _, c := range []struct {
		name  string
		value int
	}{
		{"PAGING_PAGE_COUNT", len(p.Pages)}, {"PAGING_RESIDENT_SIZE", len(resident)}, {"PAGING_BLOB_SIZE", len(blob)},
		{"PAGING_WINDOW_OFFSET", int(p.Window.Offset)}, {"PAGING_WINDOW_SIZE", int(p.Window.Size)},
		{"PAGING_ABI_VERSION", int(p.ABIVersion)}, {"PAGING_DESCRIPTOR_BYTES", descriptorBytes},
	} {
		fmt.Fprintf(&b, "#define %s %du\n", c.name, c.value)
	}
	for _, a := range []struct {
		name string
		data []byte
	}{{"paging_resident", resident}, {"paging_blob", blob}, {"paging_descriptors", descriptors}} {
		fmt.Fprintf(&b, "static const uint8_t %s[%d] __attribute__((aligned(16))) = {\n", a.name, len(a.data))
		for i, v := range a.data {
			if i%12 == 0 {
				b.WriteString("    ")
			}
			fmt.Fprintf(&b, "0x%02x,", v)
			if i%12 == 11 || i == len(a.data)-1 {
				b.WriteByte('\n')
			} else {
				b.WriteByte(' ')
			}
		}
		b.WriteString("};\n")
	}
	b.WriteString("#endif\n")
	return []byte(b.String())
}

func run(args []string) error {
	fs := flag.NewFlagSet("pack", flag.ContinueOnError)
	elfPath := fs.String("elf", "", "final linked ELF")
	planPath := fs.String("plan", "", "page placement plan")
	out := fs.String("out", "", "generated output directory")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *elfPath == "" || *planPath == "" || *out == "" || fs.NArg() != 0 {
		return errors.New("usage: pack -elf pages.elf -plan layout.json -out generated")
	}
	planBytes, err := os.ReadFile(*planPath)
	if err != nil {
		return err
	}
	p, err := readPlan(planBytes)
	if err != nil {
		return err
	}
	input, err := os.ReadFile(*elfPath)
	if err != nil {
		return err
	}
	outputs, err := buildArtifacts(input, p)
	if err != nil {
		return err
	}
	// Validate everything before creating or touching any generated output.
	if err := os.MkdirAll(*out, 0755); err != nil {
		return err
	}
	for _, name := range []string{"resident.bin", "pages.bin", "descriptors.bin", "generated.h", "manifest.json"} {
		if err := os.WriteFile(filepath.Join(*out, name), outputs[name], 0644); err != nil {
			return err
		}
	}
	return nil
}

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
