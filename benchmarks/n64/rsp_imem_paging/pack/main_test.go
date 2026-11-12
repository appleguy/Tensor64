package main

import (
	"bytes"
	"debug/elf"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func validPlan() plan {
	return plan{SchemaVersion: 1, IMEMBase: "0xA4001000", ABIVersion: 1,
		Resident: residentPlan{".resident", 0x300}, Window: window{0x300, 0xD00},
		Protected: []interval{{"resident", 0, 0x300}}, Executing: []interval{{"loader", 0, 0x300}},
		Pages: []pagePlan{{1, ".page_a", "page_a_entry"}, {2, ".page_b", "page_b_entry"}, {3, ".page_c", "page_c_entry"}},
	}
}

type fixtureSection struct {
	name                 string
	address, flags, kind uint32
	data                 []byte
}
type fixtureSymbol struct {
	name    string
	value   uint32
	section uint16
}
type fixture struct {
	sections []fixtureSection
	symbols  []fixtureSymbol
	entry    uint32
}

// This is a deliberately small independent ELF32 writer, so rejection tests
// do not need a compiler and can express malformed files a linker won't emit.
func makeELF(change func(*fixture)) []byte {
	x := fixture{entry: expectedBase, sections: []fixtureSection{
		{".resident", expectedBase, 6, 1, make([]byte, 32)},
		{".page_a", expectedBase + 0x300, 6, 1, bytes.Repeat([]byte{0xA1}, 1024)},
		{".page_b", expectedBase + 0x300, 6, 1, bytes.Repeat([]byte{0xB2}, 2048)},
		{".page_c", expectedBase + 0x300, 6, 1, bytes.Repeat([]byte{0xC3}, 3072)},
	}, symbols: []fixtureSymbol{{"_start", expectedBase, 1}, {"page_a_entry", expectedBase + 0x300, 2}, {"page_b_entry", expectedBase + 0x300, 3}, {"page_c_entry", expectedBase + 0x300, 4}}}
	if change != nil {
		change(&x)
	}
	strtab := []byte{0}
	symtab := make([]byte, 16)
	for _, s := range x.symbols {
		name := len(strtab)
		strtab = append(strtab, []byte(s.name)...)
		strtab = append(strtab, 0)
		v := make([]byte, 16)
		binary.BigEndian.PutUint32(v[0:4], uint32(name))
		binary.BigEndian.PutUint32(v[4:8], s.value)
		v[12] = 0x10 // STB_GLOBAL, STT_NOTYPE, as in assembly entry labels.
		binary.BigEndian.PutUint16(v[14:16], s.section)
		symtab = append(symtab, v...)
	}
	symIndex := len(x.sections) + 1
	strIndex := symIndex + 1
	x.sections = append(x.sections, fixtureSection{".symtab", 0, 0, 2, symtab}, fixtureSection{".strtab", 0, 0, 3, strtab}, fixtureSection{".shstrtab", 0, 0, 3, nil})
	shstr := []byte{0}
	names := make([]uint32, len(x.sections))
	for i, s := range x.sections {
		names[i] = uint32(len(shstr))
		shstr = append(shstr, []byte(s.name)...)
		shstr = append(shstr, 0)
	}
	x.sections[len(x.sections)-1].data = shstr
	result := make([]byte, 256)
	offsets := make([]uint32, len(x.sections))
	for i, s := range x.sections {
		result = append(result, make([]byte, (-len(result))&15)...)
		offsets[i] = uint32(len(result))
		result = append(result, s.data...)
	}
	result = append(result, make([]byte, (-len(result))&15)...)
	shoff := len(result)
	result = append(result, make([]byte, 40)...)
	for i, s := range x.sections {
		h := make([]byte, 40)
		for j, v := range []uint32{names[i], s.kind, s.flags, s.address, offsets[i], uint32(len(s.data)), 0, 0, 8, 0} {
			binary.BigEndian.PutUint32(h[j*4:j*4+4], v)
		}
		if s.name == ".symtab" {
			binary.BigEndian.PutUint32(h[24:28], uint32(strIndex))
			binary.BigEndian.PutUint32(h[28:32], 1)
			binary.BigEndian.PutUint32(h[36:40], 16)
		}
		result = append(result, h...)
	}
	copy(result, []byte{0x7F, 'E', 'L', 'F', 1, 2, 1, 0})
	binary.BigEndian.PutUint16(result[16:18], 2)
	binary.BigEndian.PutUint16(result[18:20], 8)
	binary.BigEndian.PutUint32(result[20:24], 1)
	binary.BigEndian.PutUint32(result[24:28], x.entry)
	binary.BigEndian.PutUint32(result[32:36], uint32(shoff))
	binary.BigEndian.PutUint16(result[40:42], 52)
	binary.BigEndian.PutUint16(result[46:48], 40)
	binary.BigEndian.PutUint16(result[48:50], uint16(len(x.sections)+1))
	binary.BigEndian.PutUint16(result[50:52], uint16(len(x.sections)))
	return result
}

func TestPackDescriptorBytesAndPageContent(t *testing.T) {
	got, err := buildArtifacts(makeELF(nil), validPlan())
	if err != nil {
		t.Fatal(err)
	}
	want, err := hex.DecodeString("00000000130003ff030000010000000100000400130007ff030000010000000200000c0013000bff0300000100000003")
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got["descriptors.bin"], want) {
		t.Fatalf("descriptor ABI differs: %x", got["descriptors.bin"])
	}
	wantBlob := append(bytes.Repeat([]byte{0xA1}, 1024), bytes.Repeat([]byte{0xB2}, 2048)...)
	wantBlob = append(wantBlob, bytes.Repeat([]byte{0xC3}, 3072)...)
	if !bytes.Equal(got["pages.bin"], wantBlob) {
		t.Fatal("page data or placement differs")
	}
	var m manifest
	if err := json.Unmarshal(got["manifest.json"], &m); err != nil {
		t.Fatal(err)
	}
	if m.BlobSHA256 != digest(wantBlob) || m.DescriptorsSHA256 != digest(want) || m.Resident.SHA256 != digest(got["resident.bin"]) {
		t.Fatal("manifest hashes differ")
	}
	if !strings.Contains(string(got["generated.h"]), "static const uint8_t paging_descriptors") {
		t.Fatal("descriptor source must remain const")
	}
}

func TestSourcePaddingDoesNotChangeTransferLength(t *testing.T) {
	input := makeELF(func(x *fixture) { x.sections[1].data = bytes.Repeat([]byte{0xA1}, 1032) })
	got, err := buildArtifacts(input, validPlan())
	if err != nil {
		t.Fatal(err)
	}
	d := got["descriptors.bin"]
	if binary.BigEndian.Uint16(d[6:8]) != 1031 || binary.BigEndian.Uint32(d[16:20]) != 1040 {
		t.Fatal("source alignment padding leaked into the code length or next source offset")
	}
	if !bytes.Equal(got["pages.bin"][1032:1040], make([]byte, 8)) {
		t.Fatal("source alignment padding is not deterministic zero bytes")
	}
}

func TestPlanOrderControlsPlacement(t *testing.T) {
	p := validPlan()
	p.Pages = []pagePlan{p.Pages[2], p.Pages[0], p.Pages[1]}
	got, err := buildArtifacts(makeELF(nil), p)
	if err != nil {
		t.Fatal(err)
	}
	d := got["descriptors.bin"]
	if binary.BigEndian.Uint32(d[12:16]) != 3 || binary.BigEndian.Uint32(d[16:20]) != 3072 || got["pages.bin"][0] != 0xC3 {
		t.Fatal("manifest order was not respected")
	}
}

func TestDeterministicOutputsAcrossPaths(t *testing.T) {
	root := t.TempDir()
	input := makeELF(nil)
	p, _ := json.Marshal(validPlan())
	for _, name := range []string{"first", "different_path"} {
		dir := filepath.Join(root, name)
		if err := os.MkdirAll(dir, 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "input.elf"), input, 0600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "plan.json"), p, 0600); err != nil {
			t.Fatal(err)
		}
		args := []string{"-elf", filepath.Join(dir, "input.elf"), "-plan", filepath.Join(dir, "plan.json"), "-out", filepath.Join(dir, "generated")}
		if err := run(args); err != nil {
			t.Fatal(err)
		}
		if err := run(args); err != nil {
			t.Fatal(err)
		} // Same target is repeatable too.
	}
	for _, name := range []string{"pages.bin", "resident.bin", "descriptors.bin", "generated.h", "manifest.json"} {
		a, err := os.ReadFile(filepath.Join(root, "first", "generated", name))
		if err != nil {
			t.Fatal(err)
		}
		b, err := os.ReadFile(filepath.Join(root, "different_path", "generated", name))
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(a, b) {
			t.Fatalf("nondeterministic %s", name)
		}
	}
}

func TestRejectUnsafePlan(t *testing.T) {
	for _, tc := range []struct {
		name   string
		mutate func(*plan)
		want   string
	}{
		{"resident_overlap", func(p *plan) { p.Window.Offset = 0x200 }, "resident reservation"},
		{"executing_pc", func(p *plan) { p.Executing = append(p.Executing, interval{"active_page", 0x400, 4}) }, "executing range"},
		{"protected_window", func(p *plan) { p.Protected = append(p.Protected, interval{"live_return", 0x300, 8}) }, "executing range"},
		{"wrapped_range", func(p *plan) { p.Executing = append(p.Executing, interval{"wrap", 0xFFFFFFF8, 16}) }, "invalid range"},
		{"window_overflow", func(p *plan) { p.Window.Size = 0xD08 }, "contained in IMEM"},
		{"window_misaligned", func(p *plan) { p.Window.Offset++ }, "DMA aligned"},
		{"no_active_range", func(p *plan) { p.Executing = nil }, "ranges are required"},
		{"unprotected_resident", func(p *plan) { p.Protected = []interval{{"partial", 0, 8}} }, "cover the resident"},
		{"duplicate_id", func(p *plan) { p.Pages[1].ID = p.Pages[0].ID }, "unique"},
		{"duplicate_section", func(p *plan) { p.Pages[1].Section = p.Pages[0].Section }, "unique"},
		{"bad_abi", func(p *plan) { p.ABIVersion = 2 }, "unsupported"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := validPlan()
			tc.mutate(&p)
			_, err := buildArtifacts(makeELF(nil), p)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("wanted %q rejection, got %v", tc.want, err)
			}
		})
	}
}

func TestRejectInvalidELF(t *testing.T) {
	for _, tc := range []struct {
		name   string
		mutate func(*fixture)
		want   string
	}{
		{"page_overflow", func(x *fixture) { x.sections[3].data = make([]byte, 0xD08) }, "over capacity"},
		{"resident_overflow", func(x *fixture) { x.sections[0].data = make([]byte, 0x308) }, "over capacity"},
		{"misaligned_length", func(x *fixture) { x.sections[1].data = make([]byte, 1025) }, "misaligned"},
		{"wrong_link_address", func(x *fixture) { x.sections[1].address += 8 }, "link address"},
		{"wrong_symbol_owner", func(x *fixture) { x.symbols[1].section = 3 }, "does not uniquely belong"},
		{"entry_outside_page", func(x *fixture) { x.symbols[1].value += 1024 }, "does not uniquely belong"},
		{"entry_unaligned", func(x *fixture) { x.symbols[1].value++ }, "does not uniquely belong"},
		{"entry_missing", func(x *fixture) { x.symbols[1].name = "wrong_name" }, "does not uniquely belong"},
		{"undefined_symbol", func(x *fixture) { x.symbols = append(x.symbols, fixtureSymbol{"missing", 0, 0}) }, "unresolved symbol"},
		{"relocation", func(x *fixture) {
			x.sections = append(x.sections, fixtureSection{".rel.page_a", 0, 0, uint32(elf.SHT_REL), make([]byte, 8)})
		}, "retained relocations"},
		{"extra_allocated", func(x *fixture) {
			x.sections = append(x.sections, fixtureSection{".rogue", expectedBase + 8, 6, 1, make([]byte, 8)})
		}, "undeclared allocated"},
		{"duplicate_section", func(x *fixture) { x.sections[2].name = x.sections[1].name }, "duplicate section"},
		{"no_instruction_flag", func(x *fixture) { x.sections[1].flags = 2 }, "executable PROGBITS"},
		{"entry_not_resident", func(x *fixture) { x.entry = expectedBase + 0x300 }, "entry must name"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := buildArtifacts(makeELF(tc.mutate), validPlan())
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("wanted %q rejection, got %v", tc.want, err)
			}
		})
	}
	for _, tc := range []struct {
		name   string
		mutate func([]byte)
		want   string
	}{
		{"machine", func(b []byte) { binary.BigEndian.PutUint16(b[18:20], uint16(elf.EM_ARM)) }, "big-endian MIPS"},
		{"truncated_payload", func(b []byte) {
			sh := int(binary.BigEndian.Uint32(b[32:36]))
			binary.BigEndian.PutUint32(b[sh+2*40+16:sh+2*40+20], uint32(len(b)+8))
		}, "truncated"},
		{"aliased_payload", func(b []byte) {
			sh := int(binary.BigEndian.Uint32(b[32:36]))
			copy(b[sh+2*40+16:sh+2*40+20], b[sh+40+16:sh+40+20])
		}, "overlapping file payload"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := makeELF(nil)
			tc.mutate(b)
			_, err := buildArtifacts(b, validPlan())
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("wanted %q rejection, got %v", tc.want, err)
			}
		})
	}
	for _, b := range [][]byte{nil, []byte("not ELF"), makeELF(nil)[:48]} {
		if _, err := buildArtifacts(b, validPlan()); err == nil {
			t.Fatal("accepted malformed ELF")
		}
	}
	for _, index := range []int{4, 5} {
		b := makeELF(nil)
		b[index] = 1
		if index == 4 {
			b[index] = 2
		}
		if _, err := buildArtifacts(b, validPlan()); err == nil {
			t.Fatal("accepted wrong ELF class/endianness")
		}
	}
}

func TestStrictPlanAndNoOutputOnFailure(t *testing.T) {
	if _, err := readPlan([]byte(`{"unknown":1}`)); err == nil {
		t.Fatal("unknown plan field accepted")
	}
	p, _ := json.Marshal(validPlan())
	if _, err := readPlan(append(p, []byte(" {}")...)); err == nil {
		t.Fatal("extra JSON accepted")
	}
	parsed, err := readPlan(p)
	if err != nil || !reflect.DeepEqual(parsed, validPlan()) {
		t.Fatalf("plan decode differs: %v", err)
	}
	root := t.TempDir()
	out := filepath.Join(root, "must_not_exist")
	if err := os.WriteFile(filepath.Join(root, "bad.elf"), []byte("bad"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "plan.json"), p, 0600); err != nil {
		t.Fatal(err)
	}
	if err := run([]string{"-elf", filepath.Join(root, "bad.elf"), "-plan", filepath.Join(root, "plan.json"), "-out", out}); err == nil {
		t.Fatal("invalid ELF accepted")
	}
	if _, err := os.Stat(out); !os.IsNotExist(err) {
		t.Fatalf("invalid input created output: %v", err)
	}
}
