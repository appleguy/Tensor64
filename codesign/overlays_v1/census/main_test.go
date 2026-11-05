package main

import (
	"debug/elf"
	"os"
	"path/filepath"
	"testing"
)

// Guard the census errors of counting discarded code or dropping wrapped map
// records. The fixture contains both, plus a real gap and a debug section.
func TestLinkedMapCoverage(t *testing.T) {
	p := filepath.Join(t.TempDir(), "fixture.map")
	text := `Discarded input sections
 .text.dead 0x00000000 0x9000 obj/dead.o
Linker script and memory map
.text 0x80000400 0x20
 .text.one 0x80000400 0x8 obj/main.o
 .text.cpu_key
                0x80000410 0x10 obj/e2e_core.o
.debug_info 0x0 0x100
 .debug_info 0x0 0x100 obj/main.o
`
	if e := os.WriteFile(p, []byte(text), 0600); e != nil {
		t.Fatal(e)
	}
	f := &elf.File{Sections: []*elf.Section{{SectionHeader: elf.SectionHeader{Name: ".text", Addr: 0x80000400, Size: 32, Flags: elf.SHF_ALLOC | elf.SHF_EXECINSTR}}}}
	rows := mapRows(p, f)
	var total, pad, calibration int64
	for _, r := range rows {
		total += r.Bytes
		if r.Group == "linker_padding_metadata" {
			pad += r.Bytes
		}
		if r.Phase == "calibration" {
			calibration += r.Bytes
		}
		if r.Object == "dead.o" {
			t.Fatal("discarded object counted")
		}
	}
	if total != 32 || pad != 8 || calibration != 16 {
		t.Fatalf("total=%d padding=%d calibration=%d", total, pad, calibration)
	}
}

func TestOverlappingMapRejected(t *testing.T) {
	p := filepath.Join(t.TempDir(), "bad.map")
	check(os.WriteFile(p, []byte("Linker script and memory map\n.text 0x80000400 0x10\n .text.a 0x80000400 0xc obj/a.o\n .text.b 0x80000408 0x8 obj/b.o\n"), 0600))
	f := &elf.File{Sections: []*elf.Section{{SectionHeader: elf.SectionHeader{Name: ".text", Addr: 0x80000400, Size: 16, Flags: elf.SHF_ALLOC}}}}
	defer func() {
		if recover() == nil {
			t.Fatal("overlap accepted")
		}
	}()
	mapRows(p, f)
}
