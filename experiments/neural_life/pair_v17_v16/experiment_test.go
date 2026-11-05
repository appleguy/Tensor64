package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestFramebufferDecodeAndReplication(t *testing.T) {
	path := filepath.Join(t.TempDir(), "red.log")
	var b strings.Builder
	b.WriteString("PAIR,PIX_BEGIN,ms=200,frame=3,w=128,h=120,sx=2,sy=2\n")
	for y := 0; y < 120; y++ {
		fmt.Fprintf(&b, "PAIR,PIX,row=%d,data=%s\n", y, strings.Repeat("f801", 128))
	}
	b.WriteString("PAIR,PIX_END,seam_errors=0\n")
	if e := os.WriteFile(path, []byte(b.String()), 0600); e != nil {
		t.Fatal(e)
	}
	frames := loadCaptures(path, false)
	if len(frames) != 1 || frames[0].MS != 200 || len(frames[0].RGB) != 256*240*3 {
		t.Fatal("capture geometry/timing mismatch")
	}
	for i := 0; i < len(frames[0].RGB); i += 3 {
		if frames[0].RGB[i] != 255 || frames[0].RGB[i+1] != 0 || frames[0].RGB[i+2] != 0 {
			t.Fatalf("RGB5551 red decode failed at %d", i)
		}
	}
}

func TestDecoderRejectsMissingRow(t *testing.T) {
	path := filepath.Join(t.TempDir(), "missing.log")
	if e := os.WriteFile(path, []byte("PAIR,PIX_BEGIN,ms=0,frame=1,w=128,h=120,sx=2,sy=2\nPAIR,PIX_END,seam_errors=0\n"), 0600); e != nil {
		t.Fatal(e)
	}
	defer func() {
		if recover() == nil {
			t.Fatal("accepted incomplete framebuffer")
		}
	}()
	loadCaptures(path, false)
}
