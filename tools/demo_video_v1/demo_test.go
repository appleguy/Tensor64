package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"hash/crc32"
	"image"
	"image/png"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestCountTimelineKeepsGapsAndWrap(t *testing.T) {
	c := Capture{Hz: 100, Prompts: []Prompt{{Name: "a", Text: "A", Start: math.MaxUint32 - 49, Tokens: []Token{{Index: 0, ID: 1, Start: math.MaxUint32 - 19, End: 10}, {Index: 1, ID: 2, Start: 20, End: 70}}}, {Name: "b", Text: "B", Start: 120, Tokens: []Token{{Index: 0, ID: 3, Start: 140, End: 170}}}}}
	got, e := timeline(c, 30, 1)
	if e != nil {
		t.Fatal(e)
	}
	want := []uint64{0, 60, 120, 170, 220}
	for i, x := range got {
		if x.Tick != want[i] {
			t.Fatalf("event %d tick %d != %d", i, x.Tick, want[i])
		}
		delay := float64(x.Frame)/30 - float64(x.Tick)/100
		if delay < 0 || delay >= 1.0/30+1e-12 {
			t.Fatal("early/late commit")
		}
	}
	fast, e := timeline(c, 30, 2)
	if e != nil {
		t.Fatal(e)
	}
	if fast[4].Frame != 33 {
		t.Fatal(fast)
	}
	c.Prompts[0].Tokens[1].Index = 0
	if _, e = timeline(c, 30, 1); e == nil {
		t.Fatal("accepted duplicate index")
	}
}
func TestSRAMIntegrity(t *testing.T) {
	b := make([]byte, 32768)
	copy(b, "T64HW02\x00")
	p := []byte("STATUS,e2e_decoder,passed\n")
	copy(b[32:], p)
	for i, v := range []uint32{uint32(len(p)), crc32.ChecksumIEEE(p), 0x444f4e45, 1, 46875000, 2} {
		binary.BigEndian.PutUint32(b[8+i*4:], v)
	}
	if _, _, e := payload(b); e != nil {
		t.Fatal(e)
	}
	b[35] ^= 1
	if _, _, e := payload(b); e == nil {
		t.Fatal("accepted corrupt payload")
	}
}
func TestBindingsRefreshAndMissing(t *testing.T) {
	d := t.TempDir()
	p := filepath.Join(d, "receipt.json")
	b := Binding{File: p, Pointer: "/prompts/0/rate", Unit: " tok/s"}
	if got := bound(b); got != "TBD" {
		t.Fatal(got)
	}
	os.WriteFile(p, []byte(`{"prompts":[{"rate":2.3}]}`), 0600)
	if got := bound(b); got != "2.3 tok/s" {
		t.Fatal(got)
	}
	os.WriteFile(p, []byte(`{"prompts":[{"rate":1.7}]}`), 0600)
	if got := bound(b); got != "1.7 tok/s" {
		t.Fatal(got)
	}
	os.WriteFile(p, []byte(`{"prompts":[{"rate":null}]}`), 0600)
	if got := bound(b); got != "TBD" {
		t.Fatal(got)
	}
	if got := literal("a *b*\n# c"); got != "a \\*b\\* \\# c" {
		t.Fatal(got)
	}
}

func TestCommittedPrefixAndChangedInputs(t *testing.T) {
	s := &Session{Capture: Capture{Prompts: []Prompt{{Tokens: []Token{{ID: 1}, {ID: 2}}}}}, Vocab: map[int][]byte{1: []byte("hello"), 2: []byte(" future")}, InputHashes: map[string]string{"capture": "new"}}
	got, e := committedText(s, 0, 1)
	if e != nil || got != "hello" {
		t.Fatalf("future token leaked: %q %v", got, e)
	}
	d := t.TempDir()
	writeJSON(filepath.Join(d, "timeline.json"), map[string]any{"fps": fps, "speed": 1, "input_sha256": map[string]string{"capture": "old"}})
	if e = verifyAll(s, d, 1); e == nil || !strings.Contains(e.Error(), "render input changed") {
		t.Fatalf("stale video accepted: %v", e)
	}
}

func TestPIPStartMarker(t *testing.T) {
	renderer := "/Volumes/NVM/AI_Coding_Projects/Tensor64/Markdown-Renderer/build/t64-md-preview"
	if _, e := os.Stat(renderer); e != nil {
		t.Skip("renderer unavailable")
	}
	if _, e := exec.LookPath("ffmpeg"); e != nil {
		t.Skip("ffmpeg unavailable")
	}
	d := t.TempDir()
	media := filepath.Join(d, "synthetic-camera.mp4")
	e := command(filepath.Join(d, "fixture.log"), "ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=red:s=64x64:r=30:d=1", "-f", "lavfi", "-i", "color=green:s=64x64:r=30:d=1", "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]", "-c:v", "libx264", media)
	if e != nil {
		t.Fatal(e)
	}
	marker := 1.0
	s := &Session{Config: Config{Renderer: renderer, PIP: &PIP{Path: media, StartMarkerSeconds: &marker}}, Capture: Capture{Hz: 300, Prompts: []Prompt{{Name: "test", Text: "Synthetic test prompt", Tokens: []Token{{ID: 1, End: 30}}}}}, Vocab: map[int][]byte{1: []byte("committed")}, Events: []Event{{Frame: 0, Tick: 0}, {Frame: 3, Tick: 30, Committed: 1}}, Match: "TBD", CRCMatch: "TBD", Rate: 1}
	if e = video(s, d, "pip-test", 1920, 1080, 15, 1); e != nil {
		t.Fatal(e)
	}
	if _, e = verifyVideo(s, filepath.Join(d, "pip-test.mp4"), 15, 1); e != nil {
		t.Fatal(e)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	b, e := exec.CommandContext(ctx, "ffmpeg", "-v", "error", "-i", filepath.Join(d, "pip-test.mp4"), "-vf", "crop=2:2:1650:915,scale=1:1,format=rgb24", "-frames:v", "1", "-f", "rawvideo", "pipe:1").Output()
	if e != nil {
		t.Fatal(e)
	}
	if len(b) != 3 || b[0] > 30 || b[1] < 70 || b[2] > 30 {
		t.Fatalf("PIP did not start on green marker: %v", b)
	}
}

// Exercise the verifier against actual MP4 frames, including a negative that
// shows a token one frame before its capture-derived deadline.
func TestEncodedFrameVerification(t *testing.T) {
	if _, e := exec.LookPath("ffmpeg"); e != nil {
		t.Skip("ffmpeg missing")
	}
	if _, e := exec.LookPath("ffprobe"); e != nil {
		t.Skip("ffprobe missing")
	}
	s := &Session{Capture: Capture{Hz: 300}, Events: []Event{{Frame: 0, Tick: 0}, {Frame: 3, Tick: 30, Committed: 1}, {Frame: 11, Tick: 110, Committed: 2}}}
	d := t.TempDir()
	var states [][]byte
	for i := 0; i < 3; i++ {
		path := filepath.Join(d, string(rune('a'+i))+".png")
		o, e := os.Create(path)
		if e != nil {
			t.Fatal(e)
		}
		png.Encode(o, image.NewRGBA(image.Rect(0, 0, 160, 120)))
		o.Close()
		if e = stamp(path, i, 160, 120); e != nil {
			t.Fatal(e)
		}
		b, e := os.ReadFile(path)
		if e != nil {
			t.Fatal(e)
		}
		states = append(states, b)
	}
	for _, early := range []bool{false, true} {
		name := "correct"
		if early {
			name = "early"
		}
		path := filepath.Join(d, name+".mp4")
		var stream bytes.Buffer
		for f := 0; f < 15; f++ {
			idx := 0
			if f >= 3 {
				idx = 1
			}
			cut := 11
			if early {
				cut = 10
			}
			if f >= cut {
				idx = 2
			}
			stream.Write(states[idx])
		}
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		cmd := exec.CommandContext(ctx, "ffmpeg", "-v", "error", "-y", "-f", "image2pipe", "-framerate", "30", "-i", "pipe:0", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", path)
		cmd.Stdin = &stream
		err := cmd.Run()
		cancel()
		if err != nil {
			t.Fatal(err)
		}
		_, err = verifyVideo(s, path, 15, 1)
		if early {
			if err == nil || !strings.Contains(err.Error(), "Count requires") {
				t.Fatalf("expected early-token rejection: %v", err)
			}
		} else if err != nil {
			t.Fatal(err)
		}
	}
}
