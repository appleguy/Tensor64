//go:build ignore

// Run after capture completes. Enforces actual CLI exit codes and retains all
// analysis results, injected WAVs and streaming SHA-256 receipts privately.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"time"
)

func main() {
	if len(os.Args) < 2 {
		panic("verify.go PRIVATE_OUT [seconds]")
	}
	out := os.Args[1]
	seconds := "600"
	if len(os.Args) > 2 {
		seconds = os.Args[2]
	}
	sec, e := strconv.Atoi(seconds)
	if e != nil || sec < 8 {
		panic("need >=8 seconds")
	}
	bin := filepath.Join(out, "analyze_capture")
	cap := filepath.Join(out, "ares_"+seconds+".wav")
	ref := filepath.Join(out, "host_reference.wav")
	score := filepath.Join(out, "stage/experiments/neural_composer/n64/build/shape0_rsp0/demo.t64s")
	run := func(name string, want int, args ...string) {
		c := exec.Command(bin, args...)
		var so, se bytes.Buffer
		c.Stdout = &so
		c.Stderr = &se
		err := c.Run()
		got := 0
		if err != nil {
			if ee, ok := err.(*exec.ExitError); ok {
				got = ee.ExitCode()
			} else {
				panic(err)
			}
		}
		os.WriteFile(filepath.Join(out, name+".stdout"), so.Bytes(), 0644)
		os.WriteFile(filepath.Join(out, name+".stderr"), se.Bytes(), 0644)
		if got != want {
			panic(fmt.Sprintf("%s exit=%d want=%d", name, got, want))
		}
	}
	analyze := func(name, path string, want int) {
		run(name, want, "analyze", "--capture", path, "--reference", ref, "--score", score, "--seconds", seconds, "--out", filepath.Join(out, name+".json"))
	}
	start := time.Now()
	analyze("analysis_"+seconds, cap, 0)
	at := "5"
	if sec >= 600 {
		at = "301.123"
	}
	for _, kind := range []string{"gap", "repeat", "hold", "delete"} {
		p := filepath.Join(out, "injected_"+kind+"_"+seconds+".wav")
		run("inject_"+kind, 0, "inject", "--capture", cap, "--out", p, "--kind", kind, "--at", at, "--ms", "20")
		analyze("negative_"+kind+"_"+seconds, p, 1)
	}
	run("chirp", 0, "chirp", "--out", filepath.Join(out, "alignment_chirp.wav"))
	hashes := map[string]any{}
	es, e := os.ReadDir(out)
	if e != nil {
		panic(e)
	}
	for _, en := range es {
		if en.IsDir() {
			continue
		}
		// Never hash another capture that may still be writing in this folder.
		name := en.Name()
		if name != "ares_"+seconds+".wav" && name != "analyze_capture" && name != "host_reference.wav" && name != "alignment_chirp.wav" && name != "build.json" && name != "analysis_"+seconds+".json" {
			selected := false
			for _, kind := range []string{"gap", "repeat", "hold", "delete"} {
				if name == "injected_"+kind+"_"+seconds+".wav" || name == "negative_"+kind+"_"+seconds+".json" {
					selected = true
				}
			}
			if !selected {
				continue
			}
		}
		p := filepath.Join(out, en.Name())
		f, e := os.Open(p)
		if e != nil {
			panic(e)
		}
		h := sha256.New()
		n, e := io.Copy(h, f)
		f.Close()
		if e != nil {
			panic(e)
		}
		hashes[en.Name()] = map[string]any{"bytes": n, "sha256": hex.EncodeToString(h.Sum(nil))}
	}
	b, e := json.MarshalIndent(map[string]any{"files": hashes, "baseline_passed": true, "negative_controls_failed": []string{"gap", "repeat", "hold", "delete"}, "injection_ms": 20, "injection_at_seconds": at, "verification_wall_seconds": time.Since(start).Seconds()}, "", "  ")
	if e != nil {
		panic(e)
	}
	if e = os.WriteFile(filepath.Join(out, "manifest_"+seconds+".json"), append(b, '\n'), 0644); e != nil {
		panic(e)
	}
	fmt.Printf("baseline PASS; gap/repeat/hold/delete each exit 1; manifest_%s.json\n", seconds)
}
