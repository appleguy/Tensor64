//go:build ignore

// Local, offline build/capture recipe. Existing SDK and Ares archives are reused;
// all copied sources, patched AI source, binaries and raw output stay private.
package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

const repo = "/Volumes/NVM/AI_Coding_Projects/Tensor64"
const ar = "/Volumes/NVM/AI_Coding_Projects/third-party/ares"
const src = repo + "/experiments/neural_composer/s0_preflight_v1"

func must(e error) {
	if e != nil {
		panic(e)
	}
}
func read(p string) []byte { b, e := os.ReadFile(p); must(e); return b }
func write(p string, b []byte) {
	must(os.MkdirAll(filepath.Dir(p), 0755))
	must(os.WriteFile(p, b, 0644))
}
func hash(p string) string { h := sha256.Sum256(read(p)); return hex.EncodeToString(h[:]) }
func run(dir, log string, argv ...string) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
	defer cancel()
	c := exec.CommandContext(ctx, argv[0], argv[1:]...)
	c.Dir = dir
	var so, se bytes.Buffer
	c.Stdout = &so
	c.Stderr = &se
	e := c.Run()
	write(log+".stdout", so.Bytes())
	write(log+".stderr", se.Bytes())
	b, _ := json.Marshal(argv)
	write(log+".argv.json", b)
	if e != nil {
		fmt.Fprintln(os.Stderr, string(se.Bytes()))
		panic(e)
	}
}
func block(s, prefix string) map[string]string {
	m := map[string]string{}
	active := false
	for _, l := range strings.Split(s, "\n") {
		if strings.HasPrefix(l, prefix) {
			active = true
			continue
		}
		if !active {
			continue
		}
		if !strings.HasPrefix(l, "  ") {
			break
		}
		k, v, ok := strings.Cut(strings.TrimSpace(l), " = ")
		if ok {
			m[k] = v
		}
	}
	return m
}
func main() {
	if len(os.Args) < 3 {
		panic("build.go OUT build|capture [seconds]")
	}
	out, e := filepath.Abs(os.Args[1])
	must(e)
	must(os.MkdirAll(out, 0755))
	if os.Args[2] == "capture" {
		sec := "600"
		if len(os.Args) > 3 {
			sec = os.Args[3]
		}
		run(out, filepath.Join(out, "capture_"+sec), filepath.Join(out, "ares_audio"), filepath.Join(out, "stage/experiments/neural_composer/n64/neural_composer_audio_s0_rsp0.z64"), filepath.Join(out, "ares_"+sec+".wav"), sec)
		return
	}
	stage := filepath.Join(out, "stage")
	if os.Args[2] == "baseline" {
		stage = filepath.Join(out, "stage_historical_crash")
	}
	for _, d := range []string{"experiments/neural_composer/n64", "benchmarks/n64"} {
		es, e := os.ReadDir(filepath.Join(repo, d))
		must(e)
		for _, en := range es {
			if en.IsDir() {
				continue
			}
			ext := filepath.Ext(en.Name())
			if ext != ".c" && ext != ".h" && ext != ".S" && ext != ".py" && en.Name() != "Makefile" {
				continue
			}
			p := filepath.Join(d, en.Name())
			write(filepath.Join(stage, p), read(filepath.Join(repo, p)))
		}
	}
	for _, p := range []string{"experiments/neural_composer/score.py", "experiments/neural_composer/__init__.py"} {
		write(filepath.Join(stage, p), read(filepath.Join(repo, p)))
	}
	if os.Args[2] == "baseline" {
		c := exec.Command("git", "show", "41c2b927:benchmarks/n64/crash_recovery.c")
		c.Dir = repo
		b, e := c.Output()
		must(e)
		write(filepath.Join(stage, "benchmarks/n64/crash_recovery.c"), b)
		n64 := filepath.Join(stage, "experiments/neural_composer/n64")
		run(n64, filepath.Join(out, "historical_crash_build"), "make", "native", "T64_SHAPE_STEPS_PER_SECOND=0", "NC_RSP_ENABLE=0")
		fmt.Println(hash(filepath.Join(n64, "neural_composer_audio_s0_rsp0.z64")))
		return
	}
	n64 := filepath.Join(stage, "experiments/neural_composer/n64")
	run(n64, filepath.Join(out, "rom_build"), "make", "test", "native", "T64_SHAPE_STEPS_PER_SECOND=0", "NC_RSP_ENABLE=0", "HOST_CC=cc -mcpu=apple-m2")
	built := filepath.Join(n64, "neural_composer_audio_s0_rsp0.z64")
	meta := map[string]any{"rom_sha256": hash(built), "recorded_sha256": "62fa8efc1c6e578644c9887333f2525b845d749a227947c06e4432c7a4da3793", "source_rom_sha256": hash(repo + "/experiments/neural_composer/n64/neural_composer_audio_s0_rsp0.z64"), "host_target": "Apple M2 Ultra / arm64 / apple-m2", "ares_revision": strings.TrimSpace(string(read(ar + "/.git/HEAD")))}
	s := string(read(ar + "/build_t64/build.ninja"))
	obj := block(s, "build ares/CMakeFiles/ares.dir/n64/rsp/rsp.cpp.o:")
	link := block(s, "build desktop-ui/ares.app/Contents/MacOS/ares:")
	if obj["DEFINES"] == "" || link["LINK_LIBRARIES"] == "" {
		panic("missing Ares build metadata")
	}
	ai := string(read(ar + "/ares/n64/ai/ai.cpp"))
	anchor := "stream->frame(dac.left, dac.right);"
	if strings.Count(ai, anchor) != 1 {
		panic("AI anchor changed")
	}
	ai = "extern \"C\" void t64_ai_sample(double,double,unsigned,unsigned);\n" + strings.Replace(ai, anchor, "t64_ai_sample(dac.left,dac.right,dac.frequency,io.dmaCount);\n    "+anchor, 1)
	write(filepath.Join(out, "ai_capture.cpp"), []byte(ai))
	base := []string{"clang++", "-std=c++20", "-O3", "-mcpu=apple-m2", "-DNDEBUG", "-fwrapv", "-fno-strict-aliasing", "-fno-char8_t", "-Wno-deprecated-declarations", "-Wno-parentheses", "-DMIA_LIBRARY", "-I" + ar}
	base = append(base, strings.Fields(obj["DEFINES"])...)
	base = append(base, strings.Fields(obj["INCLUDES"])...)
	a := append([]string{}, base...)
	a = append(a, "-I"+ar+"/ares/n64/ai", "-c", filepath.Join(out, "ai_capture.cpp"), "-o", filepath.Join(out, "ai_capture.o"))
	run(ar+"/build_t64", filepath.Join(out, "ai_build"), a...)
	a = append([]string{}, base...)
	a = append(a, src+"/native/ares_audio.cpp", filepath.Join(out, "ai_capture.o"), "nall/nall/CMakeFiles/nall.dir/nall.cpp.o", "nall/nall/CMakeFiles/nall.dir/sljitAllocator.cpp.o")
	a = append(a, strings.Fields(link["LINK_LIBRARIES"])...)
	a = append(a, strings.Fields(link["LINK_PATH"])...)
	a = append(a, "-Wl,-rpath,"+ar+"/.deps/ares-deps-macos-universal/lib", "-Wl,-dead_strip", "-o", filepath.Join(out, "ares_audio"))
	run(ar+"/build_t64", filepath.Join(out, "ares_build"), a...)
	for _, p := range []string{"ares_audio", "ai_capture.cpp", "ai_capture.o"} {
		meta[p+"_sha256"] = hash(filepath.Join(out, p))
	}
	for _, p := range []string{"ares/n64/ai/ai.cpp", "ares/n64/ai/io.cpp", "build_t64/ares/libares.a", "build_t64/mia/libmia.a"} {
		meta[p+"_sha256"] = hash(ar + "/" + p)
	}
	b, e := json.MarshalIndent(meta, "", "  ")
	must(e)
	write(filepath.Join(out, "build.json"), b)
	fmt.Println(string(b))
}
