package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/csv"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

const aresRoot = "/Volumes/NVM/AI_Coding_Projects/third-party/ares"

type Variant struct {
	Name    string         `json:"name"`
	Flags   map[string]int `json:"flags"`
	ROM     string         `json:"rom"`
	SHA     string         `json:"sha256"`
	Address uint64         `json:"mailbox_address"`
}

var variants = []Variant{
	{Name: "legacy_2d", Flags: map[string]int{"DREAM_UPLOAD_PERIOD": 1}},
	{Name: "baseline_3", Flags: map[string]int{}},
	{Name: "geometry_only", Flags: map[string]int{"DREAM_GEOMETRY_ONLY": 1}},
	{Name: "palette_static", Flags: map[string]int{"DREAM_PALETTE_CYCLE": 0}},
	{Name: "texture_disabled", Flags: map[string]int{"DREAM_TEXTURE_DISABLED": 1}},
	{Name: "model_disabled", Flags: map[string]int{"DREAM_NCA_ENABLE": 0}},
	{Name: "cadence_1", Flags: map[string]int{"DREAM_TEX_PERIOD": 1, "DREAM_UPLOAD_PERIOD": 1}},
	{Name: "cadence_2", Flags: map[string]int{"DREAM_TEX_PERIOD": 2, "DREAM_UPLOAD_PERIOD": 2}},
	{Name: "cadence_4", Flags: map[string]int{"DREAM_TEX_PERIOD": 4, "DREAM_UPLOAD_PERIOD": 4}},
	{Name: "cadence_8", Flags: map[string]int{"DREAM_TEX_PERIOD": 8, "DREAM_UPLOAD_PERIOD": 8}},
}
var common = map[string]int{"DREAM_CI4": 0, "DREAM_ART": 1, "DREAM_FIXED": 1, "DREAM_BG_TEX": 1, "DREAM_SCENE": 1, "DREAM_BG_FAST": 0, "DREAM_FAMILY": 0, "DREAM_UPSCALE": 0, "DREAM_CAPTURE_PIXELS": 0, "DREAM_NCA_ENABLE": 1, "DREAM_NCA_PERIOD": 3, "DREAM_ANCHOR_Q8": 0, "DREAM_TEX_PERIOD": 3, "DREAM_UPLOAD_PERIOD": 3, "DREAM_PALETTE_CYCLE": 1, "DREAM_PALETTE_STYLE": 0, "DREAM_MESH_U": 24, "DREAM_MESH_V": 12, "DREAM_SYNC_FENCE": 0, "DREAM_STAGED_FENCE": 0, "DREAM_TEXTURE_DISABLED": 0, "DREAM_GEOMETRY_ONLY": 0}
var sourceDir, out string

func must(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
func read(path string) string     { b, e := os.ReadFile(path); must(e); return string(b) }
func write(path string, b []byte) { must(os.WriteFile(path, b, 0644)) }
func js(path string, v any) {
	b, e := json.MarshalIndent(v, "", "  ")
	must(e)
	write(path, append(b, '\n'))
}
func hash(path string) string {
	f, e := os.Open(path)
	must(e)
	defer f.Close()
	h := sha256.New()
	_, e = io.Copy(h, f)
	must(e)
	return hex.EncodeToString(h.Sum(nil))
}
func command(dir, label string, timeout time.Duration, argv ...string) []byte {
	base := label
	for attempt := 2; ; attempt++ {
		if _, err := os.Stat(filepath.Join(dir, label+".stdout")); os.IsNotExist(err) {
			break
		}
		label = fmt.Sprintf("%s-attempt%d", base, attempt)
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	c := exec.CommandContext(ctx, argv[0], argv[1:]...)
	c.Dir = dir
	c.Env = append(os.Environ(), "SOURCE_DATE_EPOCH=0", "N64_INST="+filepath.Join(os.Getenv("HOME"), ".local/share/n64-toolchain"))
	var stdout, stderr bytes.Buffer
	c.Stdout = &stdout
	c.Stderr = &stderr
	start := time.Now()
	err := c.Run()
	write(filepath.Join(dir, label+".stdout"), stdout.Bytes())
	write(filepath.Join(dir, label+".stderr"), stderr.Bytes())
	js(filepath.Join(dir, label+".command.json"), map[string]any{"argv": argv, "cwd": dir, "elapsed_seconds": time.Since(start).Seconds(), "success": err == nil})
	if err != nil {
		tail := stderr.String()
		if len(tail) > 2500 {
			tail = tail[len(tail)-2500:]
		}
		must(fmt.Errorf("%s: %w\n%s", label, err, tail))
	}
	return stdout.Bytes()
}
func replace(s, old, new string) string {
	if strings.Count(s, old) != 1 {
		must(fmt.Errorf("source anchor count != 1: %.90s", old))
	}
	return strings.Replace(s, old, new, 1)
}
func flags(v Variant) []string {
	m := map[string]int{}
	for k, n := range common {
		m[k] = n
	}
	for k, n := range v.Flags {
		m[k] = n
	}
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	var f []string
	for _, k := range keys {
		f = append(f, fmt.Sprintf("-D%s=%d", k, m[k]))
	}
	return f
}
func shared() string {
	p := filepath.Dir(sourceDir)
	s := read(filepath.Join(p, "main.c"))
	s = replace(s, "#include \"../../benchmarks/n64/crash_recovery.h\"", "#include \""+filepath.Clean(filepath.Join(p, "../../benchmarks/n64/crash_recovery.h"))+"\"")
	s = replace(s, "#include \"../../benchmarks/n64/sc64aux.h\"", "#include \""+filepath.Clean(filepath.Join(p, "../../benchmarks/n64/sc64aux.h"))+"\"")
	for _, name := range []string{"image_nca_coral_weights.h", "image_nca_caustic_weights.h", "image_nca_coral_longtrain_shortguard_candidate.h", "image_nca_weights.h", "nca_weights.h"} {
		s = replace(s, "#include \""+name+"\"", "#include \""+filepath.Join(p, name)+"\"")
	}
	s = replace(s, "rdpq_mode_combiner(RDPQ_COMBINER_TEX_FLAT);", "rdpq_mode_combiner(DREAM_GEOMETRY_ONLY?RDPQ_COMBINER_FLAT:RDPQ_COMBINER_TEX_FLAT);")
	return s
}
func guest(s string) string {
	s = replace(s, "int main(void) {", "volatile uint32_t cadence_mail[2+256*5];\nint main(void) {")
	s = replace(s, "    for(;;frame++) {", "    volatile uint32_t *mail=(volatile uint32_t *)((uintptr_t)cadence_mail|0x20000000u);\n    mail[0]=0;mail[1]=0;\n    for(;;frame++) {\n        if(frame==256) {mail[0]=0x43414431u;while(1) wait_ms(100);}")
	s = replace(s, "        if((frame%DREAM_TEX_PERIOD)==0) update_texture();", "        uint32_t tex_begin=TICKS_READ();\n        if(frame==0 || (!DREAM_TEXTURE_DISABLED && (frame%DREAM_TEX_PERIOD)==0)) update_texture();\n        uint32_t texture_ticks=TICKS_SINCE(tex_begin);")
	s = replace(s, "        rdpq_tex_upload(TILE0,&tex,&parms);", "        uint32_t upload_begin=TICKS_READ();\n        bool uploaded=(frame==0 || (!DREAM_TEXTURE_DISABLED && frame%DREAM_UPLOAD_PERIOD==0));\n        if(uploaded) rdpq_tex_upload(TILE0,&tex,&parms);\n        uint32_t upload_ticks=TICKS_SINCE(upload_begin);")
	s = replace(s, "        tick_nca_acc+=model_ticks;", "        mail[2+frame*5]=draw_ticks;mail[3+frame*5]=texture_ticks;\n        mail[4+frame*5]=upload_ticks;mail[5+frame*5]=model_ticks;mail[6+frame*5]=uploaded;\n        mail[1]=frame+1;\n        tick_nca_acc+=model_ticks;")
	return s
}
func build() {
	s := shared()
	write(filepath.Join(out, "shared.c"), []byte(s))
	g := guest(s)
	write(filepath.Join(out, "guest.c"), []byte(g))
	h := strings.Split(s, "int main(void) {")[0]
	for _, inc := range []string{"#include <libdragon.h>", "#include \"" + filepath.Clean(filepath.Join(filepath.Dir(sourceDir), "../../benchmarks/n64/crash_recovery.h")) + "\"", "#include \"" + filepath.Clean(filepath.Join(filepath.Dir(sourceDir), "../../benchmarks/n64/sc64aux.h")) + "\""} {
		h = replace(h, inc, "")
	}
	write(filepath.Join(out, "host_shared.inc"), []byte(h))
	p := filepath.Clean(filepath.Join(sourceDir, "../../../benchmarks/n64"))
	sdk := filepath.Join(os.Getenv("HOME"), ".local/share/n64-toolchain")
	for i := range variants {
		v := &variants[i]
		d := filepath.Join(out, v.Name)
		must(os.MkdirAll(d, 0755))
		v.ROM = filepath.Join(d, v.Name+".z64")
		f := strings.Join(flags(*v), " ")
		mk := fmt.Sprintf("N64_INST := %s\nBUILD_DIR := obj\nN64_ROM_TITLE := Dream Cadence\nN64_ROM_ELFCOMPRESS := 0\nCFLAGS += %s\ninclude $(N64_INST)/include/n64.mk\nLDFLAGS += --wrap=debug_assert_func_f\n.DEFAULT_GOAL := all\nall: %s.z64\n%s.z64: obj/%s.elf\nobj/main.o: ../guest.c\n\t@mkdir -p obj\n\t$(CC) -c $(CFLAGS) -o $@ $<\nobj/sc64aux.o: %s/sc64aux.c\n\t@mkdir -p obj\n\t$(CC) -c $(CFLAGS) -o $@ $<\nobj/crash_recovery.o: %s/crash_recovery.c\n\t@mkdir -p obj\n\t$(CC) -c $(CFLAGS) -o $@ $<\nobj/%s.elf: obj/main.o obj/sc64aux.o obj/crash_recovery.o\n", sdk, f, v.Name, v.Name, v.Name, p, p, v.Name)
		write(filepath.Join(d, "Makefile"), []byte(mk))
		command(d, "rom_build", 2*time.Minute, "make", "-j2", "all")
		v.SHA = hash(v.ROM)
		nm := command(d, "symbols", time.Minute, filepath.Join(sdk, "bin/mips64-elf-nm"), "-n", filepath.Join(d, "obj", v.Name+".elf"))
		for _, line := range strings.Split(string(nm), "\n") {
			cols := strings.Fields(line)
			if len(cols) == 3 && cols[2] == "cadence_mail" {
				a, e := strconv.ParseUint(cols[0], 16, 64)
				must(e)
				v.Address = a & 0x1fffffff
			}
		}
		if v.Address == 0 {
			must(fmt.Errorf("%s: mailbox absent", v.Name))
		}
		argv := []string{"clang", "-std=c17", "-O3", "-mcpu=apple-m2", "-ffp-contract=off", "-Wno-unused-function", "-I" + out}
		argv = append(argv, flags(*v)...)
		argv = append(argv, filepath.Join(sourceDir, "native/host.c"), "-o", filepath.Join(d, "host"))
		command(d, "host_compile", time.Minute, argv...)
		fmt.Println("built", v.Name, v.SHA[:12])
		js(filepath.Join(out, "build_manifest.json"), variants)
	}
	// A fresh independent build tests byte reproducibility without deleting artifacts.
	d := filepath.Join(out, "rebuild")
	must(os.MkdirAll(d, 0755))
	write(filepath.Join(d, "Makefile"), []byte(read(filepath.Join(out, "cadence_4/Makefile"))))
	command(d, "repro_build", 2*time.Minute, "make", "-j2", "all")
	got := hash(filepath.Join(d, "cadence_4.z64"))
	if got != variants[8].SHA {
		must(fmt.Errorf("independent ROM rebuild differs"))
	}
	js(filepath.Join(out, "reproducibility.json"), map[string]any{"variant": "cadence_4", "byte_identical": true, "sha256": got, "independent_build_directory": d})
}
func ninjaBlock(s, prefix string) map[string]string {
	m := map[string]string{}
	active := false
	for _, line := range strings.Split(s, "\n") {
		if strings.HasPrefix(line, prefix) {
			active = true
			continue
		}
		if active {
			if !strings.HasPrefix(line, "  ") {
				break
			}
			k, v, ok := strings.Cut(strings.TrimSpace(line), " = ")
			if ok {
				m[k] = v
			}
		}
	}
	return m
}
func aresBuild() {
	s := read(filepath.Join(aresRoot, "build_t64/build.ninja"))
	obj := ninjaBlock(s, "build ares/CMakeFiles/ares.dir/n64/rsp/rsp.cpp.o:")
	link := ninjaBlock(s, "build desktop-ui/ares.app/Contents/MacOS/ares:")
	if obj["DEFINES"] == "" || link["LINK_LIBRARIES"] == "" {
		must(fmt.Errorf("ares build metadata absent"))
	}
	argv := []string{"clang++", "-std=c++20", "-O3", "-mcpu=apple-m2", "-DNDEBUG", "-fwrapv", "-fno-strict-aliasing", "-fno-char8_t", "-Wno-deprecated-declarations", "-Wno-parentheses", "-DMIA_LIBRARY", "-I" + aresRoot}
	argv = append(argv, strings.Fields(obj["DEFINES"])...)
	argv = append(argv, strings.Fields(obj["INCLUDES"])...)
	argv = append(argv, filepath.Join(sourceDir, "native/ares_cpu.cpp"), "nall/nall/CMakeFiles/nall.dir/nall.cpp.o", "nall/nall/CMakeFiles/nall.dir/sljitAllocator.cpp.o")
	argv = append(argv, strings.Fields(link["LINK_LIBRARIES"])...)
	argv = append(argv, strings.Fields(link["LINK_PATH"])...)
	argv = append(argv, "-Wl,-rpath,"+filepath.Join(aresRoot, ".deps/ares-deps-macos-universal/lib"), "-Wl,-dead_strip", "-o", filepath.Join(out, "ares_cpu"))
	// Store logs in output while compilation resolves relative library paths in the existing build.
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	c := exec.CommandContext(ctx, argv[0], argv[1:]...)
	c.Dir = filepath.Join(aresRoot, "build_t64")
	var so, se bytes.Buffer
	c.Stdout = &so
	c.Stderr = &se
	err := c.Run()
	write(filepath.Join(out, "ares_compile.stdout"), so.Bytes())
	write(filepath.Join(out, "ares_compile.stderr"), se.Bytes())
	js(filepath.Join(out, "ares_compile.command.json"), map[string]any{"argv": argv, "cwd": c.Dir})
	must(err)
	command(out, "ares_arch", time.Minute, "file", filepath.Join(out, "ares_cpu"))
	command(out, "host_target", time.Minute, "clang", "-###", "-mcpu=apple-m2", "-c", filepath.Join(sourceDir, "native/host.c"))
}
func host() {
	for _, v := range variants {
		d := filepath.Join(out, v.Name)
		command(d, "host_run", time.Minute, filepath.Join(d, "host"), filepath.Join(d, "host.csv"), filepath.Join(d, "frames.rgb"))
		fmt.Println("host", v.Name)
		command(d, "video", time.Minute, "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "320x240", "-framerate", "60", "-i", filepath.Join(d, "frames.rgb"), "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", filepath.Join(d, "host.mp4"))
	}
	strip()
}
func banner(path, text string) {
	// Tiny bitmap labels avoid optional ffmpeg font-library dependencies.
	glyphs := map[rune]string{
		'A': "01110/10001/10001/11111/10001/10001/10001", 'B': "11110/10001/10001/11110/10001/10001/11110",
		'C': "01111/10000/10000/10000/10000/10000/01111", 'D': "11110/10001/10001/10001/10001/10001/11110",
		'E': "11111/10000/10000/11110/10000/10000/11111", 'G': "01111/10000/10000/10111/10001/10001/01111",
		'H': "10001/10001/10001/11111/10001/10001/10001", 'I': "11111/00100/00100/00100/00100/00100/11111",
		'L': "10000/10000/10000/10000/10000/10000/11111", 'M': "10001/11011/10101/10101/10001/10001/10001",
		'N': "10001/11001/10101/10011/10001/10001/10001", 'O': "01110/10001/10001/10001/10001/10001/01110",
		'P': "11110/10001/10001/11110/10000/10000/10000", 'R': "11110/10001/10001/11110/10100/10010/10001",
		'S': "01111/10000/10000/01110/00001/00001/11110", 'T': "11111/00100/00100/00100/00100/00100/00100",
		'U': "10001/10001/10001/10001/10001/10001/01110", 'X': "10001/10001/01010/00100/01010/10001/10001",
		'Y': "10001/10001/01010/00100/00100/00100/00100", '2': "01110/10001/00001/00010/00100/01000/11111",
		'1': "00100/01100/00100/00100/00100/00100/01110", '3': "11110/00001/00001/01110/00001/00001/11110",
		'4': "00010/00110/01010/10010/11111/00010/00010", '8': "01110/10001/10001/01110/10001/10001/01110",
		'_': "00000/00000/00000/00000/00000/00000/11111", ' ': "00000/00000/00000/00000/00000/00000/00000",
	}
	im := image.NewRGBA(image.Rect(0, 0, 240, 22))
	for y := 0; y < 22; y++ {
		for x := 0; x < 240; x++ {
			im.Set(x, y, color.RGBA{0, 0, 0, 255})
		}
	}
	x := 3
	for _, c := range strings.ToUpper(text) {
		g, ok := glyphs[c]
		if !ok {
			must(fmt.Errorf("missing glyph %c", c))
		}
		for y, line := range strings.Split(g, "/") {
			for dx, b := range line {
				if b == '1' {
					im.Set(x+dx, y+7, color.White)
				}
			}
		}
		x += 6
	}
	f, e := os.Create(path)
	must(e)
	must(png.Encode(f, im))
	must(f.Close())
}
func strip() {
	argv := []string{"ffmpeg", "-hide_banner", "-loglevel", "error", "-y"}
	var filters, inputs []string
	for i, v := range variants {
		labelFile := filepath.Join(out, v.Name, "label.png")
		banner(labelFile, v.Name+" HOST")
		argv = append(argv, "-i", filepath.Join(out, v.Name, "host.mp4"), "-i", labelFile)
		label := fmt.Sprintf("v%d", i)
		filters = append(filters, fmt.Sprintf("[%d:v]scale=240:180,pad=240:202:0:22:color=black[b%d];[b%d][%d:v]overlay=0:0[%s]", i*2, i, i, i*2+1, label))
		inputs = append(inputs, "["+label+"]")
	}
	filters = append(filters, strings.Join(inputs, "")+"xstack=inputs=10:layout=0_0|240_0|480_0|720_0|960_0|0_202|240_202|480_202|720_202|960_202[v]")
	argv = append(argv, "-filter_complex_threads", "1", "-filter_complex", strings.Join(filters, ";"), "-map", "[v]", "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", filepath.Join(out, "side_by_side_host.mp4"))
	command(out, "strip", 2*time.Minute, argv...)
}
func ares() {
	aresBuild()
	for _, v := range variants {
		d := filepath.Join(out, v.Name)
		b, err := os.ReadFile(filepath.Join(d, "ares.stdout"))
		if err != nil {
			b = command(d, "ares", 3*time.Minute, filepath.Join(out, "ares_cpu"), v.ROM, strconv.FormatUint(v.Address, 10))
		}
		start := bytes.Index(b, []byte("frame,frame_ticks,"))
		if start < 0 {
			must(fmt.Errorf("%s: unexpected ares CSV header", v.Name))
		}
		write(filepath.Join(d, "ares.csv"), b[start:])
		rows(filepath.Join(d, "ares.csv"))
		fmt.Println("ares", v.Name)
	}
}
func rows(path string) [][]string {
	f, e := os.Open(path)
	must(e)
	defer f.Close()
	r, e := csv.NewReader(f).ReadAll()
	must(e)
	if len(r) != 257 {
		must(fmt.Errorf("%s: expected 256 frame rows", path))
	}
	return r[1:]
}
func num(s string) float64 { v, e := strconv.ParseFloat(s, 64); must(e); return v }
func analyze() {
	pairs := paired()
	var summaries []map[string]any
	var table strings.Builder
	table.WriteString("| Variant | CPU-only Ares frame ms | CPU texture build µs/frame | CPU upload record µs/frame | HOST temporal 1−SSIM | HOST paired mean / p95 1−SSIM | HOST palette energy | texture changes /255 |\n|---|---:|---:|---:|---:|---:|---:|---:|\n")
	for _, v := range variants {
		d := filepath.Join(out, v.Name)
		h := rows(filepath.Join(d, "host.csv"))
		a := rows(filepath.Join(d, "ares.csv"))
		var ss, pe, mae, changes, ft, tb, up, uploads float64
		for i := 1; i < 256; i++ {
			ss += num(h[i][4])
			mae += num(h[i][5])
			pe += num(h[i][6])
			changes += num(h[i][7])
			ft += num(a[i][1])
			tb += num(a[i][2])
			up += num(a[i][3])
			uploads += num(a[i][5])
		}
		ft = ft / 255 / 46875
		tb = tb / 255 / 46.875
		up = up / 255 / 46.875
		ss /= 255
		pe /= 255
		mae /= 255
		summaries = append(summaries, map[string]any{"name": v.Name, "emulator_cpu_only_frame_ms": ft, "emulator_texture_build_us_per_frame": tb, "emulator_upload_record_us_per_frame": up, "upload_count_after_initial": uploads, "host_one_minus_ssim": ss, "host_rgb_mae": mae, "host_palette_energy": pe, "texture_changes": changes, "paired": pairs[v.Name], "rendered_ares_frame_ms": nil, "rdp_upload_execution_us": nil})
		fmt.Fprintf(&table, "| %s | %.4f | %.3f | %.3f | %.6f | %.6f / %.6f | %.6f | %.0f |\n", v.Name, ft, tb, up, ss, pairs[v.Name]["mean"], pairs[v.Name]["p95"], pe, changes)
	}
	js(filepath.Join(out, "summary.json"), summaries)
	write(filepath.Join(out, "curve.md"), []byte(table.String()))
	choice := 1
	for _, n := range []int{1, 2, 4, 8} {
		p := pairs[fmt.Sprintf("cadence_%d", n)]
		if p["mean"] <= .01 && p["p95"] <= .03 {
			choice = n
		}
	}
	js(filepath.Join(out, "recommendation.json"), map[string]any{"texture_period": choice, "provisional": true, "basis": "HOST paired-fidelity thresholds; EMULATOR CPU-only submission cost", "rendered_ares_qualified": false, "physical_qualified": false})
	pins := map[string]string{}
	for _, name := range []string{"run.go", "paired.go", "handoff.go", "run_test.go", "go.mod", "native/host.c", "native/ares_cpu.cpp", "../main.c", "../image_nca_weights.h"} {
		pins[name] = hash(filepath.Join(sourceDir, name))
	}
	for _, name := range []string{"ares/n64/rdp/render.cpp", "ares/n64/vulkan/vulkan.cpp", "build_t64/ares/libares.a", "build_t64/mia/libmia.a"} {
		pins["ares-local/"+name] = hash(filepath.Join(aresRoot, name))
	}
	for _, name := range []string{"REPORT.md", "physical_manifest.json"} {
		if _, err := os.Stat(filepath.Join(sourceDir, name)); err == nil {
			pins[name] = hash(filepath.Join(sourceDir, name))
		}
	}
	for _, name := range []string{"guest.c", "shared.c", "host_shared.inc", "ares_cpu", "side_by_side_host.mp4", "summary.json", "paired_summary.json", "build_manifest.json", "reproducibility.json"} {
		pins[name] = hash(filepath.Join(out, name))
	}
	for _, v := range variants {
		for _, name := range []string{"host.csv", "ares.csv", "paired.csv", "host.mp4", "frames.rgb"} {
			pins[v.Name+"/"+name] = hash(filepath.Join(out, v.Name, name))
		}
	}
	js(filepath.Join(out, "evidence_hashes.json"), pins)
	fmt.Print(table.String())
}
func main() {
	stage := flag.String("stage", "all", "build, host, strip, ares, analyze, verify or all")
	flag.StringVar(&out, "output", "/Volumes/NVM/Tensor64-Private/working/t32-cadence-v1-sol", "durable evidence directory")
	flag.Parse()
	var e error
	sourceDir, e = os.Getwd()
	must(e)
	if filepath.Base(sourceDir) != "cadence_pair_v1" {
		must(fmt.Errorf("run from cadence_pair_v1"))
	}
	must(os.MkdirAll(out, 0755))
	if *stage != "build" && *stage != "all" {
		must(json.Unmarshal([]byte(read(filepath.Join(out, "build_manifest.json"))), &variants))
	}
	if *stage == "build" || *stage == "all" {
		build()
	}
	if *stage == "host" || *stage == "all" {
		host()
	}
	if *stage == "ares" || *stage == "all" {
		ares()
	}
	if *stage == "strip" {
		strip()
	}
	if *stage == "analyze" || *stage == "all" {
		analyze()
	}
	if *stage == "verify" || *stage == "all" {
		verifyAndManifest()
	}
	if !strings.Contains("|build|host|strip|ares|analyze|verify|all|", "|"+*stage+"|") {
		must(fmt.Errorf("unknown stage"))
	}
}
