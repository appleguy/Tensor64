// Host/EMULATOR only. Snapshot builds, deterministic replay, bounded captures.
package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"
)

const repo = "/Volumes/NVM/AI_Coding_Projects/Tensor64"
const life = repo + "/experiments/neural_life"
const toolchain = "/Users/tech/.local/share/n64-toolchain"
const accepted = "5cf3adf7b396c4e508a5b9a63b80161e3b3bb36c47458508ba2ea512aad17426"

type variant struct {
	Name, Revision, Seed, Build string
	Version                     int
}
type receipt struct {
	WallMS int64             `json:"wall_ms"`
	Kind   string            `json:"kind"`
	Fields map[string]string `json:"fields"`
}
type capture struct {
	MS  int64
	RGB []byte
}

func must(err error) {
	if err != nil {
		panic(err)
	}
}
func writeJSON(path string, v any) {
	b, e := json.MarshalIndent(v, "", "  ")
	must(e)
	must(os.WriteFile(path, append(b, '\n'), 0644))
}
func copyFile(src, dst string) {
	b, e := os.ReadFile(src)
	must(e)
	must(os.MkdirAll(filepath.Dir(dst), 0755))
	must(os.WriteFile(dst, b, 0644))
}
func gitFile(rev, path string) []byte {
	b, e := exec.Command("git", "-C", repo, "show", rev+":"+path).Output()
	must(e)
	return b
}
func command(dir, log string, argv ...string) {
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
	defer cancel()
	c := exec.CommandContext(ctx, argv[0], argv[1:]...)
	c.Dir = dir
	out, e := os.Create(log + ".stdout.txt")
	must(e)
	defer out.Close()
	errout, e := os.Create(log + ".stderr.txt")
	must(e)
	defer errout.Close()
	c.Stdout = out
	c.Stderr = errout
	if e := c.Run(); e != nil {
		panic(fmt.Sprintf("%s: %v; see %s.stderr.txt", argv[0], e, log))
	}
}
func replaceOnce(s, old, new string) string {
	if strings.Count(s, old) != 1 {
		panic("source anchor not unique: " + old)
	}
	return strings.Replace(s, old, new, 1)
}
func flags(v variant) []string {
	r := []string{"LIFE_HIRES=1", "LIFE_CPU_ART=1", "LIFE_COMPACT_VIDEO=1", "LIFE_CPU_CACHED_FB=1", "LIFE_MICRODOMAINS=1", "LIFE_CLEAN_ART=1", "LIFE_SEPARATE_CADENCE=1", "LIFE_MACRO_PERIOD=3", "LIFE_MICRO_PERIOD=2", fmt.Sprint("LIFE_VERSION_TAG=", v.Version), "LIFE_VERSION_CELLS=1", "LIFE_FILAMENTS=0", "LIFE_CAPTURE_PIXELS=0", "LIFE_RSP_FINE=0", "LIFE_FINE_BANDS=2"}
	if v.Version == 17 {
		return append(r, "LIFE_FINE_WORLD=1", "LIFE_WAIT_MS=0", "LIFE_PROFILE=1")
	}
	return append(r, "LIFE_FINE_WORLD=0", "LIFE_WAIT_MS=55", "LIFE_PROFILE=0")
}
func prepare(root, out string, v *variant) {
	v.Build = filepath.Join(root, v.Name)
	base := filepath.Join(v.Build, "experiments/neural_life")
	must(os.MkdirAll(base, 0755))
	for _, f := range []string{"Makefile", "main.c", "weights.h", "filesystem/readme.txt"} {
		p := "experiments/neural_life/" + f
		b := gitFile(v.Revision, p)
		must(os.MkdirAll(filepath.Dir(filepath.Join(v.Build, p)), 0755))
		must(os.WriteFile(filepath.Join(v.Build, p), b, 0644))
	}
	if v.Version == 17 {
		must(os.WriteFile(filepath.Join(base, "fine_world.h"), gitFile(v.Revision, "experiments/neural_life/fine_world.h"), 0644))
	}
	for _, f := range []string{"crash_recovery.c", "crash_recovery.h", "sc64aux.c", "sc64aux.h", "hardware_telemetry.h"} {
		p := "benchmarks/n64/" + f
		must(os.MkdirAll(filepath.Dir(filepath.Join(v.Build, p)), 0755))
		must(os.WriteFile(filepath.Join(v.Build, p), gitFile(v.Revision, p), 0644))
	}
	for _, f := range []string{"host_driver.c", "pair_hooks.h"} {
		copyFile(filepath.Join(life, "pair_v17_v16", f), filepath.Join(base, f))
	}
	copyFile(filepath.Join(life, "pair_v17_v16/host_shim.h"), filepath.Join(base, "libdragon.h"))
	original, e := os.ReadFile(filepath.Join(base, "main.c"))
	must(e)
	s := string(original)
	anchor := "static void __attribute__((noreturn)) cpu_art_loop(surface_t *visible){"
	at := strings.Index(s, anchor)
	if at < 0 {
		panic("cpu loop not found")
	}
	kernel := s[:at] + "\n#endif /* LIFE_CPU_ART prefix */\n"
	must(os.WriteFile(filepath.Join(base, "main_kernel.c"), []byte(kernel), 0644))
	compileHost(base, out, *v)
	// Shim only belongs to the host compiler, never to the N64 include path.
	must(os.Rename(filepath.Join(base, "libdragon.h"), filepath.Join(base, "host_shim.saved")))
	s = replaceOnce(s, anchor, "#include \"pair_hooks.h\"\n"+anchor)
	start := strings.Index(s, anchor)
	prefix := s[:start]
	end := strings.Index(s[start:], "static void render_wedges(void)") + start
	if end < start {
		panic("render anchor missing")
	}
	loop := s[start:end]
	tail := s[end:]
	loop = replaceOnce(loop, "    reset_world();\n", "    rng=PAIR_SEED;\n    reset_world();\n")
	loop = replaceOnce(loop, "    for(frame=1;;frame++){", "    pair_start();\n    for(frame=1;;frame++){")
	controlStart := strings.Index(loop, "        joypad_poll();")
	controlEnd := strings.Index(loop[controlStart:], "        if(held.z)disturbance(2,cursor_x,cursor_y,3);") + controlStart
	if controlStart < 0 || controlEnd < controlStart {
		panic("control anchors missing")
	}
	controlEnd += len("        if(held.z)disturbance(2,cursor_x,cursor_y,3);")
	loop = loop[:controlStart] + "        pair_controls();" + loop[controlEnd:]
	if v.Version == 17 {
		loop = replaceOnce(loop, "        if(LIFE_WAIT_MS)wait_ms(LIFE_WAIT_MS);", "        pair_sample(visible);\n        if(LIFE_WAIT_MS)wait_ms(LIFE_WAIT_MS);")
	} else {
		loop = replaceOnce(loop, "        wait_ms(55);", "        pair_sample(visible);\n        wait_ms(55);")
	}
	must(os.WriteFile(filepath.Join(base, "main.c"), []byte(prefix+loop+tail), 0644))
	must(os.WriteFile(filepath.Join(base, "experiment.mk"), []byte("override CFLAGS += -DPAIR_SEED="+v.Seed+"\n"), 0644))
	args := []string{"make", "-f", "Makefile", "-f", "experiment.mk", "N64_INST=" + toolchain, "BUILD_DIR=build", "ROM_NAME=paired", "V=1"}
	args = append(args, flags(*v)...)
	command(base, filepath.Join(out, v.Name+"-rom-build"), args...)
	copyFile(filepath.Join(base, "paired.z64"), filepath.Join(out, v.Name+".z64"))
}
func compileHost(base, out string, v variant) {
	hostargs := []string{"/usr/bin/clang", "-std=c11", "-D_POSIX_C_SOURCE=200809L", "-O3", "-mcpu=apple-m2", "-ffp-contract=off", "-Wno-unused-function", "-I", base, "-DPAIR_HOST=1", "-DPAIR_SEED=" + v.Seed}
	for _, f := range flags(v) {
		hostargs = append(hostargs, "-D"+f)
	}
	hostargs = append(hostargs, filepath.Join(base, "host_driver.c"), "-lm", "-o", filepath.Join(base, "host"))
	command(base, filepath.Join(out, v.Name+"-host-build"), hostargs...)
}
func fields(line string) (string, map[string]string) {
	pos := strings.Index(line, "PAIR,")
	if pos < 0 {
		return "", nil
	}
	p := strings.Split(strings.TrimSpace(line[pos:]), ",")
	if len(p) < 2 {
		return "", nil
	}
	m := map[string]string{}
	for _, s := range p[2:] {
		q := strings.SplitN(s, "=", 2)
		if len(q) == 2 {
			m[q[0]] = q[1]
		}
	}
	return p[1], m
}
func runCapture(out string, v variant, emulator bool) error {
	name := v.Name + "-host"
	argv := []string{filepath.Join(v.Build, "experiments/neural_life/host"), "paced"}
	if emulator {
		name = v.Name + "-ares"
		argv = []string{"/Applications/ares.app/Contents/MacOS/ares", "--system", "Nintendo 64", "--no-file-prompt", "--setting", "Audio/Driver=None", "--setting", "Video/Driver=None", "--setting", "Input/Defocus=Allow", "--setting", "Nintendo64/ExpansionPak=true", filepath.Join(out, v.Name+".z64")}
	}
	log, e := os.Create(filepath.Join(out, name+".log"))
	if e != nil {
		return e
	}
	defer log.Close()
	errout, e := os.Create(filepath.Join(out, name+".stderr.txt"))
	if e != nil {
		return e
	}
	defer errout.Close()
	receipts, e := os.Create(filepath.Join(out, name+".receipts.jsonl"))
	if e != nil {
		return e
	}
	defer receipts.Close()
	enc := json.NewEncoder(receipts)
	c := exec.Command(argv[0], argv[1:]...)
	c.Dir = out
	if emulator {
		// Ares hardcodes acceleration on. Granite supports this library override.
		// libSystem loads successfully but has no vkGetInstanceProcAddr, so the
		// loader returns false before loading Vulkan/MoltenVK or opening a GPU.
		c.Env = append(os.Environ(), "GRANITE_VULKAN_LIBRARY=/usr/lib/libSystem.B.dylib")
	}
	c.Stderr = errout
	pipe, e := c.StdoutPipe()
	if e != nil {
		return e
	}
	start := time.Now()
	if e = c.Start(); e != nil {
		return e
	}
	timer := time.AfterFunc(72*time.Second, func() { _ = c.Process.Signal(os.Interrupt) })
	defer timer.Stop()
	kill := time.AfterFunc(76*time.Second, func() { _ = c.Process.Kill() })
	defer kill.Stop()
	r := bufio.NewReaderSize(pipe, 128*1024)
	samples, events, pixels := 0, 0, 0
	accelerationBlocked := false
	for {
		line, err := r.ReadString('\n')
		if len(line) > 0 {
			if emulator && strings.Contains(line, "Vulkan init failed: No RDP rendering support") {
				accelerationBlocked = true
			}
			if emulator && strings.Contains(line, "Vulkan Enabled") {
				_ = c.Process.Kill()
				_ = c.Wait()
				return fmt.Errorf("%s initialized GPU backend", name)
			}
			_, _ = io.WriteString(log, line)
			kind, m := fields(line)
			if kind != "" && kind != "PIX" && kind != "PIX_END" {
				must(enc.Encode(receipt{time.Since(start).Milliseconds(), kind, m}))
				if kind == "METRIC" {
					samples++
				}
				if kind == "EVENT" {
					events++
				}
				if kind == "PIX_BEGIN" {
					pixels++
				}
			}
		}
		if err != nil {
			if err != io.EOF {
				return err
			}
			break
		}
	}
	err := c.Wait()
	writeJSON(filepath.Join(out, name+".run.json"), map[string]any{"evidence_class": map[bool]string{false: "HOST_REFERENCE", true: "EMULATOR"}[emulator], "wall_seconds": time.Since(start).Seconds(), "wall_budget_seconds": 72, "metrics": samples, "events": events, "captures": pixels, "exit": fmt.Sprint(err), "argv": argv, "gpu_loader_blocked": accelerationBlocked})
	if emulator && !accelerationBlocked {
		return fmt.Errorf("%s missing CPU-only backend confirmation", name)
	}
	if samples < 2 || events != 6 || pixels < 2 {
		return fmt.Errorf("%s incomplete: metrics=%d events=%d pixels=%d", name, samples, events, pixels)
	}
	return nil
}
func number(m map[string]string, key string) int { i, e := strconv.Atoi(m[key]); must(e); return i }
func loadCaptures(path string, wall bool) []capture {
	f, e := os.Open(path)
	must(e)
	defer f.Close()
	r := bufio.NewReader(f)
	var result []capture
	var rgb []byte
	w, h, sx, sy, row := 0, 0, 0, 0, 0
	var ms int64
	var wallTimes []int64
	if wall {
		b, e := os.ReadFile(strings.TrimSuffix(path, ".log") + ".receipts.jsonl")
		must(e)
		for _, line := range bytes.Split(b, []byte{'\n'}) {
			if len(line) == 0 {
				continue
			}
			var rec receipt
			must(json.Unmarshal(line, &rec))
			if rec.Kind == "PIX_BEGIN" {
				wallTimes = append(wallTimes, rec.WallMS)
			}
		}
	}
	for {
		line, err := r.ReadString('\n')
		kind, m := fields(line)
		switch kind {
		case "PIX_BEGIN":
			w = number(m, "w")
			h = number(m, "h")
			sx = number(m, "sx")
			sy = number(m, "sy")
			if w*sx != 256 || h*sy != 240 {
				panic("invalid dimensions")
			}
			row = 0
			rgb = make([]byte, 256*240*3)
			ms = int64(number(m, "ms"))
			if wall {
				if len(result) >= len(wallTimes) {
					panic("missing receipt")
				}
				ms = wallTimes[len(result)]
			}
		case "PIX":
			if number(m, "row") != row {
				panic("missing pixel row")
			}
			data, e := hex.DecodeString(m["data"])
			must(e)
			if len(data) != w*2 {
				panic("pixel row width")
			}
			for x := 0; x < w; x++ {
				c := uint16(data[2*x])<<8 | uint16(data[2*x+1])
				col := [3]byte{byte(((c >> 11) & 31) * 255 / 31), byte(((c >> 6) & 31) * 255 / 31), byte(((c >> 1) & 31) * 255 / 31)}
				for yy := 0; yy < sy; yy++ {
					for xx := 0; xx < sx; xx++ {
						off := ((row*sy+yy)*256 + x*sx + xx) * 3
						copy(rgb[off:off+3], col[:])
					}
				}
			}
			row++
		case "PIX_END":
			if row != h {
				panic("incomplete framebuffer")
			}
			result = append(result, capture{ms, rgb})
		}
		if err != nil {
			if err != io.EOF {
				panic(err)
			}
			break
		}
	}
	if len(result) == 0 {
		panic("no frames in " + path)
	}
	return result
}
func video(out, kind string, native bool) {
	wall := kind == "ares"
	left := loadCaptures(filepath.Join(out, "v16-default-"+kind+".log"), wall)
	right := loadCaptures(filepath.Join(out, "v17-default-"+kind+".log"), wall)
	scale, suffix, quality := "scale=1024:480:flags=neighbor", "", "18"
	if native {
		scale, suffix, quality = "null", "-native", "22"
	}
	argv := []string{"-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "512x240", "-framerate", "10", "-i", "pipe:0", "-vf", scale, "-c:v", "libx264", "-threads", "2", "-crf", quality, "-pix_fmt", "yuv420p", "-movflags", "+faststart", filepath.Join(out, kind+"-side-by-side"+suffix+".mp4")}
	c := exec.Command("/opt/homebrew/bin/ffmpeg", argv...)
	p, e := c.StdinPipe()
	must(e)
	c.Stderr = os.Stderr
	must(c.Start())
	li, ri := 0, 0
	frame := make([]byte, 512*240*3)
	for n := 0; n < 720; n++ {
		ms := int64(n * 100)
		for li+1 < len(left) && left[li+1].MS <= ms {
			li++
		}
		for ri+1 < len(right) && right[ri+1].MS <= ms {
			ri++
		}
		for y := 0; y < 240; y++ {
			if ms >= left[li].MS {
				copy(frame[y*1536:y*1536+768], left[li].RGB[y*768:(y+1)*768])
			}
			if ms >= right[ri].MS {
				copy(frame[y*1536+768:(y+1)*1536], right[ri].RGB[y*768:(y+1)*768])
			}
		}
		_, e = p.Write(frame)
		must(e)
	}
	must(p.Close())
	must(c.Wait())
}

func analyze(out string) {
	rows := []map[string]any{}
	for _, version := range []string{"v16", "v17"} {
		for _, seed := range []string{"default", "seed17"} {
			for _, engine := range []string{"host", "ares"} {
				name := version + "-" + seed + "-" + engine
				b, e := os.ReadFile(filepath.Join(out, name+".receipts.jsonl"))
				must(e)
				var metrics, events []receipt
				for _, line := range bytes.Split(b, []byte{'\n'}) {
					if len(line) == 0 {
						continue
					}
					var rec receipt
					must(json.Unmarshal(line, &rec))
					if rec.Kind == "METRIC" {
						metrics = append(metrics, rec)
					}
					if rec.Kind == "EVENT" {
						events = append(events, rec)
					}
				}
				if len(metrics) < 2 {
					panic("insufficient metrics: " + name)
				}
				first, last := metrics[0], metrics[len(metrics)-1]
				thin, largest, colonies, area := 0., 0., 0., 0.
				turnover, motion, elapsed := 0., 0., 0.
				maxSeams := 0
				for i, r := range metrics {
					f := r.Fields
					active := number(f, "fine_active")
					if active > 0 {
						thin += float64(number(f, "fine_thin")) / float64(active)
					}
					largest += float64(number(f, "fine_largest"))
					colonies += float64(number(f, "colonies"))
					area += float64(number(f, "area"))
					if number(f, "seam_errors") > maxSeams {
						maxSeams = number(f, "seam_errors")
					}
					if i > 0 {
						prev := number(metrics[i-1].Fields, "ms")
						now := number(f, "ms")
						crossesReset := (prev < 24000 && now >= 24000) || (prev < 30000 && now >= 30000)
						if !crossesReset {
							turnover += float64(number(f, "turnover"))
							motion += float64(number(f, "boundary_motion"))
							elapsed += float64(now - prev)
						}
					}
				}
				n := float64(len(metrics))
				cells := 3072.
				if version == "v17" {
					cells = 15360
				}
				rate := 0.
				if engine == "ares" {
					rate = float64(number(last.Fields, "frame")-number(first.Fields, "frame")) * 1000 / float64(last.WallMS-first.WallMS)
				}
				rows = append(rows, map[string]any{"name": name, "class": map[bool]string{true: "EMULATOR", false: "HOST_REFERENCE"}[engine == "ares"], "samples": len(metrics), "events": events, "first": first, "last": last, "fine_thin_fraction": thin / n, "fine_largest_component_cells_mean": largest / n, "fine_largest_component_area_fraction": largest / n / cells, "colonies_mean": colonies / n, "macro_area_mean": area / n, "area_turnover_cells_per_sim_minute": turnover * 60000 / elapsed, "boundary_motion_cells_per_sim_minute": motion * 60000 / elapsed, "measured_nonreset_simulated_ms": elapsed, "emulator_frames_per_host_second": rate, "emulator_macro_updates_per_host_second": rate / 3, "emulator_fine_generations_per_host_second": rate / 2, "seam_errors": maxSeams})
			}
		}
	}
	writeJSON(filepath.Join(out, "summary.json"), rows)
}

func replay(out, root string) {
	for _, version := range []string{"v16", "v17"} {
		for _, seed := range []string{"default", "seed17"} {
			name := version + "-" + seed
			path := filepath.Join(out, name+"-host.log")
			before, e := os.ReadFile(path)
			must(e)
			c := exec.Command(filepath.Join(root, name, "experiments/neural_life/host"))
			b, e := c.Output()
			must(e)
			h1, h2 := sha256.Sum256(before), sha256.Sum256(b)
			if h1 != h2 {
				panic("host deterministic replay differs: " + name)
			}
			fmt.Println("PASS deterministic replay", name, fmt.Sprintf("%x", h1)[:12])
		}
	}
}

func replayAres(out, root string) {
	target := filepath.Join(filepath.Dir(out), "emulator-replay")
	must(os.MkdirAll(target, 0755))
	var wg sync.WaitGroup
	errs := make(chan error, 4)
	for _, version := range []string{"v16", "v17"} {
		for _, seed := range []string{"default", "seed17"} {
			name := version + "-" + seed
			v := variant{Name: name, Build: filepath.Join(root, name)}
			copyFile(filepath.Join(out, name+".z64"), filepath.Join(target, name+".z64"))
			wg.Add(1)
			go func(v variant) { defer wg.Done(); errs <- runCapture(target, v, true) }(v)
		}
	}
	wg.Wait()
	close(errs)
	for e := range errs {
		must(e)
	}
	results := []map[string]any{}
	for _, version := range []string{"v16", "v17"} {
		for _, seed := range []string{"default", "seed17"} {
			name := version + "-" + seed + "-ares"
			series := [][]receipt{}
			for _, dir := range []string{out, target} {
				b, e := os.ReadFile(filepath.Join(dir, name+".receipts.jsonl"))
				must(e)
				var records []receipt
				for _, line := range bytes.Split(b, []byte{'\n'}) {
					if len(line) == 0 {
						continue
					}
					var r receipt
					must(json.Unmarshal(line, &r))
					if r.Kind == "EVENT" || r.Kind == "METRIC" {
						records = append(records, r)
					}
				}
				series = append(series, records)
			}
			n := len(series[0])
			if len(series[1]) < n {
				n = len(series[1])
			}
			same := true
			firstDifference := -1
			for i := 0; i < n; i++ {
				a, e := json.Marshal(series[0][i].Fields)
				must(e)
				b, e := json.Marshal(series[1][i].Fields)
				must(e)
				if !bytes.Equal(a, b) || series[0][i].Kind != series[1][i].Kind {
					same = false
					firstDifference = i
					break
				}
			}
			results = append(results, map[string]any{"name": name, "common_records": n, "exact_guest_fields": same, "first_difference": firstDifference})
		}
	}
	writeJSON(filepath.Join(out, "emulator_replay.json"), results)
}

func main() {
	out := flag.String("out", "/Volumes/NVM/Tensor64-Private/working/t31-pair-v17-v16/experiment", "private output directory")
	mode := flag.String("mode", "build", "build, run, run-host, video, video-native, analyze, replay, replay-ares")
	root := flag.String("scratch", "", "snapshot root (required for run)")
	flag.Parse()
	must(os.MkdirAll(*out, 0755))
	variants := []variant{{"v16-default", "a0c07dfc", "0x41c6ce57u", "", 16}, {"v17-default", "f7f014d8", "0x41c6ce57u", "", 17}, {"v16-seed17", "a0c07dfc", "17u", "", 16}, {"v17-seed17", "f7f014d8", "17u", "", 17}}
	switch *mode {
	case "build":
		b, e := os.ReadFile(filepath.Join(life, "neural_life_cells_v16.z64"))
		must(e)
		if fmt.Sprintf("%x", sha256.Sum256(b)) != accepted {
			panic("accepted ROM changed")
		}
		tmp, e := os.MkdirTemp("/Volumes/NVM/AI_Agent_Runtime/tmp", "t31-pair-")
		must(e)
		for i := range variants {
			prepare(tmp, *out, &variants[i])
			fmt.Println("Built", variants[i].Name)
		}
		must(os.WriteFile(filepath.Join(*out, "scratch_path.txt"), []byte(tmp+"\n"), 0644))
		writeJSON(filepath.Join(*out, "variants.json"), variants)
	case "run", "run-host":
		if *root == "" {
			panic("missing -scratch")
		}
		var wg sync.WaitGroup
		errs := make(chan error, 8)
		for _, v := range variants {
			v.Build = filepath.Join(*root, v.Name)
			if *mode == "run-host" {
				base := filepath.Join(v.Build, "experiments/neural_life")
				copyFile(filepath.Join(life, "pair_v17_v16/host_driver.c"), filepath.Join(base, "host_driver.c"))
				copyFile(filepath.Join(life, "pair_v17_v16/host_shim.h"), filepath.Join(base, "libdragon.h"))
				compileHost(base, *out, v)
				must(os.Rename(filepath.Join(base, "libdragon.h"), filepath.Join(base, "host_shim.saved")))
			}
			for _, emulator := range []bool{false, true} {
				if *mode == "run-host" && emulator {
					continue
				}
				wg.Add(1)
				go func(v variant, emulator bool) { defer wg.Done(); errs <- runCapture(*out, v, emulator) }(v, emulator)
			}
		}
		wg.Wait()
		close(errs)
		failed := false
		for e := range errs {
			if e != nil {
				fmt.Fprintln(os.Stderr, e)
				failed = true
			}
		}
		if failed {
			os.Exit(1)
		}
	case "video", "video-native":
		video(*out, "host", *mode == "video-native")
		video(*out, "ares", *mode == "video-native")
	case "analyze":
		analyze(*out)
	case "replay":
		if *root == "" {
			panic("missing -scratch")
		}
		replay(*out, *root)
	case "replay-ares":
		if *root == "" {
			panic("missing -scratch")
		}
		replayAres(*out, *root)
	default:
		panic("unknown mode")
	}
}
