package main

import (
	"context"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

const fps = 30

func frameAt(t, hz uint64, fps int, speed float64) int {
	return int(math.Ceil(float64(t) * float64(fps) / (float64(hz) * speed)))
}
func main() {
	if e := run(os.Args[1:]); e != nil {
		fmt.Fprintln(os.Stderr, "demo_video:", e)
		os.Exit(1)
	}
}
func run(args []string) error {
	verify := len(args) > 0 && args[0] == "verify"
	if verify {
		args = args[1:]
	}
	f := flag.NewFlagSet("demo_video [verify] [--speed N] <session-dir>", flag.ContinueOnError)
	speed := f.Float64("speed", 1, "labelled replay speed multiplier")
	if e := f.Parse(args); e != nil {
		return e
	}
	if f.NArg() != 1 || *speed <= 0 || *speed > 8 || math.IsNaN(*speed) || math.IsInf(*speed, 0) {
		return fmt.Errorf("usage: demo_video [verify] [--speed N] <session-dir>; speed must be in (0,8]")
	}
	dir, e := filepath.Abs(f.Arg(0))
	if e != nil {
		return e
	}
	s, e := loadSession(dir, fps, *speed)
	if e != nil {
		return e
	}
	out := filepath.Join(dir, "demo_video")
	if verify {
		return verifyAll(s, out, *speed)
	}
	if e = os.MkdirAll(out, 0755); e != nil {
		return e
	}
	if e = writeJSON(filepath.Join(out, "verification.json"), map[string]any{"status": "IN_PROGRESS", "input_sha256": s.InputHashes}); e != nil {
		return e
	}
	// A rerun refreshes every receipt-derived value; it never copies old displays.
	stats := map[string]any{"schema": "t64.demo-stats.v1", "committed_tokens": tokenCount(s), "ticks_per_second": s.Capture.Hz, "rdram_bytes": s.Capture.RDRAM, "decode_tok_per_s": s.Rate, "decode_ms_per_token": 1000 / s.Rate, "token_identity": s.Match, "logit_crc_identity": s.CRCMatch, "timing_source": "per-token CP0 Count end stamps; nominal clock; calibration not asserted", "capture_sha256": s.InputHashes[s.Config.Capture]}
	if s.Capture.RDRAM == 0 {
		stats["rdram_bytes"] = nil
	}
	if e = writeJSON(filepath.Join(out, "capture_stats.json"), stats); e != nil {
		return e
	}
	if e = writeJSON(filepath.Join(out, "timeline.json"), map[string]any{"fps": fps, "speed": *speed, "events": s.Events, "input_sha256": s.InputHashes}); e != nil {
		return e
	}
	if e = booth(s, out); e != nil {
		return e
	}
	last := s.Events[len(s.Events)-1].Frame
	frames := last + fps*2
	fmt.Fprintln(os.Stderr, "Rendering landscape frames from Count stamps")
	if e = video(s, out, "demo-1080p", 1920, 1080, frames, *speed); e != nil {
		return e
	}
	fmt.Fprintln(os.Stderr, "Rendering vertical cut")
	if e = video(s, out, "social-30s", 1080, 1920, 30*fps, *speed); e != nil {
		return e
	}
	if e = verifyAll(s, out, *speed); e != nil {
		return e
	}
	note := fmt.Sprintf("# Demo artifacts\n\n- [Landscape replay](demo-1080p.mp4)\n- [Vertical cut](social-30s.mp4)\n- [Print explainer](booth.png) and [Markdown](booth.md)\n- [Frame verification](verification.json)\n- [Count timeline and input digests](timeline.json)\n- [Capture-derived receipt](capture_stats.json)\n- [Explainer field bindings](booth-bindings.json)\n\nSource capture: `%s`. Replay speed: %gx. This is a host rendering of captured physical execution, not console screen footage. Nominal CP0 Count timing is uncalibrated. Prefill and gaps are retained. The final state is held at the end; the vertical cut is a prefix and may end mid-answer. All generated answer text comes from committed token IDs. Model answers are not fact checked. Missing receipt values remain TBD.\n\nPIP uses an explicitly supplied media start marker for the first prompt wall_start. No audio is exported. See the repository docs/convention/README.md for the input contract and T-13 handoff.\n", s.Config.Capture, *speed)
	if e = os.WriteFile(filepath.Join(out, "README.md"), []byte(note), 0644); e != nil {
		return e
	}
	fmt.Println(filepath.Join(out, "README.md"))
	return nil
}
func tokenCount(s *Session) int {
	n := 0
	for _, q := range s.Capture.Prompts {
		n += len(q.Tokens)
	}
	return n
}
func command(log string, name string, args ...string) error {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	cmd := exec.CommandContext(ctx, name, args...)
	l, e := os.Create(log)
	if e != nil {
		return e
	}
	defer l.Close()
	cmd.Stdout = l
	cmd.Stderr = l
	if e = cmd.Run(); e != nil {
		return fmt.Errorf("%s: %w (see %s)", name, e, log)
	}
	return nil
}
func markdownPNG(renderer, md, pngPath string, w, h int) error {
	if renderer == "" {
		return fmt.Errorf("renderer path is required")
	}
	return command(pngPath+".render.log", renderer, "--input", md, "--output", pngPath, "--width", strconv.Itoa(w), "--height", strconv.Itoa(h))
}
func literal(s string) string {
	r := strings.NewReplacer("\\", "\\\\", "*", "\\*", "_", "\\_", "`", "\\`", "[", "\\[", "]", "\\]", "#", "\\#", ">", "\\>", "|", "\\|", "~", "\\~", "\r", " ", "\n", " ")
	return r.Replace(s)
}

func stateMarkdown(s *Session, e Event, speed float64) (string, error) {
	q := s.Capture.Prompts[e.Prompt]
	answer, err := committedText(s, e.Prompt, e.Committed)
	if err != nil {
		return "", err
	}
	pace := "TBD (waiting for commits)"
	if e.Committed > 1 {
		first := q.Tokens[0].End
		var span uint64
		prev := first
		for _, t := range q.Tokens[1:e.Committed] {
			span += uint64(t.End - prev)
			prev = t.End
		}
		pace = fmt.Sprintf("%.3f tok/s between committed tokens", float64(e.Committed-1)*float64(s.Capture.Hz)/float64(span))
	}
	speedLabel := "recorded time"
	if speed != 1 {
		speedLabel = "SPEED CHANGED"
	}
	return fmt.Sprintf("# Tensor64 / captured execution\n\n**REPLAY | physical N64 capture | %gx %s**\n\n## Recorded prompt\n\n%s\n\n## Committed continuation\n\n%s\n\n---\n\n**%d committed** | %s\n\nDecode-only capture mean: %.3f tok/s. Host replay: **%s tokens**; **%s logit CRCs**.\n\nNominal Count clock; uncalibrated. Prompt and prefill gaps retained.\nCaptured model output; not fact checked. Host Markdown rendering.\n", speed, speedLabel, literal(q.Text), literal(answer), e.Committed, pace, s.Rate, s.Match, s.CRCMatch), nil
}

// The unobtrusive top-edge marker makes encoded MP4 transitions independently
// decodable without OCR. The verifier checks every output frame, not a sidecar.
func stamp(path string, state, w, h int) error {
	f, e := os.Open(path)
	if e != nil {
		return e
	}
	im, e := png.Decode(f)
	f.Close()
	if e != nil {
		return e
	}
	dst := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.Draw(dst, dst.Bounds(), &image.Uniform{im.At(150, 0)}, image.Point{}, draw.Src)
	draw.Draw(dst, im.Bounds(), im, im.Bounds().Min, draw.Src)
	for bit := 0; bit < 16; bit++ {
		v := uint8(0)
		if (state+1)&(1<<bit) != 0 {
			v = 255
		}
		draw.Draw(dst, image.Rect(bit*8, 0, bit*8+8, 8), &image.Uniform{color.Gray{Y: v}}, image.Point{}, draw.Src)
	}
	o, e := os.Create(path)
	if e != nil {
		return e
	}
	defer o.Close()
	return png.Encode(o, dst)
}
func video(s *Session, out, name string, w, h, total int, speed float64) error {
	frameDir := filepath.Join(out, name+"-states")
	if e := os.MkdirAll(frameDir, 0755); e != nil {
		return e
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	dest := filepath.Join(out, name+".mp4")
	base := dest
	if s.Config.PIP != nil {
		base = filepath.Join(out, name+"-without-pip.mp4")
	}
	cmd := exec.CommandContext(ctx, "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "image2pipe", "-framerate", strconv.Itoa(fps), "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "4", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", base)
	log, e := os.Create(filepath.Join(out, name+".ffmpeg.log"))
	if e != nil {
		return e
	}
	defer log.Close()
	cmd.Stderr = log
	pipe, e := cmd.StdinPipe()
	if e != nil {
		return e
	}
	if e = cmd.Start(); e != nil {
		return e
	}
	encode := func() error {
		for i, ev := range s.Events {
			if ev.Frame >= total {
				break
			}
			end := total
			if i+1 < len(s.Events) && s.Events[i+1].Frame < end {
				end = s.Events[i+1].Frame
			}
			text, err := stateMarkdown(s, ev, speed)
			if err != nil {
				return err
			}
			stem := filepath.Join(frameDir, fmt.Sprintf("state-%04d", i))
			if err = os.WriteFile(stem+".md", []byte(text), 0644); err != nil {
				return err
			}
			renderW := w
			renderH := h
			if s.Config.PIP != nil && w > h {
				renderW = 1360
			}
			if s.Config.PIP != nil && w < h {
				renderH = h - 500
			}
			if err = markdownPNG(s.Config.Renderer, stem+".md", stem+".png", renderW, renderH); err != nil {
				return err
			}
			if err = stamp(stem+".png", i, w, h); err != nil {
				return err
			}
			b, err := os.ReadFile(stem + ".png")
			if err != nil {
				return err
			}
			for frame := ev.Frame; frame < end; frame++ {
				if _, err = pipe.Write(b); err != nil {
					return err
				}
			}
		}
		return nil
	}
	e = encode()
	pipe.Close()
	waitErr := cmd.Wait()
	if e != nil {
		return e
	}
	if waitErr != nil {
		return fmt.Errorf("ffmpeg: %w; see %s.ffmpeg.log", waitErr, name)
	}
	if s.Config.PIP != nil {
		p := s.Config.PIP
		pw, ph, x, y := 480, 270, w-510, h-300
		if w < h {
			pw, ph, x, y = 720, 405, 180, h-435
		}
		filter := fmt.Sprintf("[1:v]setpts=(PTS-STARTPTS)/%g,scale=%d:%d:force_original_aspect_ratio=decrease,pad=%d:%d:(ow-iw)/2:(oh-ih)/2[pip];[0:v][pip]overlay=%d:%d:eof_action=pass:repeatlast=0[v]", speed, pw, ph, pw, ph, x, y)
		if e = command(filepath.Join(out, name+".pip.log"), "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", base, "-ss", strconv.FormatFloat(*p.StartMarkerSeconds, 'f', 9, 64), "-i", p.Path, "-filter_complex", filter, "-map", "[v]", "-an", "-c:v", "libx264", "-threads", "4", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", dest); e != nil {
			return e
		}
	}
	return nil
}

func pointer(v any, p string) (any, bool) {
	if p == "" {
		return v, v != nil
	}
	if !strings.HasPrefix(p, "/") {
		return nil, false
	}
	for _, key := range strings.Split(p[1:], "/") {
		key = strings.ReplaceAll(strings.ReplaceAll(key, "~1", "/"), "~0", "~")
		switch t := v.(type) {
		case map[string]any:
			var ok bool
			v, ok = t[key]
			if !ok {
				return nil, false
			}
		case []any:
			i, e := strconv.Atoi(key)
			if e != nil || i < 0 || i >= len(t) {
				return nil, false
			}
			v = t[i]
		default:
			return nil, false
		}
	}
	return v, v != nil
}
func bound(b Binding) string {
	var v any
	if b.File == "" || readJSON(b.File, &v) != nil {
		return "TBD"
	}
	v, ok := pointer(v, b.Pointer)
	if !ok {
		return "TBD"
	}
	switch n := v.(type) {
	case float64:
		if math.IsNaN(n) || math.IsInf(n, 0) {
			return "TBD"
		}
		if b.Divisor != 0 {
			n /= b.Divisor
		}
		return strconv.FormatFloat(math.Round(n*1000)/1000, 'f', -1, 64) + b.Unit
	case string:
		if strings.TrimSpace(n) == "" {
			return "TBD"
		}
		return literal(n) + b.Unit
	case bool:
		return strconv.FormatBool(n)
	default:
		return "TBD"
	}
}
func booth(s *Session, out string) error {
	label := s.Config.CaptureLabel
	if label == "" {
		label = "Recorded physical"
	}
	bindings := map[string]Binding{}
	for k, b := range s.Config.Bindings {
		bindings[k] = b
	}
	stats := filepath.Join(out, "capture_stats.json")
	for k, b := range map[string]Binding{"capture_rate": {stats, "/decode_tok_per_s", 0, " tok/s"}, "capture_ms": {stats, "/decode_ms_per_token", 0, " ms/token"}, "capture_tokens": {stats, "/committed_tokens", 0, " tokens"}, "capture_rdram": {stats, "/rdram_bytes", 1048576, " MiB"}} {
		bindings[k] = b
	}
	val := func(k string) string { return bound(bindings[k]) }
	md := fmt.Sprintf("# Meet Tensor64\n\nA small language model running on a Nintendo 64.\n\n## Inside the console\n\nThe CPU runs the program and coordinates token generation. The RSP handles vector work. The Expansion Pak provides working RAM; this captured console reports **%s**. SummerCart64 holds model assets and carries the offline capture.\n\n## What the measurements say\n\nModel in this recording: **%s parameters**. Packed core weights: **%s**.\n\nG1 acceptance receipt: **%s**. Current committed throughput: **%s**.\n\nT-13 physical-run receipt: **%s**. Missing receipts stay **TBD**.\n\n%s capture: **%s** at a decode-only mean of **%s** (**%s**). This is nominal Count-clock timing, not a calibrated host throughput result.\n\nRecorded host replay: **%s token identity**; **%s logit CRC identity**. These are separate checks. A replay match alone does not establish convention acceptance.\n\n## What is a committed token?\n\nA token is a piece of text. Committed means the console has selected that token as output. The replay reveals it only after its recorded commit; a draft or predicted future token is never shown.\n\n## Offline and ephemeral\n\nShe has no internet connection and no memory of visitors between questions. Generated answers can be wrong.\n\n---\n\n**[ QR PLACEHOLDER ]**\n\nProject link and QR artwork to be supplied before printing.\n", val("capture_rdram"), val("model_parameters"), val("model_bytes"), val("g1_verdict"), val("g1_rate"), val("t13_verdict"), literal(label), val("capture_tokens"), val("capture_ms"), val("capture_rate"), s.Match, s.CRCMatch)
	if e := os.WriteFile(filepath.Join(out, "booth.md"), []byte(md), 0644); e != nil {
		return e
	}
	audit := map[string]any{}
	for k, b := range bindings {
		h, _ := digest(b.File)
		audit[k] = map[string]any{"source": b, "sha256": h, "display": bound(b)}
	}
	if e := writeJSON(filepath.Join(out, "booth-bindings.json"), audit); e != nil {
		return e
	}
	return markdownPNG(s.Config.Renderer, filepath.Join(out, "booth.md"), filepath.Join(out, "booth.png"), 1600, 2070)
}

type VideoCheck struct {
	Frames        int     `json:"frames"`
	Transitions   int     `json:"transitions"`
	MaxLateFrames float64 `json:"max_late_frames"`
	Path          string  `json:"path"`
	SHA           string  `json:"sha256"`
}

func verifyVideo(s *Session, path string, total int, speed float64) (VideoCheck, error) {
	result := VideoCheck{Path: path}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel()
	// Read the actual media timestamps; a valid marker stream at the wrong FPS
	// must not pass. ffprobe and ffmpeg are independent of the encoder sidecar.
	probe := exec.CommandContext(ctx, "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=best_effort_timestamp_time", "-of", "csv=p=0", path)
	b, e := probe.Output()
	if e != nil {
		return result, e
	}
	var pts []float64
	for _, line := range strings.Split(string(b), "\n") {
		line = strings.TrimSpace(strings.Split(line, ",")[0])
		if line == "" {
			continue
		}
		v, err := strconv.ParseFloat(line, 64)
		if err != nil {
			return result, err
		}
		pts = append(pts, v)
	}
	if len(pts) != total {
		return result, fmt.Errorf("%s: frame count %d != %d", path, len(pts), total)
	}
	for i, t := range pts {
		if math.Abs(t-float64(i)/fps) > 0.00001 {
			return result, fmt.Errorf("non-CFR timestamp at frame %d", i)
		}
	}
	cmd := exec.CommandContext(ctx, "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path, "-vf", "crop=128:8:0:0,scale=16:1:flags=neighbor,format=gray", "-f", "rawvideo", "pipe:1")
	pipe, e := cmd.StdoutPipe()
	if e != nil {
		return result, e
	}
	cmd.Stderr = os.Stderr
	if e = cmd.Start(); e != nil {
		return result, e
	}
	idx := 0
	buf := make([]byte, 16)
	var readErr error
	for frame := 0; frame < total; frame++ {
		if _, e = io.ReadFull(pipe, buf); e != nil {
			readErr = e
			break
		}
		state := 0
		for bit, v := range buf {
			if v > 128 {
				state |= 1 << bit
			}
		}
		state--
		for idx+1 < len(s.Events) && s.Events[idx+1].Frame <= frame {
			idx++
		}
		if state != idx {
			readErr = fmt.Errorf("%s frame %d: decoded state %d, Count requires %d", path, frame, state, idx)
			break
		}
		if frame == s.Events[idx].Frame {
			late := (pts[frame] - float64(s.Events[idx].Tick)/float64(s.Capture.Hz)/speed) * fps
			if late < -0.0001 || late > 1.0001 {
				readErr = fmt.Errorf("commit outside one-frame/no-early window")
				break
			}
			result.Transitions++
			result.MaxLateFrames = math.Max(result.MaxLateFrames, late)
		}
		result.Frames++
	}
	if readErr != nil {
		cmd.Process.Kill()
		cmd.Wait()
		return result, readErr
	}
	var extra [1]byte
	n, err := pipe.Read(extra[:])
	waitErr := cmd.Wait()
	if n != 0 || err != io.EOF {
		return result, fmt.Errorf("unexpected extra decoded frames")
	}
	if waitErr != nil {
		return result, waitErr
	}
	result.SHA, e = digest(path)
	return result, e
}
func verifyAll(s *Session, out string, speed float64) error {
	var recorded struct {
		FPS    int               `json:"fps"`
		Speed  float64           `json:"speed"`
		Hashes map[string]string `json:"input_sha256"`
	}
	if e := readJSON(filepath.Join(out, "timeline.json"), &recorded); e != nil {
		return e
	}
	if recorded.FPS != fps || recorded.Speed != speed || len(recorded.Hashes) != len(s.InputHashes) {
		return fmt.Errorf("render timeline settings/inputs differ; rerender this session")
	}
	for p, h := range s.InputHashes {
		if recorded.Hashes[p] != h {
			return fmt.Errorf("render input changed: %s; rerender this session", p)
		}
	}
	checks := map[string]VideoCheck{}
	names := []string{"demo-1080p", "social-30s"}
	for _, name := range names {
		total := s.Events[len(s.Events)-1].Frame + fps*2
		if name == "social-30s" {
			total = fps * 30
		}
		c, e := verifyVideo(s, filepath.Join(out, name+".mp4"), total, speed)
		if e != nil {
			return e
		}
		checks[name] = c
	}
	paths := make([]string, 0, len(s.InputHashes))
	for p := range s.InputHashes {
		paths = append(paths, p)
	}
	sort.Strings(paths)
	for _, p := range paths {
		h, e := digest(p)
		if e != nil || h != s.InputHashes[p] {
			return fmt.Errorf("input changed during render: %s", p)
		}
	}
	return writeJSON(filepath.Join(out, "verification.json"), map[string]any{"status": "PASS", "fps": fps, "speed": speed, "method": "decode state markers from every encoded frame; ffprobe actual PTS; require exact ceil(Count end / clock / speed * fps), never early", "video": checks, "input_sha256": s.InputHashes, "token_identity": s.Match, "logit_crc_identity": s.CRCMatch})
}
