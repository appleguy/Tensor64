// Font experiment: offline glyph packing, confusion distances, and Pareto plots.
package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/csv"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"html"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"io"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

type Font struct {
	ID         string `json:"id"`
	Name       string `json:"name"`
	File       string `json:"file"`
	URL        string `json:"url"`
	LicenseURL string `json:"license_url"`
	SHA        string `json:"sha256"`
	LicenseSHA string `json:"license_sha256"`
}
type Glyph struct {
	CP, Present, Advance, Left, Top, W, H int
	Pixels                                []byte
}
type Raster struct {
	Glyphs          []Glyph
	Ascent, Descent int
}
type Neighbor struct {
	CP, Other int
	Distance  float64
}
type Result struct {
	ID, Font                                                                           string
	PX, BPP, Bytes, Payload, ASCII, Extra, ExtraTotal, Empty, Collisions, MaxInkHeight int
	Mean, Worst                                                                        float64
	Frontier, SizeFrontier                                                             bool
	SHA                                                                                string
	Glyphs                                                                             []Glyph
	Nearest                                                                            []Neighbor
}

func must(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "study:", err)
		os.Exit(1)
	}
}
func digest(b []byte) string { s := sha256.Sum256(b); return hex.EncodeToString(s[:]) }
func write(path string, data []byte) error {
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return err
	}
	return os.WriteFile(path, data, 0644)
}

// Downloads are limited to the explicit font and accompanying licence URLs.
// A locked hash mismatch fails without replacing the existing file.
func source(path, url, want string, download, lock bool) (string, error) {
	b, err := os.ReadFile(path)
	if err == nil && (want == "" && lock || digest(b) == want) {
		return digest(b), nil
	}
	if !download {
		return "", fmt.Errorf("missing or mismatched %s; use --download", path)
	}
	if want == "" && !lock {
		return "", fmt.Errorf("unlocked source %s", path)
	}
	if !strings.HasPrefix(url, "https://raw.githubusercontent.com/google/fonts/") {
		return "", fmt.Errorf("unexpected font host: %s", url)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, "GET", url, nil)
	if err != nil {
		return "", err
	}
	response, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", err
	}
	defer response.Body.Close()
	if response.StatusCode != 200 {
		return "", fmt.Errorf("%s: HTTP %d", path, response.StatusCode)
	}
	b, err = io.ReadAll(io.LimitReader(response.Body, 12<<20))
	if err != nil {
		return "", err
	}
	got := digest(b)
	if want != "" && got != want {
		return "", fmt.Errorf("source changed for %s; existing file preserved", path)
	}
	if err = write(path, b); err != nil {
		return "", err
	}
	fmt.Println("downloaded", filepath.Base(path), len(b), "bytes")
	return got, nil
}

func readRaster(path string) (Raster, error) {
	f, err := os.Open(path)
	if err != nil {
		return Raster{}, err
	}
	defer f.Close()
	r := bufio.NewReader(f)
	line, err := r.ReadString('\n')
	if err != nil {
		return Raster{}, err
	}
	var magic string
	var n int
	var out Raster
	if _, err := fmt.Sscanf(line, "%s %d %d %d", &magic, &n, &out.Ascent, &out.Descent); err != nil {
		return out, err
	}
	if magic != "T64G1" || n < 95 || n > 256 {
		return out, fmt.Errorf("invalid raster header")
	}
	for i := 0; i < n; i++ {
		line, err = r.ReadString('\n')
		if err != nil {
			return out, err
		}
		var g Glyph
		if _, err := fmt.Sscanf(line, "%d %d %d %d %d %d %d", &g.CP, &g.Present, &g.Advance, &g.Left, &g.Top, &g.W, &g.H); err != nil {
			return out, err
		}
		if g.W < 0 || g.H < 0 || g.W > 255 || g.H > 255 || g.Left < -128 || g.Left > 127 || g.Top < -128 || g.Top > 127 {
			return out, fmt.Errorf("invalid glyph metrics")
		}
		if i < 95 && g.CP != i+32 {
			return out, fmt.Errorf("ASCII glyph ordering")
		}
		g.Pixels = make([]byte, g.W*g.H)
		if _, err = io.ReadFull(r, g.Pixels); err != nil {
			return out, err
		}
		term, err := r.ReadByte()
		if err != nil || term != '\n' {
			return out, fmt.Errorf("invalid glyph terminator")
		}
		out.Glyphs = append(out.Glyphs, g)
	}
	if _, err := r.ReadByte(); err != io.EOF {
		return out, fmt.Errorf("trailing raster data")
	}
	return out, nil
}

func quantize(v byte, bpp int) byte {
	levels := (1 << bpp) - 1
	q := (int(v)*levels + 127) / 255
	return byte(q * 255 / levels)
}

// T64F v1 is a measured experimental asset, not an MCUFont resource.
// Header 16 bytes + 16 bytes/glyph + row-aligned packed coverage.
func pack(r Raster, px, bpp int) ([]byte, []Glyph) {
	glyphs := make([]Glyph, 95)
	copy(glyphs, r.Glyphs[:95])
	header := make([]byte, 16+16*len(glyphs))
	copy(header, "T64F")
	header[4], header[5] = 1, byte(bpp)
	binary.LittleEndian.PutUint16(header[6:], uint16(len(glyphs)))
	binary.LittleEndian.PutUint16(header[8:], uint16(px))
	binary.LittleEndian.PutUint16(header[10:], uint16(int16(r.Ascent)))
	binary.LittleEndian.PutUint16(header[12:], uint16(int16(r.Descent)))
	data := header
	for i := range glyphs {
		g := &glyphs[i]
		g.Pixels = append([]byte(nil), g.Pixels...)
		entry := data[16+i*16 : 32+i*16]
		binary.LittleEndian.PutUint32(entry, uint32(g.CP))
		binary.LittleEndian.PutUint32(entry[4:], uint32(len(data)))
		entry[8], entry[9], entry[10], entry[11] = byte(g.W), byte(g.H), byte(int8(g.Left)), byte(int8(g.Top))
		binary.LittleEndian.PutUint16(entry[12:], uint16(g.Advance))
		binary.LittleEndian.PutUint16(entry[14:], uint16(g.Present))
		pitch := (g.W*bpp + 7) / 8
		packed := make([]byte, pitch*g.H)
		for y := 0; y < g.H; y++ {
			for x := 0; x < g.W; x++ {
				p := y*g.W + x
				g.Pixels[p] = quantize(g.Pixels[p], bpp)
				q := int(g.Pixels[p]) * ((1 << bpp) - 1) / 255
				bit := x * bpp
				packed[y*pitch+bit/8] |= byte(q << (8 - bpp - bit%8))
			}
		}
		data = append(data, packed...)
	}
	return data, glyphs
}

func geometry(glyphs []Glyph) (left, top, width, height int) {
	right, bottom := 0, 0
	for _, g := range glyphs {
		left = min(left, g.Left)
		right = max(right, g.Left+g.W)
		top = max(top, g.Top)
		bottom = max(bottom, g.H-g.Top)
	}
	return left, top, right - left + 4, top + bottom + 4
}

// Blur kernel [1 2 1] x [1 2 1] / 16: a stated, fixed stress proxy.
// This is not a model calibrated to VI, analog video, OCR or human readers.
func blurred(g Glyph, left, top, w, h int) []float64 {
	a, out := make([]float64, w*h), make([]float64, w*h)
	for y := 0; y < g.H; y++ {
		for x := 0; x < g.W; x++ {
			a[(top-g.Top+y+2)*w+g.Left-left+x+2] = float64(g.Pixels[y*g.W+x]) / 255
		}
	}
	weights := [3]float64{1, 2, 1}
	for y := 1; y < h-1; y++ {
		for x := 1; x < w-1; x++ {
			for dy := -1; dy <= 1; dy++ {
				for dx := -1; dx <= 1; dx++ {
					out[y*w+x] += weights[dy+1] * weights[dx+1] * a[(y+dy)*w+x+dx] / 16
				}
			}
		}
	}
	return out
}

func distance(a, b []float64) float64 {
	numerator, denominator := 0.0, 0.0
	for i, av := range a {
		bv := b[i]
		numerator += (av - bv) * (av - bv)
		denominator += av*av + bv*bv
	}
	if denominator == 0 {
		return 0
	}
	return math.Sqrt(numerator / denominator)
}

func analyze(r *Result) {
	l, t, w, h := geometry(r.Glyphs)
	n := len(r.Glyphs) - 1 // exclude space from the confusion score
	images := make([][]float64, n)
	nonempty := make([]bool, n)
	for i, g := range r.Glyphs[1:] {
		images[i] = blurred(g, l, t, w, h)
		for _, p := range g.Pixels {
			if p != 0 {
				nonempty[i] = true
				break
			}
		}
		if !nonempty[i] {
			r.Empty++
		}
		r.MaxInkHeight = max(r.MaxInkHeight, g.H)
	}
	r.Worst = 1
	for i := range images {
		nearest, other := math.Inf(1), -1
		for j := range images {
			if i == j {
				continue
			}
			d := distance(images[i], images[j])
			if d < nearest {
				nearest, other = d, j
			}
			if j > i && d == 0 {
				r.Collisions++
			}
		}
		if !nonempty[i] {
			nearest = 0
		}
		r.Nearest = append(r.Nearest, Neighbor{r.Glyphs[i+1].CP, r.Glyphs[other+1].CP, nearest})
		r.Mean += nearest / float64(n)
		r.Worst = math.Min(r.Worst, nearest)
	}
}

func eligible(r Result) bool { return r.ASCII == 95 && r.Empty == 0 && r.Collisions == 0 }
func dominates(a, b Result) bool {
	return eligible(a) && a.Bytes <= b.Bytes && a.Mean >= b.Mean && (a.Bytes < b.Bytes || a.Mean > b.Mean)
}
func pareto(rows []Result) {
	for i := range rows {
		rows[i].Frontier, rows[i].SizeFrontier = eligible(rows[i]), eligible(rows[i])
		for j := range rows {
			if i != j && dominates(rows[j], rows[i]) {
				rows[i].Frontier = false
				if rows[i].PX == rows[j].PX {
					rows[i].SizeFrontier = false
				}
			}
		}
	}
}

func tables(rows []Result) []byte {
	var b bytes.Buffer
	fmt.Fprint(&b, "# Generated font Pareto tables\n\nHOST raster/geometry proxy only; higher margin is better. Bytes include the 16-byte header and 95 × 16-byte index. No compression or decoder code is included.\n\n")
	table := func(title string, selected []Result) {
		fmt.Fprintln(&b, "## "+title+"\n")
		fmt.Fprintln(&b, "| Font | em px | bpp | Asset bytes | Payload bytes | Mean margin | Worst margin | Extended coverage |")
		fmt.Fprintln(&b, "|---|---:|---:|---:|---:|---:|---:|---:|")
		sort.SliceStable(selected, func(i, j int) bool { return selected[i].Bytes < selected[j].Bytes })
		for _, r := range selected {
			fmt.Fprintf(&b, "| %s | %d | %d | %d | %d | %.6f | %.6f | %d/%d |\n", r.Font, r.PX, r.BPP, r.Bytes, r.Payload, r.Mean, r.Worst, r.Extra, r.ExtraTotal)
		}
		fmt.Fprintln(&b)
	}
	var global []Result
	for _, r := range rows {
		if r.Frontier {
			global = append(global, r)
		}
	}
	table("Global frontier (sizes and bit depths pooled)", global)
	for _, px := range []int{8, 10, 12, 16, 24} {
		var selected []Result
		for _, r := range rows {
			if r.PX == px && r.SizeFrontier {
				selected = append(selected, r)
			}
		}
		table(fmt.Sprintf("%d px frontier", px), selected)
	}
	fmt.Fprint(&b, "## Exclusions\n\nRows with missing ASCII, blank non-space glyphs after quantization, or exact glyph collisions are excluded from both frontiers. Extended punctuation is reported, not substituted or scored.\n\n")
	fmt.Fprintln(&b, "| Candidate | ASCII coverage | Blank non-space | Exact collision pairs |")
	fmt.Fprintln(&b, "|---|---:|---:|---:|")
	for _, r := range rows {
		if !eligible(r) {
			fmt.Fprintf(&b, "| %s | %d/95 | %d | %d |\n", r.ID, r.ASCII, r.Empty, r.Collisions)
		}
	}
	return b.Bytes()
}

func saveCSV(rows []Result) error {
	var b bytes.Buffer
	w := csv.NewWriter(&b)
	_ = w.Write([]string{"candidate", "font", "pixel_em", "bpp", "asset_bytes", "payload_bytes", "mean_margin", "worst_margin", "ascii_present", "extra_present", "extra_total", "blank_nonspace", "collision_pairs", "max_ink_height", "eligible", "global_frontier", "size_frontier", "packed_sha256"})
	for _, r := range rows {
		_ = w.Write([]string{r.ID, r.Font, strconv.Itoa(r.PX), strconv.Itoa(r.BPP), strconv.Itoa(r.Bytes), strconv.Itoa(r.Payload), fmt.Sprintf("%.9f", r.Mean), fmt.Sprintf("%.9f", r.Worst), strconv.Itoa(r.ASCII), strconv.Itoa(r.Extra), strconv.Itoa(r.ExtraTotal), strconv.Itoa(r.Empty), strconv.Itoa(r.Collisions), strconv.Itoa(r.MaxInkHeight), strconv.FormatBool(eligible(r)), strconv.FormatBool(r.Frontier), strconv.FormatBool(r.SizeFrontier), r.SHA})
	}
	w.Flush()
	if err := w.Error(); err != nil {
		return err
	}
	if err := write("output/metrics.csv", b.Bytes()); err != nil {
		return err
	}
	b.Reset()
	w = csv.NewWriter(&b)
	_ = w.Write([]string{"candidate", "glyph", "nearest_glyph", "normalized_distance"})
	for _, r := range rows {
		for _, n := range r.Nearest {
			_ = w.Write([]string{r.ID, fmt.Sprintf("U+%04X", n.CP), fmt.Sprintf("U+%04X", n.Other), fmt.Sprintf("%.9f", n.Distance)})
		}
	}
	w.Flush()
	if err := w.Error(); err != nil {
		return err
	}
	return write("output/nearest_confusions.csv", b.Bytes())
}

var palette = []string{"#2563eb", "#dc2626", "#059669", "#9333ea", "#d97706", "#0891b2", "#db2777", "#475569"}

func plot(rows []Result, fonts []Font) []byte {
	var b bytes.Buffer
	fmt.Fprintln(&b, `<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="760" viewBox="0 0 1200 760"><rect width="1200" height="760" fill="white"/><g font-family="sans-serif" fill="#172033"><text x="80" y="36" font-size="23">ASCII95: stored glyph bytes vs geometric separability</text><text x="80" y="62" font-size="14">HOST proxy • 8/10/12/16/24 pixel em • circle=1bpp; square=4bpp; cross=excluded</text>`)
	maxX, maxY := 0, 0.0
	colors := map[string]string{}
	for i, f := range fonts {
		colors[f.Name] = palette[i%len(palette)]
	}
	for _, r := range rows {
		maxX = max(maxX, r.Bytes)
		maxY = math.Max(maxY, r.Mean)
	}
	maxX = (maxX/1000 + 1) * 1000
	maxY = math.Ceil(maxY*10) / 10
	x := func(v int) float64 { return 90 + float64(v)/float64(maxX)*850 }
	y := func(v float64) float64 { return 640 - v/maxY*530 }
	for i := 0; i <= 5; i++ {
		xx := 90 + float64(i)*170
		yy := 640 - float64(i)*106
		fmt.Fprintf(&b, `<path d="M %.1f 110 V640 M90 %.1f H940" stroke="#e2e8f0"/><text x="%.1f" y="665" font-size="13" text-anchor="middle">%d</text><text x="75" y="%.1f" font-size="13" text-anchor="end">%.2f</text>`, xx, yy, xx, i*maxX/5, yy+4, float64(i)*maxY/5)
	}
	var front []Result
	for _, r := range rows {
		if r.Frontier {
			front = append(front, r)
		}
	}
	sort.SliceStable(front, func(i, j int) bool { return front[i].Bytes < front[j].Bytes })
	fmt.Fprint(&b, `<polyline fill="none" stroke="#111827" stroke-width="2" points="`)
	for _, r := range front {
		fmt.Fprintf(&b, "%.2f,%.2f ", x(r.Bytes), y(r.Mean))
	}
	fmt.Fprintln(&b, `"/>`)
	for _, r := range rows {
		xx, yy := x(r.Bytes), y(r.Mean)
		fmt.Fprintf(&b, `<g fill="%s" stroke="%s"><title>%s: %d bytes, margin %.6f, eligible=%t, frontier=%t</title>`, colors[r.Font], colors[r.Font], html.EscapeString(r.ID), r.Bytes, r.Mean, eligible(r), r.Frontier)
		if !eligible(r) {
			fmt.Fprintf(&b, `<path d="M %.2f %.2f l8 8 m-8 0 l8 -8" fill="none" opacity="0.5"/>`, xx-4, yy-4)
		} else if r.BPP == 1 {
			fmt.Fprintf(&b, `<circle cx="%.2f" cy="%.2f" r="4"/>`, xx, yy)
		} else {
			fmt.Fprintf(&b, `<rect x="%.2f" y="%.2f" width="8" height="8"/>`, xx-4, yy-4)
		}
		if r.Frontier {
			fmt.Fprintf(&b, `<circle cx="%.2f" cy="%.2f" r="8" fill="none" stroke="#111827"/>`, xx, yy)
		}
		fmt.Fprintln(&b, `</g>`)
	}
	for i, f := range fonts {
		fmt.Fprintf(&b, `<rect x="970" y="%d" width="10" height="10" fill="%s"/><text x="990" y="%d" font-size="13">%s</text>`, 110+i*28, palette[i%len(palette)], 120+i*28, html.EscapeString(f.Name))
	}
	fmt.Fprintln(&b, `<text x="500" y="704" text-anchor="middle" font-size="16">Experimental packed asset bytes (smaller is better)</text><text transform="translate(24 370) rotate(-90)" text-anchor="middle" font-size="16">Mean nearest-glyph margin (higher is better)</text><text x="80" y="740" font-size="13">Black line/rings: non-dominated eligible candidates. Native em sizes differ in cap height. No human/OCR/N64 validation.</text></g></svg>`)
	return b.Bytes()
}

func drawText(dst *image.RGBA, glyphs []Glyph, text string, x, baseline, scale int) int {
	start := x
	for _, cp := range text {
		if cp < 32 || cp > 126 {
			continue
		}
		g := glyphs[int(cp)-32]
		for gy := 0; gy < g.H; gy++ {
			for gx := 0; gx < g.W; gx++ {
				v := g.Pixels[gy*g.W+gx]
				rect := image.Rect(x+(g.Left+gx)*scale, baseline+(gy-g.Top)*scale, x+(g.Left+gx+1)*scale, baseline+(gy-g.Top+1)*scale)
				if !rect.In(dst.Bounds()) {
					panic("specimen glyph clipped")
				}
				draw.Draw(dst, rect, &image.Uniform{color.RGBA{0, 0, 0, v}}, image.Point{}, draw.Over)
			}
		}
		x += g.Advance * scale
	}
	return x - start
}

func specimens(rows []Result, assetDir string) error {
	var label []Glyph
	for _, r := range rows {
		if r.ID == "vt323-16-4b" {
			label = r.Glyphs
		}
	}
	for _, px := range []int{8, 10, 12, 16, 24} {
		var selected []Result
		for _, r := range rows {
			if r.PX == px {
				selected = append(selected, r)
			}
		}
		height := len(selected)*104 + 40
		canvas := image.NewRGBA(image.Rect(0, 0, 1536, height))
		draw.Draw(canvas, canvas.Bounds(), image.White, image.Point{}, draw.Src)
		drawText(canvas, label, fmt.Sprintf("%d px em: native pixels above; 2x nearest-neighbor below. HOST only.", px), 16, 24, 1)
		for i, r := range selected {
			base := 40 + i*104
			if i%2 == 0 {
				draw.Draw(canvas, image.Rect(0, base, 1536, base+104), &image.Uniform{color.RGBA{240, 244, 248, 255}}, image.Point{}, draw.Src)
			}
			drawText(canvas, label, r.ID, 12, base+26, 1)
			text := "Il1 O0 oO rn m ce 8B {}[] ./,:; A quick fox 0123"
			drawText(canvas, r.Glyphs, text, 220, base+30, 1)
			drawText(canvas, r.Glyphs, "Il1 O0 rn m ce 8B {}[] ,;", 220, base+82, 2)
		}
		var b bytes.Buffer
		if err := png.Encode(&b, canvas); err != nil {
			return err
		}
		if err := write(filepath.Join(assetDir, fmt.Sprintf("specimen-%d.png", px)), b.Bytes()); err != nil {
			return err
		}
	}
	return nil
}

func main() {
	download := flag.Bool("download", false, "download missing sources; hashes must match manifest")
	lock := flag.Bool("lock-downloads", false, "first acquisition only: fill missing source hashes")
	assetDir := flag.String("assets", "/Volumes/NVM/Tensor64-Private/Markdown-Renderer/font_pareto_v1", "durable binary output directory")
	flag.Parse()
	raw, err := os.ReadFile("fonts/manifest.json")
	must(err)
	var fonts []Font
	must(json.Unmarshal(raw, &fonts))
	for i := range fonts {
		f := &fonts[i]
		f.SHA, err = source(filepath.Join("fonts", f.File), f.URL, f.SHA, *download, *lock)
		must(err)
		f.LicenseSHA, err = source(filepath.Join("fonts", f.ID+"-OFL.txt"), f.LicenseURL, f.LicenseSHA, *download, *lock)
		must(err)
	}
	if *lock {
		b, err := json.MarshalIndent(fonts, "", "  ")
		must(err)
		must(write("fonts/manifest.json", append(b, '\n')))
	}
	must(os.MkdirAll(filepath.Join(*assetDir, "raw"), 0755))
	must(os.MkdirAll(filepath.Join(*assetDir, "packed"), 0755))
	var rows []Result
	for _, f := range fonts {
		for _, px := range []int{8, 10, 12, 16, 24} {
			rawPath := filepath.Join(*assetDir, "raw", fmt.Sprintf("%s-%d.raw", f.ID, px))
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			cmd := exec.CommandContext(ctx, "./build/raster", filepath.Join("fonts", f.File), strconv.Itoa(px), rawPath)
			cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
			err := cmd.Run()
			cancel()
			must(err)
			raster, err := readRaster(rawPath)
			must(err)
			for _, bpp := range []int{1, 4} {
				data, glyphs := pack(raster, px, bpp)
				r := Result{ID: fmt.Sprintf("%s-%d-%db", f.ID, px, bpp), Font: f.Name, PX: px, BPP: bpp, Bytes: len(data), Payload: len(data) - 1536, Glyphs: glyphs, SHA: digest(data), ExtraTotal: len(raster.Glyphs) - 95}
				for i, g := range raster.Glyphs {
					if g.Present != 0 {
						if i < 95 {
							r.ASCII++
						} else {
							r.Extra++
						}
					}
				}
				analyze(&r)
				must(write(filepath.Join(*assetDir, "packed", r.ID+".t64f"), data))
				rows = append(rows, r)
			}
		}
		fmt.Println("measured", f.Name)
	}
	pareto(rows)
	must(saveCSV(rows))
	generatedTables := tables(rows)
	must(write("output/TABLES.md", generatedTables))
	must(updateReport(generatedTables))
	must(write("output/pareto.svg", plot(rows, fonts)))
	must(specimens(rows, *assetDir))
	must(assetManifest(*assetDir))
	fmt.Printf("PASS: %d fonts, %d candidates, ASCII95 + %d coverage probes; outputs in output/\n", len(fonts), len(rows), rows[0].ExtraTotal)
}

func updateReport(tables []byte) error {
	report, err := os.ReadFile("RESULTS.md")
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return err
	}
	begin, end := "<!-- BEGIN GENERATED PARETO -->", "<!-- END GENERATED PARETO -->"
	a, b := strings.Index(string(report), begin), strings.Index(string(report), end)
	if a < 0 || b < a {
		return fmt.Errorf("RESULTS.md: missing Pareto markers")
	}
	section := strings.SplitN(strings.SplitN(string(tables), "## Global frontier (sizes and bit depths pooled)\n\n", 2)[1], "## 8 px frontier", 2)[0]
	out := string(report[:a+len(begin)]) + "\n\n" + strings.TrimSpace(section) + "\n\n" + string(report[b:])
	return write("RESULTS.md", []byte(out))
}

func assetManifest(dir string) error {
	var b bytes.Buffer
	w := csv.NewWriter(&b)
	_ = w.Write([]string{"relative_path", "bytes", "sha256"})
	err := filepath.WalkDir(dir, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if d.Name() == "initial-unverified" {
				return filepath.SkipDir
			}
			return nil
		}
		rel, err := filepath.Rel(dir, path)
		if err != nil {
			return err
		}
		if !(strings.HasSuffix(rel, ".png") || strings.HasSuffix(rel, ".raw") || strings.HasSuffix(rel, ".t64f")) {
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		return w.Write([]string{filepath.ToSlash(rel), strconv.Itoa(len(data)), digest(data)})
	})
	if err != nil {
		return err
	}
	w.Flush()
	if err := w.Error(); err != nil {
		return err
	}
	return write("output/binary_assets.csv", b.Bytes())
}
