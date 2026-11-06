// Compiled beside an unchanged copy of tools/demo_video_v1/capture.go.
// Reuse its CRC, tokenizer, packed-export and CPU-replay identity validation.
package main

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

func frameAt(ticks, hz uint64, fps int, speed float64) int {
	return int(math.Ceil(float64(ticks) * float64(fps) / (float64(hz) * speed)))
}

func cstring(s string) string {
	var b strings.Builder
	b.WriteByte('"')
	for _, v := range []byte(s) {
		fmt.Fprintf(&b, "\\%03o", v)
	}
	b.WriteByte('"')
	return b.String()
}

func tokenizerHeader(session *Session, out string) error {
	var doc struct {
		Model struct {
			Vocab  map[string]uint16
			Merges [][2]string
		}
	}
	if err := readJSON(session.Config.Tokenizer, &doc); err != nil {
		return err
	}
	if len(doc.Model.Vocab) != 8192 {
		return fmt.Errorf("L110 requires exact 8192-token vocabulary")
	}
	byBytes := map[string]int{}
	var pool []byte
	offsets := []int{0}
	for id := 0; id < 8192; id++ {
		piece, ok := session.Vocab[id]
		if !ok {
			return fmt.Errorf("missing ID")
		}
		byBytes[string(piece)] = id
		pool = append(pool, piece...)
		offsets = append(offsets, len(pool))
	}
	type merge struct{ a, b, out, rank uint16 }
	merges := []merge{}
	for rank, p := range doc.Model.Merges {
		a, ok1 := doc.Model.Vocab[p[0]]
		b, ok2 := doc.Model.Vocab[p[1]]
		result, ok3 := doc.Model.Vocab[p[0]+p[1]]
		if !ok1 || !ok2 || !ok3 || rank > 65535 {
			return fmt.Errorf("invalid merge")
		}
		merges = append(merges, merge{a, b, result, uint16(rank)})
	}
	sort.Slice(merges, func(i, j int) bool {
		if merges[i].a != merges[j].a {
			return merges[i].a < merges[j].a
		}
		return merges[i].b < merges[j].b
	})
	var h strings.Builder
	h.WriteString("/* Generated tokenizer of the pinned historical L110 model. */\n#include <stdint.h>\nstatic const uint8_t demo_token_pool[]=\n")
	for i := 0; i < len(pool); i += 128 {
		end := i + 128
		if end > len(pool) {
			end = len(pool)
		}
		fmt.Fprintf(&h, "%s\n", cstring(string(pool[i:end])))
	}
	h.WriteString(";\nstatic const uint32_t demo_token_offsets[]={\n")
	for _, off := range offsets {
		fmt.Fprintf(&h, "%d,", off)
	}
	h.WriteString("};\nstatic const uint16_t demo_byte_ids[]={\n")
	for i := 0; i < 256; i++ {
		id, ok := byBytes[string([]byte{byte(i)})]
		if !ok {
			return fmt.Errorf("missing byte fallback %d", i)
		}
		fmt.Fprintf(&h, "%d,", id)
	}
	h.WriteString("};\nstatic const struct { uint16_t a,b,out,rank; } demo_merges[]={\n")
	for _, m := range merges {
		fmt.Fprintf(&h, "{%d,%d,%d,%d},\n", m.a, m.b, m.out, m.rank)
	}
	h.WriteString("};\n")
	return os.WriteFile(filepath.Join(out, "tokenizer_data.h"), []byte(h.String()), 0644)
}
func assets() error {
	if len(os.Args) != 4 {
		return fmt.Errorf("usage: assets REPO REPLAY_MANIFEST OUTPUT_DIR")
	}
	repo, manifest, out := os.Args[1], os.Args[2], os.Args[3]
	var source struct{ Schema, Session, Label string }
	if err := readJSON(manifest, &source); err != nil {
		return err
	}
	if source.Schema != "t64.convention-replay-source.v1" {
		return fmt.Errorf("unsupported replay manifest")
	}
	session, err := loadSession(source.Session, 30, 1)
	if err != nil {
		return err
	}
	if session.Match != "PASS" {
		return fmt.Errorf("recorded token identity must PASS")
	}
	var menu struct {
		Questions []struct{ ID, Text, Tag, Topic string }
	}
	var scripts struct {
		Lines []struct{ ID, Text, Tag string }
	}
	public := filepath.Join(repo, "persona/ultra/convention_v1")
	menuPath, scriptPath := filepath.Join(public, "booth_menu.json"), filepath.Join(public, "scripts.json")
	if err = readJSON(menuPath, &menu); err != nil {
		return err
	}
	if err = readJSON(scriptPath, &scripts); err != nil {
		return err
	}
	if len(menu.Questions) != 24 {
		return fmt.Errorf("expected T-34's 24 booth questions")
	}
	lines := map[string]string{}
	for _, q := range scripts.Lines {
		if q.Tag != "scripted" {
			return fmt.Errorf("missing scripted tag")
		}
		lines[q.ID] = q.Text
	}
	if lines["intro"] == "" || lines["pick_question"] == "" {
		return fmt.Errorf("missing T-34 lines")
	}
	var h strings.Builder
	h.WriteString("/* Generated from verified recorded data; UNCLEAN. Do not edit. */\n#include \"demo.h\"\nstatic const demo_question demo_menu[]={\n")
	for _, q := range menu.Questions {
		if q.Tag != "scripted" || len(q.Text) > 512 {
			return fmt.Errorf("invalid menu item %s", q.ID)
		}
		cap := 64
		if q.ID == "BM-015" {
			cap = 96
		}
		fmt.Fprintf(&h, "{%s,%s,%d},\n", cstring(q.ID), cstring(q.Text), cap)
	}
	h.WriteString("};\n")
	rates := []uint64{}
	for p, q := range session.Capture.Prompts {
		if len(q.Tokens) == 0 {
			return fmt.Errorf("empty recorded prompt")
		}
		fmt.Fprintf(&h, "static const demo_recorded_token demo_replay_%d[]={\n", p)
		var elapsed, decode uint64
		prior := q.Start
		for _, t := range q.Tokens {
			elapsed += uint64(t.End - prior)
			prior = t.End
			decode += uint64(t.End - t.Start)
			piece, ok := session.Vocab[t.ID]
			if !ok {
				return fmt.Errorf("missing token %d", t.ID)
			}
			if strings.IndexByte(string(piece), 0) >= 0 {
				return fmt.Errorf("NUL in replay text")
			}
			fmt.Fprintf(&h, "{%d,%d,%s},\n", t.ID, elapsed*1000/session.Capture.Hz, cstring(string(piece)))
		}
		h.WriteString("};\n")
		if decode == 0 {
			return fmt.Errorf("zero recorded decode ticks")
		}
		rates = append(rates, uint64(len(q.Tokens))*session.Capture.Hz*1000/decode)
	}
	h.WriteString("static const demo_replay demo_replays[]={\n")
	for p, q := range session.Capture.Prompts {
		fmt.Fprintf(&h, "{%s,%s,demo_replay_%d,%d,%d},\n", cstring(q.Name), cstring(q.Text), p, len(q.Tokens), rates[p])
	}
	fmt.Fprintf(&h, "};\nstatic const demo_assets convention_assets={demo_menu,24,%s,%s,demo_replays,%d};\n", cstring(lines["intro"]), cstring(lines["pick_question"]), len(rates))
	if err = os.MkdirAll(out, 0755); err != nil {
		return err
	}
	if err = os.WriteFile(filepath.Join(out, "assets.h"), []byte(h.String()), 0644); err != nil {
		return err
	}
	if err = tokenizerHeader(session, out); err != nil {
		return err
	}
	for _, p := range []string{manifest, menuPath, scriptPath} {
		sha, e := digest(p)
		if e != nil {
			return e
		}
		session.InputHashes[p] = sha
	}
	proof := map[string]any{"schema": "t64.convention-assets.v1", "label": source.Label, "evidence_class": "RECORDED_PHYSICAL_REPLAY", "data_status": "UNCLEAN", "token_identity": session.Match, "crc_identity": session.CRCMatch, "recorded_prompts": len(rates), "input_sha256": session.InputHashes, "kernel_executed": false, "timing": "Recorded per-token Count end stamps, nominal clock, decode-only rate"}
	b, e := json.MarshalIndent(proof, "", "  ")
	if e != nil {
		return e
	}
	return os.WriteFile(filepath.Join(out, "assets-proof.json"), append(b, '\n'), 0644)
}
func main() {
	if err := assets(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
