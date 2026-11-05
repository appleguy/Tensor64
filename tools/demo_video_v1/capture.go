package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"hash/crc32"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"unicode/utf8"
)

type Config struct {
	CaptureLabel string             `json:"capture_label"`
	Capture      string             `json:"capture"`
	Prompts      string             `json:"prompts"`
	Tokenizer    string             `json:"tokenizer"`
	Replay       string             `json:"replay"`
	Strict       string             `json:"strict"`
	Manifest     string             `json:"manifest"`
	Renderer     string             `json:"renderer"`
	Bindings     map[string]Binding `json:"bindings"`
	PIP          *PIP               `json:"pip,omitempty"`
}
type PIP struct {
	Path               string   `json:"path"`
	StartMarkerSeconds *float64 `json:"start_marker_seconds"`
}
type Binding struct {
	File    string  `json:"file"`
	Pointer string  `json:"pointer"`
	Divisor float64 `json:"divisor,omitempty"`
	Unit    string  `json:"unit,omitempty"`
}
type Token struct {
	Index int    `json:"index"`
	ID    int    `json:"id"`
	Start uint32 `json:"start_count"`
	End   uint32 `json:"end_count"`
	CRC   string `json:"logit_crc"`
}
type Prompt struct {
	Name      string          `json:"name"`
	Text      string          `json:"text"`
	IDs       []int           `json:"ids"`
	Start     uint32          `json:"start_count"`
	Tokens    []Token         `json:"tokens"`
	ExportSHA string          `json:"packed_export_sha256,omitempty"`
	Sampler   json.RawMessage `json:"sampler_settings,omitempty"`
}
type Capture struct {
	Schema  string   `json:"schema"`
	Hz      uint64   `json:"ticks_per_second"`
	Prompts []Prompt `json:"prompts"`
	RDRAM   uint64   `json:"rdram_bytes"`
	BuildID string   `json:"rom_build_id"`
	RunID   string   `json:"run_id,omitempty"`
}
type Event struct {
	Frame     int    `json:"frame"`
	Tick      uint64 `json:"elapsed_count"`
	Prompt    int    `json:"prompt"`
	Committed int    `json:"committed"`
}
type Session struct {
	Config      Config
	Capture     Capture
	Events      []Event
	Vocab       map[int][]byte
	Match       string
	CRCMatch    string
	Rate        float64
	InputHashes map[string]string
}

func readJSON(path string, v any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if err = json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("%s: %w", path, err)
	}
	return nil
}
func writeJSON(path string, v any) error {
	b, e := json.MarshalIndent(v, "", "  ")
	if e != nil {
		return e
	}
	return os.WriteFile(path, append(b, '\n'), 0644)
}
func digest(path string) (string, error) {
	b, e := os.ReadFile(path)
	if e != nil {
		return "", e
	}
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:]), nil
}
func abs(base, p string) string {
	if p == "" || filepath.IsAbs(p) {
		return p
	}
	return filepath.Join(base, p)
}
func fields(s string) map[string]string {
	m := map[string]string{}
	for _, f := range strings.Split(s, ",") {
		k, v, ok := strings.Cut(f, "=")
		if ok {
			m[k] = v
		}
	}
	return m
}
func number(m map[string]string, k string) (uint32, error) {
	v, ok := m[k]
	if !ok {
		return 0, fmt.Errorf("missing %s", k)
	}
	n, e := strconv.ParseUint(v, 10, 32)
	return uint32(n), e
}

// SRAM layout is shared with scripts/verify_grouped_stream_physical.py.
// Only a complete, CRC-checked DONE payload is accepted.
func payload(b []byte) ([]byte, uint64, error) {
	if len(b) != 32768 || string(b[:8]) != "T64HW02\x00" {
		return nil, 0, fmt.Errorf("not a complete T64HW02 SRAM image")
	}
	u := func(i int) uint32 { return binary.BigEndian.Uint32(b[i : i+4]) }
	n, crc, done, seq, hz, layout := u(8), u(12), u(16), u(20), u(24), u(28)
	limit := 32768 - 64
	if layout >= 2 {
		limit = 32768 - 64 - 608 - 64 - 64
	}
	if done != 0x444f4e45 || seq == 0 || hz < 45000000 || hz > 50000000 || n == 0 || uint64(n)+32 > uint64(limit) {
		return nil, 0, fmt.Errorf("invalid SRAM DONE envelope")
	}
	p := b[32 : 32+int(n)]
	if crc32.ChecksumIEEE(p) != crc || !utf8.Valid(p) || bytes.ContainsRune(p, 0) || p[len(p)-1] != '\n' {
		return nil, 0, fmt.Errorf("invalid SRAM payload CRC or text")
	}
	return p, uint64(hz), nil
}

func readCapture(path, prompts string) (Capture, error) {
	b, e := os.ReadFile(path)
	if e != nil {
		return Capture{}, e
	}
	if strings.HasSuffix(path, ".json") {
		var c Capture
		e = json.Unmarshal(b, &c)
		if e == nil && c.Schema != "t64.demo-capture.v1" {
			e = fmt.Errorf("unsupported capture JSON schema")
		}
		return c, e
	}
	p, hz, e := payload(b)
	if e != nil {
		return Capture{}, e
	}
	var meta struct {
		Prompts []Prompt `json:"prompts"`
	}
	if e = readJSON(prompts, &meta); e != nil {
		return Capture{}, e
	}
	c := Capture{Schema: "t64.demo-capture.v1", Hz: hz, Prompts: meta.Prompts}
	haveStart := map[int]bool{}
	finished := false
	for _, line := range strings.Split(string(p), "\n") {
		f := fields(line)
		switch {
		case strings.HasPrefix(line, "META,rom_build_id="):
			c.BuildID = f["rom_build_id"]
		case strings.HasPrefix(line, "T64BENCH,START,"):
			v, err := number(f, "rdram_bytes")
			if err != nil {
				return c, err
			}
			c.RDRAM = uint64(v)
		case strings.HasPrefix(line, "T64BENCH,E2E_PROMPT,"):
			v, err := number(f, "p")
			if err != nil || int(v) >= len(c.Prompts) || haveStart[int(v)] {
				return c, fmt.Errorf("invalid/duplicate prompt row")
			}
			start, err := number(f, "wall_start")
			if err != nil {
				return c, err
			}
			c.Prompts[v].Start = start
			haveStart[int(v)] = true
		case strings.HasPrefix(line, "T64BENCH,E2E_TOK,"):
			vals := map[string]uint32{}
			for _, k := range []string{"p", "i", "id", "start", "end", "ticks"} {
				v, err := number(f, k)
				if err != nil {
					return c, err
				}
				vals[k] = v
			}
			if int(vals["p"]) >= len(c.Prompts) || vals["end"]-vals["start"] != vals["ticks"] {
				return c, fmt.Errorf("token prompt/tick mismatch")
			}
			q := &c.Prompts[vals["p"]]
			q.Tokens = append(q.Tokens, Token{int(vals["i"]), int(vals["id"]), vals["start"], vals["end"], f["crc"]})
		case line == "STATUS,e2e_decoder,passed":
			finished = true
		}
	}
	if !finished || len(haveStart) != len(c.Prompts) {
		return c, fmt.Errorf("capture has missing prompt or terminal rows")
	}
	return c, nil
}

func readVocab(path string) (map[int][]byte, error) {
	var tok struct {
		Model struct {
			Vocab map[string]int `json:"vocab"`
		} `json:"model"`
		Decoder struct {
			Type string `json:"type"`
		} `json:"decoder"`
	}
	if e := readJSON(path, &tok); e != nil {
		return nil, e
	}
	if tok.Decoder.Type != "ByteLevel" {
		return nil, fmt.Errorf("only ByteLevel tokenizer decoding is supported")
	}
	// Standard byte-level BPE alphabet; no language-model inference runs here.
	alphabet := map[rune]byte{}
	next := 256
	for i := 0; i < 256; i++ {
		r := i
		if !(i >= 33 && i <= 126 || i >= 161 && i <= 172 || i >= 174) {
			r = next
			next++
		}
		alphabet[rune(r)] = byte(i)
	}
	out := map[int][]byte{}
	for s, id := range tok.Model.Vocab {
		var b []byte
		for _, r := range s {
			v, ok := alphabet[r]
			if !ok {
				return nil, fmt.Errorf("unsupported tokenizer alphabet rune %U", r)
			}
			b = append(b, v)
		}
		out[id] = b
	}
	return out, nil
}
func decode(v map[int][]byte, ids []int) (string, error) {
	var b []byte
	for _, id := range ids {
		p, ok := v[id]
		if !ok {
			return "", fmt.Errorf("token %d missing in vocabulary", id)
		}
		b = append(b, p...)
	}
	if !utf8.Valid(b) {
		return "", fmt.Errorf("invalid UTF-8 token sequence")
	}
	return string(b), nil
}
func committedText(s *Session, p, n int) (string, error) {
	ids := make([]int, n)
	for i := range ids {
		ids[i] = s.Capture.Prompts[p].Tokens[i].ID
	}
	return decode(s.Vocab, ids)
}

// Count is uint32. Unwrap using unsigned deltas in execution order, including
// prefill and inter-token/prompt gaps, rather than summing decode durations.
func timeline(c Capture, fps int, speed float64) ([]Event, error) {
	if c.Hz == 0 || len(c.Prompts) == 0 {
		return nil, fmt.Errorf("missing Count clock/prompts")
	}
	var events []Event
	names := map[string]bool{}
	prev := c.Prompts[0].Start
	var elapsed uint64
	advance := func(v uint32) error {
		d := v - prev
		if uint64(d) > c.Hz*60 {
			return fmt.Errorf("ambiguous Count gap >60 seconds")
		}
		elapsed += uint64(d)
		prev = v
		return nil
	}
	for p, q := range c.Prompts {
		if names[q.Name] {
			return nil, fmt.Errorf("duplicate capture prompt name")
		}
		names[q.Name] = true
		if q.Name == "" || q.Text == "" || len(q.Tokens) == 0 {
			return nil, fmt.Errorf("prompt missing name, question or tokens")
		}
		if e := advance(q.Start); e != nil {
			return nil, e
		}
		events = append(events, Event{frameAt(elapsed, c.Hz, fps, speed), elapsed, p, 0})
		for i, t := range q.Tokens {
			if t.Index != i {
				return nil, fmt.Errorf("unordered or duplicate token index")
			}
			if e := advance(t.Start); e != nil {
				return nil, e
			}
			if t.End == t.Start {
				return nil, fmt.Errorf("zero decode duration")
			}
			if e := advance(t.End); e != nil {
				return nil, e
			}
			events = append(events, Event{frameAt(elapsed, c.Hz, fps, speed), elapsed, p, i + 1})
		}
	}
	for i := 1; i < len(events); i++ {
		if events[i].Frame <= events[i-1].Frame {
			return nil, fmt.Errorf("events collide at this frame rate/speed; use a slower speed")
		}
	}
	if len(events) > 65534 {
		return nil, fmt.Errorf("capture exceeds state marker capacity")
	}
	return events, nil
}

func loadSession(dir string, fps int, speed float64) (*Session, error) {
	var cfg Config
	if e := readJSON(filepath.Join(dir, "demo_video.json"), &cfg); e != nil {
		return nil, e
	}
	for _, p := range []*string{&cfg.Capture, &cfg.Prompts, &cfg.Tokenizer, &cfg.Replay, &cfg.Strict, &cfg.Manifest, &cfg.Renderer} {
		*p = abs(dir, *p)
	}
	for k, b := range cfg.Bindings {
		b.File = abs(dir, b.File)
		cfg.Bindings[k] = b
	}
	if cfg.PIP != nil {
		cfg.PIP.Path = abs(dir, cfg.PIP.Path)
		if cfg.PIP.StartMarkerSeconds == nil || *cfg.PIP.StartMarkerSeconds < 0 {
			return nil, fmt.Errorf("PIP requires a nonnegative start_marker_seconds")
		}
	}
	c, e := readCapture(cfg.Capture, cfg.Prompts)
	if e != nil {
		return nil, e
	}
	if len(c.Prompts) == 0 {
		return nil, fmt.Errorf("capture has no prompts")
	}
	if !strings.HasSuffix(cfg.Capture, ".json") && cfg.Manifest == "" {
		return nil, fmt.Errorf("SRAM capture requires its build manifest")
	}
	v, e := readVocab(cfg.Tokenizer)
	if e != nil {
		return nil, e
	}
	s := &Session{Config: cfg, Capture: c, Vocab: v, Match: "TBD", CRCMatch: "TBD", InputHashes: map[string]string{}}
	for _, p := range []string{filepath.Join(dir, "demo_video.json"), cfg.Capture, cfg.Prompts, cfg.Tokenizer, cfg.Replay, cfg.Strict, cfg.Manifest, cfg.Renderer} {
		if p != "" {
			h, err := digest(p)
			if err != nil {
				return nil, err
			}
			s.InputHashes[p] = h
		}
	}
	for _, b := range cfg.Bindings {
		if h, err := digest(b.File); err == nil {
			s.InputHashes[b.File] = h
		}
	}
	if cfg.PIP != nil {
		h, err := digest(cfg.PIP.Path)
		if err != nil {
			return nil, err
		}
		s.InputHashes[cfg.PIP.Path] = h
	}
	if cfg.Prompts != "" {
		var pm struct {
			SHA string `json:"tokenizer_sha256"`
		}
		if e = readJSON(cfg.Prompts, &pm); e != nil {
			return nil, e
		}
		if pm.SHA == "" || pm.SHA != s.InputHashes[cfg.Tokenizer] {
			return nil, fmt.Errorf("prompt/tokenizer hash binding missing or different")
		}
	}
	// Reconstruct the ROM's prompt blob and bind question strings/IDs to capture.
	var weightsSHA string
	if cfg.Manifest != "" && !strings.HasSuffix(cfg.Capture, ".json") {
		var m struct {
			BuildID    string `json:"rom_build_id"`
			PromptSHA  string `json:"prompts_sha256"`
			WeightsSHA string `json:"weights_sha256"`
		}
		if e = readJSON(cfg.Manifest, &m); e != nil {
			return nil, e
		}
		weightsSHA = m.WeightsSHA
		if m.BuildID == "" || m.BuildID != c.BuildID {
			return nil, fmt.Errorf("capture/build ID mismatch")
		}
		b := new(bytes.Buffer)
		b.WriteString("T64PRM01")
		binary.Write(b, binary.BigEndian, uint32(len(c.Prompts)))
		binary.Write(b, binary.BigEndian, uint32(len(c.Prompts[0].Tokens)))
		for _, q := range c.Prompts {
			binary.Write(b, binary.BigEndian, uint32(len(q.IDs)))
			for _, id := range q.IDs {
				if id < 0 || id > 65535 {
					return nil, fmt.Errorf("prompt token outside uint16")
				}
				binary.Write(b, binary.BigEndian, uint16(id))
			}
			for b.Len()%4 != 0 {
				b.WriteByte(0)
			}
		}
		sum := sha256.Sum256(b.Bytes())
		if m.PromptSHA != hex.EncodeToString(sum[:]) {
			return nil, fmt.Errorf("prompt blob hash mismatch")
		}
	}
	var decodeTicks uint64
	for _, q := range c.Prompts {
		decoded, err := decode(v, q.IDs)
		if err != nil || decoded != q.Text {
			return nil, fmt.Errorf("prompt %s text does not match its tokenizer IDs", q.Name)
		}
		for _, t := range q.Tokens {
			decodeTicks += uint64(t.End - t.Start)
		}
	}
	if cfg.Replay != "" {
		var rep struct {
			Schema  string `json:"schema"`
			RunID   string `json:"run_id"`
			BlobSHA string `json:"blob_sha256"`
			Results []struct {
				Name   string   `json:"name"`
				Tokens []int    `json:"tokens"`
				CRCs   []string `json:"logit_crc32"`
			} `json:"results"`
			Prompts []struct {
				Name      string          `json:"prompt_id"`
				Tokens    []int           `json:"token_ids"`
				CRCs      []string        `json:"token_logit_crcs"`
				ExportSHA string          `json:"packed_export_sha256"`
				Sampler   json.RawMessage `json:"sampler_settings"`
			} `json:"prompts"`
		}
		if e = readJSON(cfg.Replay, &rep); e != nil {
			return nil, e
		}
		if (len(rep.Results) == 0) == (len(rep.Prompts) == 0) {
			return nil, fmt.Errorf("replay needs exactly one supported prompt-record format")
		}
		if len(rep.Results) > 0 && (weightsSHA == "" || weightsSHA != rep.BlobSHA) {
			return nil, fmt.Errorf("legacy replay/packed weights hash binding missing or different")
		}
		if len(rep.Prompts) > 0 {
			if rep.Schema != "t64.cpu-replay.v1" || c.RunID == "" || rep.RunID != c.RunID {
				return nil, fmt.Errorf("replay schema/run identity mismatch")
			}
			for _, q := range c.Prompts {
				found := false
				for _, r := range rep.Prompts {
					if q.Name == r.Name {
						found = true
						var a, b any
						if q.ExportSHA == "" || q.ExportSHA != r.ExportSHA || json.Unmarshal(q.Sampler, &a) != nil || json.Unmarshal(r.Sampler, &b) != nil {
							return nil, fmt.Errorf("replay export/sampler identity missing or different")
						}
						aa, _ := json.Marshal(a)
						bb, _ := json.Marshal(b)
						if !bytes.Equal(aa, bb) {
							return nil, fmt.Errorf("replay sampler identity mismatch")
						}
					}
				}
				if !found {
					return nil, fmt.Errorf("replay prompt missing")
				}
			}
		}
		type expected struct {
			ids  []int
			crcs []string
		}
		byName := map[string]expected{}
		for _, q := range rep.Results {
			if _, ok := byName[q.Name]; ok {
				return nil, fmt.Errorf("duplicate replay prompt")
			}
			byName[q.Name] = expected{q.Tokens, q.CRCs}
		}
		for _, q := range rep.Prompts {
			if _, ok := byName[q.Name]; ok {
				return nil, fmt.Errorf("duplicate replay prompt")
			}
			byName[q.Name] = expected{q.Tokens, q.CRCs}
		}
		match, crcMatch, crcKnown := len(byName) == len(c.Prompts), true, true
		for _, q := range c.Prompts {
			r, ok := byName[q.Name]
			if !ok || len(r.ids) != len(q.Tokens) {
				match = false
			}
			if len(r.crcs) != len(q.Tokens) {
				crcKnown = false
			}
			for i, t := range q.Tokens {
				if i >= len(r.ids) || t.ID != r.ids[i] {
					match = false
				}
				if t.CRC == "" {
					crcKnown = false
				}
				if i < len(r.crcs) && !strings.EqualFold(t.CRC, r.crcs[i]) {
					crcMatch = false
				}
			}
		}
		s.Match = verdict(match)
		if crcKnown {
			s.CRCMatch = verdict(crcMatch)
		}
	}
	count := 0
	for _, q := range c.Prompts {
		count += len(q.Tokens)
	}
	s.Rate = float64(count) * float64(c.Hz) / float64(decodeTicks)
	// Strict report is a binding, never a source for synthetic token timing.
	if cfg.Strict != "" {
		var st struct {
			SRAMSHA string `json:"sram_sha256"`
			Hz      struct {
				Hz uint64 `json:"ticks_per_second"`
			} `json:"envelope"`
		}
		if e = readJSON(cfg.Strict, &st); e != nil {
			return nil, e
		}
		if st.SRAMSHA != s.InputHashes[cfg.Capture] || st.Hz.Hz != c.Hz {
			return nil, fmt.Errorf("strict receipt/capture hash or clock mismatch")
		}
	}
	s.Events, e = timeline(c, fps, speed)
	return s, e
}
func verdict(b bool) string {
	if b {
		return "PASS"
	}
	return "FAIL"
}
