package main

import (
	"bufio"
	"crypto/md5"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"time"
)

type motif struct {
	Name  string `json:"name"`
	Kind  string `json:"kind"`
	Count int    `json:"kept_count"`
}
type filterStats struct {
	Input               string  `json:"input"`
	InputCount          int     `json:"input_count"`
	Kept                int     `json:"kept"`
	ProtectedTailKept   int     `json:"protected_human_kept"`
	DropExact           int     `json:"drop_exact"`
	DropNear            int     `json:"drop_near"`
	DropMotif           int     `json:"drop_motif"`
	NearMode            string  `json:"near_mode"`
	NearChecks          int64   `json:"near_jaccard_checks"`
	NearSharedBands     int64   `json:"near_shared_bands"`
	MotifCap            int     `json:"motif_cap_count"`
	RequestedMaxShare   float64 `json:"requested_max_df_share"`
	ActualMaxMotifShare float64 `json:"actual_max_monitored_df_share"`
	MaxMotif            string  `json:"max_monitored_motif"`
	Motifs              []motif `json:"monitored_motifs"`
	BeforeTokenSample   int     `json:"before_token_sample"`
	AfterTokenSample    int     `json:"after_token_sample"`
	BeforeWords         int64   `json:"words_before"`
	AfterWords          int64   `json:"words_after"`
	Seconds             float64 `json:"seconds"`
}
type sampleEntry struct {
	Reason string `json:"reason,omitempty"`
	Text   string `json:"text"`
}
type reservoir struct {
	n     int
	seen  int
	items []sampleEntry
	rng   *rand.Rand
}

func newReservoir(n int, seed int64) *reservoir {
	return &reservoir{n: n, rng: rand.New(rand.NewSource(seed))}
}
func (r *reservoir) add(e sampleEntry) {
	r.seen++
	if len(r.items) < r.n {
		r.items = append(r.items, e)
	} else if j := r.rng.Intn(r.seen); j < r.n {
		r.items[j] = e
	}
}

type bufferedJSONL struct {
	f *os.File
	w *bufio.Writer
}

func createJSONL(filename string) (*bufferedJSONL, error) {
	f, err := os.Create(filename)
	if err != nil {
		return nil, err
	}
	return &bufferedJSONL{f, bufio.NewWriterSize(f, 2<<20)}, nil
}
func (b *bufferedJSONL) add(v any) error {
	raw, err := json.Marshal(v)
	if err != nil {
		return err
	}
	if _, err = b.w.Write(raw); err != nil {
		return err
	}
	return b.w.WriteByte('\n')
}
func (b *bufferedJSONL) close() error {
	if err := b.w.Flush(); err != nil {
		b.f.Close()
		return err
	}
	return b.f.Close()
}

func runFilter(in, analysisFile, outdir, nearMode string, share float64, explicitCap, protectAfter, maxDocs int) error {
	started := time.Now()
	if nearMode != "full" && nearMode != "sample" {
		return fmt.Errorf("near mode must be full or sample")
	}
	data, err := os.ReadFile(analysisFile)
	if err != nil {
		return err
	}
	var a analysis
	if err = json.Unmarshal(data, &a); err != nil {
		return err
	}
	if a.InputCount < 1 || a.SampleCount < 1 {
		return fmt.Errorf("empty analysis")
	}
	if in != a.Input {
		return fmt.Errorf("analysis input mismatch: %s != %s", in, a.Input)
	}
	if share <= 0 || share > 1 {
		return fmt.Errorf("bad max share %g", share)
	}
	if err = os.MkdirAll(outdir, 0755); err != nil {
		return err
	}
	capCount := explicitCap
	if capCount < 1 {
		capCount = int(math.Floor(float64(a.InputCount) * share * 0.70))
	}
	if capCount < 1 {
		capCount = 1
	}
	motifs := make([]motif, 0, 3500)
	phrases := make(map[uint64]int)
	openings := make(map[string]int)
	closings := make(map[string]int)
	motifMinDF := max(3, int(math.Ceil(float64(a.SampleCount)*0.0005)))
	for _, p := range a.Motifs {
		if p.SampleDF < motifMinDF || p.Phrase == "" {
			continue
		}
		ws := strings.Fields(p.Phrase)
		if len(ws) < 6 || len(ws) > 10 || !meaningfulPhrase(ws) {
			continue
		}
		id := len(motifs)
		phrases[phraseHash(prefixes(ws), 0, len(ws))] = id
		motifs = append(motifs, motif{Name: p.Phrase, Kind: "phrase"})
	}
	for _, p := range a.Openings {
		if p.SampleDF < max(3, int(math.Ceil(float64(a.SampleCount)*0.001))) {
			continue
		}
		id := len(motifs)
		openings[p.Sentence] = id
		motifs = append(motifs, motif{Name: p.Sentence, Kind: "opening"})
	}
	for _, p := range a.Closings {
		if p.SampleDF < max(3, int(math.Ceil(float64(a.SampleCount)*0.001))) {
			continue
		}
		id := len(motifs)
		closings[p.Sentence] = id
		motifs = append(motifs, motif{Name: p.Sentence, Kind: "closing"})
	}
	fmt.Fprintf(os.Stderr, "filter: monitoring %d motifs, cap %d, near=%s\n", len(motifs), capCount, nearMode)
	output, err := createJSONL(filepath.Join(outdir, "kept.jsonl"))
	if err != nil {
		return err
	}
	before, err := createJSONL(filepath.Join(outdir, "sample_before.jsonl"))
	if err != nil {
		return err
	}
	after, err := createJSONL(filepath.Join(outdir, "sample_after.jsonl"))
	if err != nil {
		return err
	}
	exactSeen := make(map[[16]byte]struct{})
	nearIndex := newNearIndex()
	keptExamples, droppedExamples := newReservoir(20, 499), newReservoir(20, 501)
	s := filterStats{Input: in, NearMode: nearMode, MotifCap: capCount, RequestedMaxShare: share}
	s.Motifs = motifs
	n, err := scanJSONL(in, maxDocs, func(i int, text string) error {
		s.BeforeWords += int64(len(words(text)))
		if pickSample(i, 80) {
			if err := before.add(document{Text: text}); err != nil {
				return err
			}
			s.BeforeTokenSample++
		}
		protected := i >= protectAfter && protectAfter >= 0
		reason := ""
		digest := md5.Sum([]byte(text))
		if _, ok := exactSeen[digest]; ok {
			reason = "exact"
		} else {
			exactSeen[digest] = struct{}{}
		}
		// The same normalized words are used by motif and near-duplicate logic.
		var ws []string
		var sh []uint64
		if reason == "" {
			ws = words(text)
			if nearMode == "full" || pickSample(i, 80) {
				sh = fiveShingles(ws)
				if nearIndex.isNear(sh) {
					reason = "near"
				}
			}
		}
		matched := make([]int, 0, 8)
		if reason == "" {
			p := prefixes(ws)
			found := make(map[int]bool)
			for length := 6; length <= 10; length++ {
				for j := 0; j+length <= len(ws); j++ {
					id, ok := phrases[phraseHash(p, j, length)]
					if ok && !found[id] {
						matched = append(matched, id)
						found[id] = true
					}
				}
			}
			opening, closing := firstLastSentences(text)
			if id, ok := openings[opening]; ok && !found[id] {
				matched = append(matched, id)
				found[id] = true
			}
			if id, ok := closings[closing]; ok && !found[id] {
				matched = append(matched, id)
				found[id] = true
			}
			if !protected {
				for _, id := range matched {
					if s.Motifs[id].Count >= capCount {
						reason = "motif: " + s.Motifs[id].Name
						break
					}
				}
			}
		}
		if reason != "" {
			switch {
			case reason == "exact":
				s.DropExact++
			case reason == "near":
				s.DropNear++
			default:
				s.DropMotif++
			}
			droppedExamples.add(sampleEntry{Reason: reason, Text: text})
		} else {
			if err := output.add(document{Text: text}); err != nil {
				return err
			}
			if nearMode == "full" || pickSample(i, 80) {
				nearIndex.add(sh)
			}
			for _, id := range matched {
				s.Motifs[id].Count++
			}
			s.Kept++
			if protected {
				s.ProtectedTailKept++
			}
			s.AfterWords += int64(len(ws))
			keptExamples.add(sampleEntry{Text: text})
			if pickSample(s.Kept-1, 80) {
				if err := after.add(document{Text: text}); err != nil {
					return err
				}
				s.AfterTokenSample++
			}
		}
		if i > 0 && i%250000 == 0 {
			fmt.Fprintf(os.Stderr, "filter: read %d, kept %d, drop exact/near/motif %d/%d/%d, %s\n",
				i, s.Kept, s.DropExact, s.DropNear, s.DropMotif, time.Since(started).Round(time.Second))
		}
		return nil
	})
	if err != nil {
		return err
	}
	s.InputCount = n
	s.NearChecks = nearIndex.comparisons
	s.NearSharedBands = nearIndex.sharedBands
	for _, m := range s.Motifs {
		if s.Kept > 0 && float64(m.Count)/float64(s.Kept) > s.ActualMaxMotifShare {
			s.ActualMaxMotifShare = float64(m.Count) / float64(s.Kept)
			s.MaxMotif = m.Name
		}
	}
	s.Seconds = time.Since(started).Seconds()
	if err = output.close(); err != nil {
		return err
	}
	if err = before.close(); err != nil {
		return err
	}
	if err = after.close(); err != nil {
		return err
	}
	for _, r := range []struct {
		name    string
		entries []sampleEntry
	}{
		{"spotcheck_kept.jsonl", keptExamples.items},
		{"spotcheck_dropped.jsonl", droppedExamples.items},
	} {
		w, err := createJSONL(filepath.Join(outdir, r.name))
		if err != nil {
			return err
		}
		for _, e := range r.entries {
			if err := w.add(e); err != nil {
				return err
			}
		}
		if err := w.close(); err != nil {
			return err
		}
	}
	if err = saveJSON(filepath.Join(outdir, "filter_stats.json"), s); err != nil {
		return err
	}
	b, _ := json.Marshal(map[string]any{"input": n, "kept": s.Kept, "exact": s.DropExact,
		"near": s.DropNear, "motif": s.DropMotif, "max_monitor_share": s.ActualMaxMotifShare,
		"cap": capCount, "seconds": s.Seconds})
	fmt.Println(string(b))
	return nil
}
