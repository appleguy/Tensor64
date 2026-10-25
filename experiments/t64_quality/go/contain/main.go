// contain: inverted word-window containment. Holds the (small) input docs in memory and streams the (large) reference
// shards, so memory is O(input), not O(reference). Reports, per input doc, how much of it occurs anywhere in the
// reference, and the first reference file:line that hit (for hand checking).
//
// Two modes:
//
//	shingle (default): every distinct N-word window of the doc (N=13 by default, -n changes it) is looked up in the
//	  reference; Matched counts distinct shared windows. This is the training-data decontamination rule (13 words).
//	  Docs shorter than N words have no windows and can never be flagged.
//	exact: the WHOLE normalized doc must occur in the reference as a contiguous word sequence (Total is 1, Matched is 0
//	  or 1). Meant for short public benchmark items (BLiMP sentences, quiz questions) that the shingle mode cannot see.
//	  Docs are indexed by their first min(words, N) words (N=8 by default) and every candidate hit is verified word by
//	  word, so a hash collision never produces a match. Docs under -min-words words are not scanned (Total 0).
//
// Words are lower-cased; -norm ws splits on whitespace (the original rule), -norm alnum splits on every character that
// is not a letter or digit, so punctuation and quote style do not hide a match (default for exact mode).
//
// usage: contain [-mode shingle|exact] [-n N] [-norm ws|alnum] [-min-words K] -in DIR_WITH_JSONL -out report.json REF1.jsonl ...
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"unicode"
)

const n = 13            // default shingle length
const exactPrefix = 8   // default index-prefix length of exact mode
const exactMinWords = 4 // default shortest item that exact mode scans
const P = 0x9E3779B97F4A7C15

type row struct {
	ID   string `json:"id"`
	Text string `json:"text"`
}

type config struct {
	Mode     string // "shingle" or "exact"
	N        int    // window length (shingle) or index-prefix length (exact)
	Norm     string // "ws" or "alnum"
	MinWords int    // exact mode: items with fewer words are not scanned
}

func defaultConfig() config { return config{Mode: "shingle", N: n, Norm: "ws"} }

func exactConfig() config {
	return config{Mode: "exact", N: exactPrefix, Norm: "alnum", MinWords: exactMinWords}
}

func (c config) validate() error {
	if c.Mode != "shingle" && c.Mode != "exact" {
		return fmt.Errorf("mode %q: want shingle or exact", c.Mode)
	}
	if c.Norm != "ws" && c.Norm != "alnum" {
		return fmt.Errorf("norm %q: want ws or alnum", c.Norm)
	}
	if c.N < 1 {
		return fmt.Errorf("n %d: want >= 1", c.N)
	}
	return nil
}

func wordHash(w string) uint64 {
	h := uint64(14695981039346656037)
	for i := 0; i < len(w); i++ {
		h ^= uint64(w[i])
		h *= 1099511628211
	}
	return h
}

// normWords lower-cases t and splits it into words by the chosen rule.
func normWords(t, norm string) []string {
	t = strings.ToLower(t)
	if norm == "alnum" {
		return strings.FieldsFunc(t, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) })
	}
	return strings.Fields(t)
}

func hashWords(w []string) []uint64 {
	hs := make([]uint64, len(w))
	for i, x := range w {
		hs[i] = wordHash(x)
	}
	return hs
}

func powP(k int) uint64 {
	p := uint64(1)
	for i := 0; i < k-1; i++ {
		p *= P
	}
	return p
}

// roll calls f(pos, hash) for every k-word window of the word hashes hs, using the polynomial rolling hash.
func roll(hs []uint64, k int, f func(pos int, h uint64)) {
	if k < 1 || len(hs) < k {
		return
	}
	pk := powP(k)
	var h uint64
	for j := 0; j < k; j++ {
		h = h*P + hs[j]
	}
	f(0, h)
	for i := 1; i+k <= len(hs); i++ {
		h = (h-hs[i-1]*pk)*P + hs[i+k-1]
		f(i, h)
	}
}

// shingles calls f for every 13-word window (lower-cased, whitespace-split), including duplicates.
func shingles(t string, f func(uint64)) {
	roll(hashWords(normWords(t, "ws")), n, func(_ int, h uint64) { f(h) })
}

type hit struct {
	count int
	file  string
	line  int
}

type docRec struct {
	ID       string  `json:"id"`
	Domain   string  `json:"domain"`
	Total    int     `json:"distinct_shingles"`
	Matched  int     `json:"matched"`
	Frac     float64 `json:"frac"`
	FirstRef string  `json:"first_ref"`
}

type inDoc struct {
	ID, Domain, Text string
}

func readInputs(in string) []inDoc {
	files, _ := filepath.Glob(filepath.Join(in, "*.jsonl"))
	sort.Strings(files)
	var docs []inDoc
	for _, p := range files {
		dom := strings.TrimSuffix(strings.TrimPrefix(filepath.Base(p), "stageB_"), ".jsonl")
		fh, err := os.Open(p)
		if err != nil {
			panic(err)
		}
		br := bufio.NewReaderSize(fh, 1<<22)
		for {
			l, err := br.ReadBytes('\n')
			if len(bytes.TrimSpace(l)) > 0 {
				var r row
				if json.Unmarshal(l, &r) == nil {
					docs = append(docs, inDoc{ID: r.ID, Domain: dom, Text: r.Text})
				}
			}
			if err != nil {
				break
			}
		}
		fh.Close()
	}
	return docs
}

// scanRefs streams every reference file (up to workers at a time), calling visit(local, base, line, text) for each row
// and merge(local, base) once per file under a lock.
func scanRefs[L any](refs []string, workers int, newLocal func() L, visit func(L, string, int, string), merge func(L, string)) {
	var mu sync.Mutex
	sem := make(chan struct{}, workers)
	var wg sync.WaitGroup
	for _, rp := range refs {
		wg.Add(1)
		sem <- struct{}{}
		go func(rp string) {
			defer wg.Done()
			defer func() { <-sem }()
			local := newLocal()
			fh, err := os.Open(rp)
			if err != nil {
				fmt.Fprintln(os.Stderr, "open", rp, err)
				return
			}
			defer fh.Close()
			br := bufio.NewReaderSize(fh, 1<<22)
			ln := 0
			base := filepath.Base(rp)
			for {
				l, err := br.ReadBytes('\n')
				ln++
				if len(bytes.TrimSpace(l)) > 0 {
					var r row
					if json.Unmarshal(l, &r) == nil {
						visit(local, base, ln, r.Text)
					}
				}
				if err != nil {
					break
				}
			}
			mu.Lock()
			merge(local, base)
			mu.Unlock()
		}(rp)
	}
	wg.Wait()
}

func run(in string, refs []string, workers int) []docRec {
	return runCfg(in, refs, workers, defaultConfig())
}

func runCfg(in string, refs []string, workers int, cfg config) []docRec {
	if err := cfg.validate(); err != nil {
		panic(err)
	}
	inputs := readInputs(in)
	if cfg.Mode == "exact" {
		return runExact(inputs, refs, workers, cfg)
	}
	return runShingle(inputs, refs, workers, cfg)
}

func runShingle(inputs []inDoc, refs []string, workers int, cfg config) []docRec {
	docs := make([]docRec, len(inputs))
	owners := map[uint64][]int32{}
	for i, d := range inputs {
		seen := map[uint64]struct{}{}
		roll(hashWords(normWords(d.Text, cfg.Norm)), cfg.N, func(_ int, h uint64) {
			if _, ok := seen[h]; ok {
				return
			}
			seen[h] = struct{}{}
			owners[h] = append(owners[h], int32(i))
		})
		docs[i] = docRec{ID: d.ID, Domain: d.Domain, Total: len(seen)}
	}
	fmt.Fprintf(os.Stderr, "input docs %d, distinct %d-word shingles %d, ref files %d\n", len(docs), cfg.N, len(owners), len(refs))

	global := map[uint64]hit{}
	scanRefs(refs, workers, func() map[uint64]hit { return map[uint64]hit{} },
		func(local map[uint64]hit, base string, ln int, text string) {
			roll(hashWords(normWords(text, cfg.Norm)), cfg.N, func(_ int, h uint64) {
				if _, ok := owners[h]; ok {
					e := local[h]
					if e.count == 0 {
						e.file, e.line = base, ln
					}
					e.count++
					local[h] = e
				}
			})
		},
		func(local map[uint64]hit, base string) {
			for h, e := range local {
				g := global[h]
				if g.count == 0 {
					g.file, g.line = e.file, e.line
				}
				g.count += e.count
				global[h] = g
			}
			fmt.Fprintf(os.Stderr, "done %s local hits %d\n", base, len(local))
		})
	// per doc: matched distinct shingles, and the reference location that hit the most shingles of that doc
	per := make([]map[string]int, len(docs))
	for h, e := range global {
		for _, d := range owners[h] {
			docs[d].Matched++
			if per[d] == nil {
				per[d] = map[string]int{}
			}
			per[d][fmt.Sprintf("%s:%d", e.file, e.line)]++
		}
	}
	for i := range docs {
		if docs[i].Total > 0 {
			docs[i].Frac = float64(docs[i].Matched) / float64(docs[i].Total)
		}
		best, bc := "", 0
		for k, c := range per[i] {
			if c > bc || (c == bc && k < best) {
				best, bc = k, c
			}
		}
		if bc > 0 {
			docs[i].FirstRef = fmt.Sprintf("%s (%d)", best, bc)
		}
	}
	return docs
}

func equalWords(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// runExact looks for each whole normalized input doc as a contiguous word sequence in the reference. Items are indexed
// by the hash of their first k = min(words, cfg.N) words; one rolling pass per distinct k finds the candidates, and
// each candidate is verified word by word.
func runExact(inputs []inDoc, refs []string, workers int, cfg config) []docRec {
	docs := make([]docRec, len(inputs))
	words := make([][]string, len(inputs))
	index := map[int]map[uint64][]int32{} // prefix length -> prefix hash -> item indices
	scanned := 0
	for i, d := range inputs {
		docs[i] = docRec{ID: d.ID, Domain: d.Domain}
		w := normWords(d.Text, cfg.Norm)
		if len(w) == 0 || len(w) < cfg.MinWords {
			continue
		}
		words[i] = w
		docs[i].Total = 1
		scanned++
		k := len(w)
		if k > cfg.N {
			k = cfg.N
		}
		var h uint64
		for _, x := range w[:k] {
			h = h*P + wordHash(x)
		}
		if index[k] == nil {
			index[k] = map[uint64][]int32{}
		}
		index[k][h] = append(index[k][h], int32(i))
	}
	ks := make([]int, 0, len(index))
	for k := range index {
		ks = append(ks, k)
	}
	sort.Ints(ks)
	fmt.Fprintf(os.Stderr, "input docs %d, scanned as whole strings %d (min words %d), prefix lengths %v, ref files %d\n",
		len(docs), scanned, cfg.MinWords, ks, len(refs))

	global := map[int32]hit{}
	scanRefs(refs, workers, func() map[int32]hit { return map[int32]hit{} },
		func(local map[int32]hit, base string, ln int, text string) {
			rw := normWords(text, cfg.Norm)
			hs := hashWords(rw)
			for _, k := range ks {
				idx := index[k]
				roll(hs, k, func(pos int, h uint64) {
					for _, c := range idx[h] {
						w := words[c]
						if pos+len(w) <= len(rw) && equalWords(rw[pos:pos+len(w)], w) {
							e := local[c]
							if e.count == 0 {
								e.file, e.line = base, ln
							}
							e.count++
							local[c] = e
						}
					}
				})
			}
		},
		func(local map[int32]hit, base string) {
			for c, e := range local {
				g := global[c]
				if g.count == 0 || e.file < g.file || (e.file == g.file && e.line < g.line) {
					g.file, g.line = e.file, e.line
				}
				g.count += e.count
				global[c] = g
			}
			fmt.Fprintf(os.Stderr, "done %s local hits %d\n", base, len(local))
		})
	for c, g := range global {
		docs[c].Matched = 1
		docs[c].Frac = 1
		docs[c].FirstRef = fmt.Sprintf("%s:%d (%d)", g.file, g.line, g.count)
	}
	return docs
}

func main() {
	in := flag.String("in", "", "directory of input *.jsonl files, rows {id, text}")
	out := flag.String("out", "", "report json path")
	workers := flag.Int("w", 12, "reference files scanned in parallel")
	mode := flag.String("mode", "shingle", "shingle (distinct N-word windows) or exact (whole normalized string)")
	nflag := flag.Int("n", 0, "window length (shingle, default 13) or index-prefix length (exact, default 8)")
	norm := flag.String("norm", "", "ws (whitespace split) or alnum (letters and digits only); default ws for shingle, alnum for exact")
	minWords := flag.Int("min-words", -1, "exact mode: shortest item scanned (default 4)")
	flag.Parse()
	cfg := defaultConfig()
	if *mode == "exact" {
		cfg = exactConfig()
	}
	cfg.Mode = *mode
	if *nflag > 0 {
		cfg.N = *nflag
	}
	if *norm != "" {
		cfg.Norm = *norm
	}
	if *minWords >= 0 {
		cfg.MinWords = *minWords
	}
	if err := cfg.validate(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	docs := runCfg(*in, flag.Args(), *workers, cfg)
	b, _ := json.MarshalIndent(docs, "", " ")
	os.WriteFile(*out, b, 0o644)
	type agg struct{ n, ge1, ge3, ge10, ge50pct int }
	m := map[string]*agg{}
	for _, d := range docs {
		a := m[d.Domain]
		if a == nil {
			a = &agg{}
			m[d.Domain] = a
		}
		a.n++
		if d.Matched >= 1 {
			a.ge1++
		}
		if d.Matched >= 3 {
			a.ge3++
		}
		if d.Matched >= 10 {
			a.ge10++
		}
		if d.Frac >= 0.5 {
			a.ge50pct++
		}
	}
	keys := []string{}
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		a := m[k]
		fmt.Printf("%-10s docs %4d  >=1 match %4d  >=3 %4d  >=10 %4d  >=50%% of shingles %4d\n", k, a.n, a.ge1, a.ge3, a.ge10, a.ge50pct)
	}
}
