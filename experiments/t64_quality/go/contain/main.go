// contain: inverted 13-word shingle containment. Holds every shingle of the (small) input docs in a set and streams the
// (large) reference shards, so memory is O(input), not O(reference). Reports, per input doc, how many of its distinct
// shingles occur anywhere in the reference, and the first reference file:line that hit (for hand checking).
// usage: contain -in DIR_WITH_JSONL -out report.json REF1.jsonl REF2.jsonl ...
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
)

const n = 13
const P = 0x9E3779B97F4A7C15

var p12 uint64

func init() {
	p12 = 1
	for i := 0; i < n-1; i++ {
		p12 *= P
	}
}

type row struct {
	ID   string `json:"id"`
	Text string `json:"text"`
}

func wordHash(w string) uint64 {
	h := uint64(14695981039346656037)
	for i := 0; i < len(w); i++ {
		h ^= uint64(w[i])
		h *= 1099511628211
	}
	return h
}

// shingles calls f for every 13-word window (lower-cased, whitespace-split), including duplicates.
func shingles(t string, f func(uint64)) {
	w := strings.Fields(strings.ToLower(t))
	if len(w) < n {
		return
	}
	hs := make([]uint64, len(w))
	for i, x := range w {
		hs[i] = wordHash(x)
	}
	var h uint64
	for j := 0; j < n; j++ {
		h = h*P + hs[j]
	}
	f(h)
	for i := 1; i+n <= len(w); i++ {
		h = (h-hs[i-1]*p12)*P + hs[i+n-1]
		f(h)
	}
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

func run(in string, refs []string, workers int) []docRec {
	files, _ := filepath.Glob(filepath.Join(in, "*.jsonl"))
	sort.Strings(files)
	var docs []docRec
	owners := map[uint64][]int32{}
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
					idx := int32(len(docs))
					seen := map[uint64]struct{}{}
					shingles(r.Text, func(h uint64) {
						if _, ok := seen[h]; ok {
							return
						}
						seen[h] = struct{}{}
						owners[h] = append(owners[h], idx)
					})
					docs = append(docs, docRec{ID: r.ID, Domain: dom, Total: len(seen)})
				}
			}
			if err != nil {
				break
			}
		}
		fh.Close()
	}
	fmt.Fprintf(os.Stderr, "input docs %d, distinct shingles %d, ref files %d\n", len(docs), len(owners), len(refs))

	var mu sync.Mutex
	global := map[uint64]hit{}
	sem := make(chan struct{}, workers)
	var wg sync.WaitGroup
	for _, rp := range refs {
		wg.Add(1)
		sem <- struct{}{}
		go func(rp string) {
			defer wg.Done()
			defer func() { <-sem }()
			local := map[uint64]hit{}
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
						shingles(r.Text, func(h uint64) {
							if _, ok := owners[h]; ok {
								e := local[h]
								if e.count == 0 {
									e.file, e.line = base, ln
								}
								e.count++
								local[h] = e
							}
						})
					}
				}
				if err != nil {
					break
				}
			}
			mu.Lock()
			for h, e := range local {
				g := global[h]
				if g.count == 0 {
					g.file, g.line = e.file, e.line
				}
				g.count += e.count
				global[h] = g
			}
			mu.Unlock()
			fmt.Fprintf(os.Stderr, "done %s local hits %d\n", base, len(local))
		}(rp)
	}
	wg.Wait()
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

func main() {
	in := flag.String("in", "", "")
	out := flag.String("out", "", "")
	workers := flag.Int("w", 12, "")
	flag.Parse()
	docs := run(*in, flag.Args(), *workers)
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
