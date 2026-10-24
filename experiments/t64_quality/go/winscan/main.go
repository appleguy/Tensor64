// winscan: report overlap of sealed windows with student training text.
// usage: winscan -win windows.jsonl -out hits.json FILE.jsonl...
// A window is hit if any doc shares >= -min 13-word shingles with it, or the doc sha256[:8] equals doc_sha16.
package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"hash/fnv"
	"os"
	"runtime"
	"strings"
	"sync"
)

const n = 13

type win struct {
	Domain, Sha16, Doc_sha16, Text string
}

func hs(w []string, i int) uint64 {
	h := fnv.New64a()
	for _, x := range w[i : i+n] {
		h.Write([]byte(x))
		h.Write([]byte{' '})
	}
	return h.Sum64()
}

func main() {
	wf := flag.String("win", "", "")
	of := flag.String("out", "hits.json", "")
	min := flag.Int("min", 3, "shingle matches to flag")
	flag.Parse()
	var wins []win
	idx := map[uint64][]int{} // shingle -> window ids
	docs := map[string]int{}
	fh, _ := os.Open(*wf)
	sc := bufio.NewScanner(fh)
	sc.Buffer(make([]byte, 1<<20), 1<<26)
	for sc.Scan() {
		var w win
		json.Unmarshal(sc.Bytes(), &w)
		id := len(wins)
		wins = append(wins, w)
		docs[w.Doc_sha16] = id
		t := strings.Fields(strings.ToLower(w.Text))
		for i := 0; i+n <= len(t); i++ {
			s := hs(t, i)
			idx[s] = append(idx[s], id)
		}
	}
	hits := make([]int, len(wins))
	exact := make([]bool, len(wins))
	var mu sync.Mutex
	files := make(chan string)
	var wg sync.WaitGroup
	for k := 0; k < runtime.NumCPU()-4; k++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for p := range files {
				f, err := os.Open(p)
				if err != nil {
					continue
				}
				s := bufio.NewScanner(f)
				s.Buffer(make([]byte, 1<<20), 1<<28)
				for s.Scan() {
					var d struct{ Text string }
					if json.Unmarshal(s.Bytes(), &d) != nil {
						continue
					}
					sh := sha256.Sum256([]byte(d.Text))
					local := map[int]int{}
					t := strings.Fields(strings.ToLower(d.Text))
					for i := 0; i+n <= len(t); i++ {
						for _, id := range idx[hs(t, i)] {
							local[id]++
						}
					}
					dh := hex.EncodeToString(sh[:8])
					mu.Lock()
					if id, ok := docs[dh]; ok {
						exact[id] = true
					}
					for id, c := range local {
						if c > hits[id] {
							hits[id] = c
						}
					}
					mu.Unlock()
				}
				f.Close()
			}
		}()
	}
	for _, p := range flag.Args() {
		files <- p
	}
	close(files)
	wg.Wait()
	mm := map[string]int{}
	for i, w := range wins {
		mm[w.Sha16] = hits[i]
	}
	byDom := map[string]map[string]int{}
	var flagged []string
	for i, w := range wins {
		m := byDom[w.Domain]
		if m == nil {
			m = map[string]int{"windows": 0, "hit": 0, "exact_doc": 0}
			byDom[w.Domain] = m
		}
		m["windows"]++
		if hits[i] >= *min {
			m["hit"]++
			flagged = append(flagged, w.Sha16)
		}
		if exact[i] {
			m["exact_doc"]++
			flagged = append(flagged, w.Sha16)
		}
	}
	b, _ := json.MarshalIndent(map[string]any{"min_shingles": *min, "by_domain": byDom, "flagged_sha16": flagged, "max_matches": mm, "files": len(flag.Args())}, "", " ")
	os.WriteFile(*of, b, 0644)
}
