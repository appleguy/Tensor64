// audit_minhash.go: long-run data audit (b-913l8.8). Cross-source near-duplicate clusters (128-perm MinHash, 5-word shingles,
// 16 bands x 8 rows, verify >=103/128 agreement) and word 13-gram overlap with the eval sets, over every doc of every source.
//
//	go run audit_minhash.go -out DIR -evals a.jsonl,b.jsonl -src retro=PATH -src cosmopedia_v2=PATH ...
//
// Writes DIR/minhash.json (per-source and source-pair counts), DIR/dup_clusters.jsonl (first 3000 mixed-source clusters),
// DIR/eval13.jsonl (every doc with a 13-gram hit: src, line, eval file, eval id, kind).
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
)

const NP, BANDS, ROWS, AGREE = 128, 16, 8, 103

var A, B [NP]uint64

func mix(h, g uint64) uint64 {
	return (h ^ (g + 0x9e3779b97f4a7c15 + (h << 6) + (h >> 2))) * 0xff51afd7ed558ccd
}
func fnv(s string) uint64 {
	h := uint64(14695981039346656037)
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= 1099511628211
	}
	return h
}

// words: lowercase alnum runs
func words(t string) []string {
	var o []string
	st := -1
	for i := 0; i <= len(t); i++ {
		var c byte
		if i < len(t) {
			c = t[i]
		}
		if c >= 'A' && c <= 'Z' {
			c += 32
		}
		if (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') {
			if st < 0 {
				st = i
			}
		} else if st >= 0 {
			o = append(o, strings.ToLower(t[st:i]))
			st = -1
		}
	}
	return o
}
func hs(ws []string) []uint64 {
	o := make([]uint64, len(ws))
	for i, w := range ws {
		o[i] = fnv(w)
	}
	return o
}
func ng(h []uint64, i, n int) uint64 {
	x := uint64(n)
	for k := 0; k < n; k++ {
		x = mix(x, h[i+k])
	}
	return x
}

type srcFlag []string

func (s *srcFlag) String() string     { return strings.Join(*s, ",") }
func (s *srcFlag) Set(v string) error { *s = append(*s, v); return nil }

type evalRef struct{ file, id, kind string }

func main() {
	out := flag.String("out", "", "")
	evals := flag.String("evals", "", "")
	var srcs srcFlag
	flag.Var(&srcs, "src", "name=path.jsonl")
	flag.Parse()
	os.MkdirAll(*out, 0o755)
	for k := 0; k < NP; k++ {
		A[k] = fnv(fmt.Sprint("a", k)) | 1
		B[k] = fnv(fmt.Sprint("b", k))
	}
	// eval 13-grams: each text field alone, plus question+answer-like concatenations
	ev := map[uint64]evalRef{}
	addEval := func(txt string, r evalRef) {
		h := hs(words(txt))
		for i := 0; i+13 <= len(h); i++ {
			ev[ng(h, i, 13)] = r
		}
	}
	for _, f := range strings.Split(*evals, ",") {
		b, err := os.ReadFile(f)
		if err != nil {
			panic(err)
		}
		n := 0
		for _, line := range strings.Split(string(b), "\n") {
			if strings.TrimSpace(line) == "" {
				continue
			}
			var m map[string]any
			json.Unmarshal([]byte(line), &m)
			s := func(k string) string { v, _ := m[k].(string); return v }
			id := s("id")
			if id == "" {
				id = fmt.Sprint(n)
			}
			q := s("question")
			if q == "" {
				q = s("prompt")
			}
			fb := filepath.Base(f)
			addEval(q, evalRef{fb, id, "question"})
			for _, k := range []string{"answer", "neutral_reference", "ultra_reference", "source_passage"} {
				if v := s(k); v != "" {
					addEval(v, evalRef{fb, id, k})
					addEval(q+" "+v, evalRef{fb, id, "q+" + k})
				}
			}
			n++
		}
	}
	fmt.Println("eval 13-grams:", len(ev))

	type doc struct {
		src  uint8
		line int32
		sig  [NP]uint32
	}
	var names []string
	var docs []doc
	var mu sync.Mutex
	evOut, _ := os.Create(filepath.Join(*out, "eval13.jsonl"))
	evW := bufio.NewWriter(evOut)
	evHit := map[string]map[string]int{} // src -> eval file -> docs
	evDocs := map[string]int{}
	for si, sp := range srcs {
		name, path, _ := strings.Cut(sp, "=")
		names = append(names, name)
		fh, err := os.Open(path)
		if err != nil {
			panic(err)
		}
		br := bufio.NewReaderSize(fh, 1<<22)
		var lines [][]byte
		flush := func(base int) {
			res := make([]doc, len(lines))
			var wg sync.WaitGroup
			nw := 18
			per := (len(lines) + nw - 1) / nw
			for w := 0; w < nw; w++ {
				lo, hi := w*per, min((w+1)*per, len(lines))
				if lo >= hi {
					continue
				}
				wg.Add(1)
				go func() {
					defer wg.Done()
					for i := lo; i < hi; i++ {
						var r struct{ Text string }
						json.Unmarshal(lines[i], &r)
						h := hs(words(r.Text))
						d := doc{src: uint8(si), line: int32(base + i)}
						for k := range d.sig {
							d.sig[k] = ^uint32(0)
						}
						for j := 0; j+5 <= len(h); j++ {
							b := ng(h, j, 5)
							for k := 0; k < NP; k++ {
								v := uint32((b*A[k] + B[k]) >> 32)
								if v < d.sig[k] {
									d.sig[k] = v
								}
							}
						}
						res[i] = d
						for j := 0; j+13 <= len(h); j++ {
							if r0, ok := ev[ng(h, j, 13)]; ok {
								mu.Lock()
								fmt.Fprintf(evW, `{"src":%q,"line":%d,"eval":%q,"id":%q,"kind":%q}`+"\n", name, base+i, r0.file, r0.id, r0.kind)
								if evHit[name] == nil {
									evHit[name] = map[string]int{}
								}
								evHit[name][r0.file]++
								evDocs[name]++
								mu.Unlock()
								break
							}
						}
					}
				}()
			}
			wg.Wait()
			docs = append(docs, res...)
			lines = lines[:0]
		}
		base, n := 0, 0
		for {
			line, err := br.ReadBytes('\n')
			if len(line) > 1 {
				lines = append(lines, append([]byte(nil), line...))
				n++
			}
			if len(lines) >= 20000 || (err != nil && len(lines) > 0) {
				flush(base)
				base += 20000
				if err != nil {
					break
				}
			}
			if err != nil {
				break
			}
		}
		fh.Close()
		fmt.Println(name, n, "docs")
	}
	evW.Flush()
	evOut.Close()
	// LSH
	N := len(docs)
	parent := make([]int32, N)
	for i := range parent {
		parent[i] = int32(i)
	}
	var find func(x int32) int32
	find = func(x int32) int32 {
		for parent[x] != x {
			parent[x] = parent[parent[x]]
			x = parent[x]
		}
		return x
	}
	agree := func(a, b int) int {
		c := 0
		for k := 0; k < NP; k++ {
			if docs[a].sig[k] == docs[b].sig[k] {
				c++
			}
		}
		return c
	}
	idx := make([]int32, N)
	keys := make([]uint64, N)
	for b := 0; b < BANDS; b++ {
		for i := range docs {
			x := uint64(b)
			for r := 0; r < ROWS; r++ {
				x = mix(x, uint64(docs[i].sig[b*ROWS+r]))
			}
			keys[i], idx[i] = x, int32(i)
		}
		sort.Slice(idx, func(a, c int) bool { return keys[idx[a]] < keys[idx[c]] })
		for i := 0; i < N; {
			j := i
			for j < N && keys[idx[j]] == keys[idx[i]] {
				j++
			}
			if j-i > 1 {
				head := int(idx[i])
				for t := i + 1; t < j && t < i+200; t++ {
					cand := int(idx[t])
					if agree(head, cand) >= AGREE || agree(int(idx[t-1]), cand) >= AGREE {
						a, c := find(int32(head)), find(int32(cand))
						if a != c {
							parent[c] = a
						}
					}
				}
			}
			i = j
		}
	}
	cl := map[int32][]int32{}
	for i := range docs {
		r := find(int32(i))
		cl[r] = append(cl[r], int32(i))
	}
	type st struct {
		Docs, InWithin, InCross int
		Cross                   map[string]int
	}
	stats := map[string]*st{}
	for _, n := range names {
		stats[n] = &st{Cross: map[string]int{}}
	}
	for _, d := range docs {
		stats[names[d.src]].Docs++
	}
	// acquisition docs that sit in a cluster with a p2 doc (near-duplicate of replay data): src<TAB>line
	pf, _ := os.Create(filepath.Join(*out, "dups_in_p2.tsv"))
	pw := bufio.NewWriter(pf)
	for _, m := range cl {
		if len(m) < 2 {
			continue
		}
		hasP2 := false
		for _, i := range m {
			hasP2 = hasP2 || names[docs[i].src] == "p2"
		}
		for _, i := range m {
			if hasP2 && names[docs[i].src] != "p2" {
				fmt.Fprintf(pw, "%s\t%d\n", names[docs[i].src], docs[i].line)
			}
		}
	}
	pw.Flush()
	pf.Close()
	dc, _ := os.Create(filepath.Join(*out, "dup_clusters.jsonl"))
	dw := bufio.NewWriter(dc)
	written := 0
	for _, m := range cl {
		if len(m) < 2 {
			continue
		}
		seen := map[uint8]int{}
		for _, i := range m {
			seen[docs[i].src]++
		}
		mixed := len(seen) > 1
		for _, i := range m {
			s := stats[names[docs[i].src]]
			if seen[docs[i].src] > 1 {
				s.InWithin++
			}
			if mixed {
				cr := false
				for t := range seen {
					if t != docs[i].src {
						s.Cross[names[t]]++
						cr = true
					}
				}
				if cr {
					s.InCross++
				}
			}
		}
		if mixed && written < 3000 {
			var ms [][2]any
			for k, i := range m {
				if k >= 8 {
					break
				}
				ms = append(ms, [2]any{names[docs[i].src], docs[i].line})
			}
			b, _ := json.Marshal(map[string]any{"size": len(m), "m": ms})
			dw.Write(b)
			dw.WriteByte('\n')
			written++
		}
	}
	dw.Flush()
	dc.Close()
	res := map[string]any{"minhash": stats, "eval13_docs_by_source": evDocs, "eval13_by_source_file": evHit, "total_docs": N, "eval_13grams": len(ev)}
	b, _ := json.MarshalIndent(res, "", " ")
	os.WriteFile(filepath.Join(*out, "minhash.json"), b, 0o644)
	fmt.Println(string(b))
}
