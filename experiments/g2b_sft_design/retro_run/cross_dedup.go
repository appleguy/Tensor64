// cross_dedup.go: cross-source exact, 64-word prefix, and MinHash near-duplicate removal + eval 13-gram check.
// Keeps the highest-priority source (earliest -src flag) in each duplicate pair/cluster; sources in -keep-all are never dropped.
package main

import (
	"bufio"
	"crypto/sha256"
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

func loadEvals(evals string) map[uint64]evalRef {
	ev := map[uint64]evalRef{}
	if evals == "" {
		return ev
	}
	addEval := func(txt string, r evalRef) {
		h := hs(words(txt))
		for i := 0; i+13 <= len(h); i++ {
			ev[ng(h, i, 13)] = r
		}
	}
	for _, f := range strings.Split(evals, ",") {
		b, err := os.ReadFile(f)
		if err != nil {
			panic(err)
		}
		fb := filepath.Base(f)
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
	return ev
}

func main() {
	out := flag.String("out", "", "output directory")
	evals := flag.String("evals", "", "comma-separated eval jsonls")
	keepAllFlag := flag.String("keep-all", "p2,retro", "comma-separated sources never dropped")
	var srcs srcFlag
	flag.Var(&srcs, "src", "name=path.jsonl in priority order")
	flag.Parse()

	os.MkdirAll(*out, 0o755)
	for k := 0; k < NP; k++ {
		A[k] = fnv(fmt.Sprint("a", k)) | 1
		B[k] = fnv(fmt.Sprint("b", k))
	}
	keepAll := map[string]bool{}
	for _, s := range strings.Split(*keepAllFlag, ",") {
		if s != "" {
			keepAll[s] = true
		}
	}
	ev := loadEvals(*evals)

	type doc struct {
		src   uint8
		line  int32
		exact [32]byte
		pre64 uint64
		has64 bool
		sig   [NP]uint32
	}
	var names []string
	var docs []doc
	var mu sync.Mutex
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
			nw := 20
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
						ws := words(r.Text)
						h := hs(ws)
						d := doc{
							src:   uint8(si),
							line:  int32(base + i),
							exact: sha256.Sum256([]byte(strings.Join(ws, " "))),
							has64: len(h) >= 64,
						}
						if d.has64 {
							d.pre64 = ng(h, 0, 64)
						}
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
							if _, ok := ev[ng(h, j, 13)]; ok {
								mu.Lock()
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
			}
			if err != nil {
				break
			}
		}
		fh.Close()
		fmt.Println("loaded", name, n, "docs")
	}

	N := len(docs)
	dropExact := make([]bool, N)
	dropMH := make([]bool, N)
	seenExact := make(map[[32]byte]bool, N)
	seenPre := make(map[uint64]bool, N)
	for i := range docs {
		d := &docs[i]
		dup := seenExact[d.exact] || (d.has64 && seenPre[d.pre64])
		if dup && !keepAll[names[d.src]] {
			dropExact[i] = true
		}
		seenExact[d.exact] = true
		if d.has64 {
			seenPre[d.pre64] = true
		}
	}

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
							if a < c {
								parent[c] = a
							} else {
								parent[a] = c
							}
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
	for _, m := range cl {
		if len(m) < 2 {
			continue
		}
		best := m[0]
		for _, i := range m[1:] {
			if i < best {
				best = i
			}
		}
		for _, i := range m {
			if i != best && !dropExact[i] && !keepAll[names[docs[i].src]] {
				dropMH[i] = true
			}
		}
	}

	df, err := os.Create(filepath.Join(*out, "drop_lines.tsv"))
	if err != nil {
		panic(err)
	}
	dw := bufio.NewWriter(df)
	type st struct {
		Total, DropExactPrefix, DropMinHash, Kept int
	}
	stats := map[string]*st{}
	for _, n := range names {
		stats[n] = &st{}
	}
	for i := range docs {
		n := names[docs[i].src]
		stats[n].Total++
		if dropExact[i] {
			stats[n].DropExactPrefix++
			fmt.Fprintf(dw, "%s\t%d\n", n, docs[i].line)
		} else if dropMH[i] {
			stats[n].DropMinHash++
			fmt.Fprintf(dw, "%s\t%d\n", n, docs[i].line)
		} else {
			stats[n].Kept++
		}
	}
	dw.Flush()
	df.Close()

	res := map[string]any{"sources": stats, "eval13_docs_by_source": evDocs, "total_docs": N}
	jb, _ := json.MarshalIndent(res, "", " ")
	os.WriteFile(filepath.Join(*out, "cross_dedup.json"), jb, 0o644)
	fmt.Println(string(jb))
}
