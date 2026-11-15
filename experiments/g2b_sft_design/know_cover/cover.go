// cover.go: per-item coverage of answer facts in a text corpus.
//
//	go run cover.go -items heldout200.jsonl,train200.jsonl -out out.json \
//	   (-bin TRAIN.utf8.bin -index TRAIN.jsonl | -chat chat1m_records.jsonl)
//
// An item's "key words" are answer content words absent from the question;
// "anchors" are question content words/bigrams. Coverage = number of docs where
// a window of W tokens holds an anchor plus (uni) >= half of the key words or
// (ng) a key 2/3-gram of the answer. Words with doc freq > dfcap are dropped.
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
	"sync"
)

var stop = map[string]bool{}

func init() {
	for _, w := range strings.Fields(`a an the and or but if then else of to in on at by for with from as is are was were be been being
	it its this that these those he she they we you i me my our your his her their them us do does did done has have had having not no
	nor so than too very can could will would shall should may might must also just about into over under up down out off again
	what which who whom whose when where why how all any both each few more most other some such only own same there here
	one s t d ll m o re ve y am s`) {
		stop[w] = true
	}
}

const W = 40

func fnv(s string) uint64 {
	h := uint64(14695981039346656037)
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= 1099511628211
	}
	return h
}
func mix(h uint64, g uint64) uint64 {
	return (h ^ (g + 0x9e3779b97f4a7c15 + (h << 6) + (h >> 2))) * 0xff51afd7ed558ccd
}

func stem(w string) string {
	if len(w) > 3 && w[len(w)-1] == 's' && w[len(w)-2] != 's' {
		return w[:len(w)-1]
	}
	return w
}

// tokenize lowercases ASCII alnum runs; every other byte separates words.
func tokenize(b []byte, dst []string) []string {
	dst = dst[:0]
	st := -1
	for i := 0; i <= len(b); i++ {
		var c byte
		if i < len(b) {
			c = b[i]
		}
		if c >= 'A' && c <= 'Z' {
			c += 32
		}
		if (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') {
			if st < 0 {
				st = i
			}
		} else if st >= 0 {
			w := strings.ToLower(string(b[st:i]))
			dst = append(dst, stem(w))
			st = -1
		}
	}
	return dst
}

type Item struct {
	ID, Set, Src       string
	keyU, anchU, anchX []uint64
	keyUW              []string
	keyN, anchN        []uint64
	NKeyU, NKeyN       int
}

type ref struct {
	item int32
	role uint8
}

const (
	rKeyU = iota + 1
	rAnchU
	rKeyN
	rAnchN
	rAnchX
)

func uniq(xs []string) []string {
	seen := map[string]bool{}
	var o []string
	for _, x := range xs {
		if !seen[x] {
			seen[x] = true
			o = append(o, x)
		}
	}
	return o
}

func ngHash(h []uint64, i, n int) uint64 {
	x := uint64(n)
	for k := 0; k < n; k++ {
		x = mix(x, h[i+k])
	}
	return x
}

func buildItem(id, set, src, q, a string) *Item {
	qt := tokenize([]byte(q), nil)
	at := tokenize([]byte(a), nil)
	qs := map[string]bool{}
	for _, w := range qt {
		qs[w] = true
	}
	it := &Item{ID: id, Set: set, Src: src}
	for _, w := range uniq(at) {
		if !stop[w] && !qs[w] {
			it.keyUW = append(it.keyUW, w)
			it.keyU = append(it.keyU, fnv(w))
		}
	}
	for _, w := range uniq(qt) {
		if !stop[w] {
			it.anchU = append(it.anchU, fnv(w))
		}
	}
	hs := func(ts []string) []uint64 {
		o := make([]uint64, len(ts))
		for i, t := range ts {
			o[i] = fnv(t)
		}
		return o
	}
	ah, qh := hs(at), hs(qt)
	for n := 2; n <= 3; n++ {
		for i := 0; i+n <= len(at); i++ {
			if stop[at[i]] || stop[at[i+n-1]] {
				continue
			}
			novel := true
			for k := 0; k < n; k++ {
				if qs[at[i+k]] && !stop[at[i+k]] {
					novel = false
				}
			}
			if novel {
				it.keyN = append(it.keyN, ngHash(ah, i, n))
			}
		}
	}
	for i := 0; i+2 <= len(qt); i++ {
		if !stop[qt[i]] && !stop[qt[i+1]] {
			it.anchN = append(it.anchN, ngHash(qh, i, 2))
		}
	}
	it.NKeyN = len(it.keyN)
	return it
}

type Doc struct{ b []byte }

type Res struct {
	CovUni, CovNg, CovKey, CovNull int
	First                          []int
}

type hits struct{ keyU, anchU, keyN, anchN, anchX [][2]int } // (pos, idx)

func main() {
	itemsF := flag.String("items", "", "comma list of item jsonl")
	out := flag.String("out", "", "out json")
	bin := flag.String("bin", "", "TRAIN.utf8.bin")
	idx := flag.String("index", "", "TRAIN.jsonl index")
	chat := flag.String("chat", "", "chat records jsonl")
	needfrac := flag.Float64("needfrac", 0.5, "fraction of key words required in window")
	dfcap := flag.Float64("dfcap", 0.2, "drop words in more than this fraction of docs")
	flag.Parse()

	var items []*Item
	for _, f := range strings.Split(*itemsF, ",") {
		set := strings.TrimSuffix(f[strings.LastIndex(f, "/")+1:], ".jsonl")
		fh, _ := os.Open(f)
		sc := bufio.NewScanner(fh)
		sc.Buffer(make([]byte, 1<<20), 1<<24)
		for sc.Scan() {
			var r struct{ ID, Question, Answer, Src string }
			json.Unmarshal(sc.Bytes(), &r)
			items = append(items, buildItem(r.ID, set, r.Src, r.Question, r.Answer))
		}
		fh.Close()
	}
	for i, it := range items {
		o := items[(i+97)%len(items)]
		own := map[uint64]bool{}
		for _, h := range it.anchU {
			own[h] = true
		}
		for _, h := range o.anchU {
			if !own[h] {
				it.anchX = append(it.anchX, h)
			}
		}
	}
	uniMap := map[uint64][]ref{}
	ngMap := map[uint64][]ref{}
	for i, it := range items {
		for _, h := range it.keyU {
			uniMap[h] = append(uniMap[h], ref{int32(i), rKeyU})
		}
		for _, h := range it.anchU {
			uniMap[h] = append(uniMap[h], ref{int32(i), rAnchU})
		}
		for _, h := range it.anchX {
			uniMap[h] = append(uniMap[h], ref{int32(i), rAnchX})
		}
		for _, h := range it.keyN {
			ngMap[h] = append(ngMap[h], ref{int32(i), rKeyN})
		}
		for _, h := range it.anchN {
			ngMap[h] = append(ngMap[h], ref{int32(i), rAnchN})
		}
	}

	// document source
	var docs func(emit func(w, n int, b []byte))
	var ndocs int
	if *bin != "" {
		type ent struct{ off, ln int64 }
		var ents []ent
		fh, _ := os.Open(*idx)
		sc := bufio.NewScanner(fh)
		sc.Buffer(make([]byte, 1<<20), 1<<26)
		for sc.Scan() {
			var r struct {
				O struct{ Offset, Length int64 } `json:"original_utf8"`
			}
			json.Unmarshal(sc.Bytes(), &r)
			ents = append(ents, ent{r.O.Offset, r.O.Length})
		}
		fh.Close()
		ndocs = len(ents)
		bf, _ := os.Open(*bin)
		docs = func(emit func(w, n int, b []byte)) {
			// parallel by chunk of docs handled by caller via emit from many goroutines
			var wg sync.WaitGroup
			nw := 20
			per := (len(ents) + nw - 1) / nw
			for w := 0; w < nw; w++ {
				lo, hi := w*per, min((w+1)*per, len(ents))
				wg.Add(1)
				go func(w, lo, hi int) {
					defer wg.Done()
					buf := make([]byte, 0, 1<<20)
					for n := lo; n < hi; n++ {
						e := ents[n]
						if int(e.ln) > cap(buf) {
							buf = make([]byte, e.ln)
						}
						b := buf[:e.ln]
						bf.ReadAt(b, e.off)
						emit(w, n, b)
					}
				}(w, lo, hi)
			}
			wg.Wait()
		}
	} else {
		var recs [][]byte
		fh, _ := os.Open(*chat)
		sc := bufio.NewScanner(fh)
		sc.Buffer(make([]byte, 1<<20), 1<<26)
		for sc.Scan() {
			var r struct{ Turns [][]string }
			json.Unmarshal(sc.Bytes(), &r)
			var sb strings.Builder
			for _, t := range r.Turns {
				sb.WriteString(t[1])
				sb.WriteString(" \n ")
			}
			recs = append(recs, []byte(sb.String()))
		}
		ndocs = len(recs)
		docs = func(emit func(w, n int, b []byte)) {
			for n, b := range recs {
				emit(0, n, b)
			}
		}
	}

	// pass 1: doc frequency of unigram words in uniMap
	df := map[uint64]int{}
	type st1 struct {
		m    map[uint64]int
		toks []string
		seen map[uint64]bool
	}
	s1 := make([]*st1, 32)
	for i := range s1 {
		s1[i] = &st1{m: map[uint64]int{}, seen: map[uint64]bool{}}
	}
	docs(func(w, n int, b []byte) {
		s := s1[w]
		s.toks = tokenize(b, s.toks)
		clear(s.seen)
		for _, t := range s.toks {
			h := fnv(t)
			if _, ok := uniMap[h]; ok && !s.seen[h] {
				s.seen[h] = true
				s.m[h]++
			}
		}
	})
	for _, s := range s1 {
		for h, c := range s.m {
			df[h] += c
		}
	}
	cut := int(*dfcap * float64(ndocs))
	common := map[uint64]bool{}
	for h, c := range df {
		if c > cut {
			common[h] = true
		}
	}

	// pass 2
	type st2 struct {
		res  []Res
		toks []string
		hs   []uint64
		hit  []hits
		tch  []int
	}
	allSt := make([]*st2, 32)
	for i := range allSt {
		allSt[i] = &st2{res: make([]Res, len(items)), hit: make([]hits, len(items))}
	}
	need := make([]int, len(items))
	nKeyEff := make([]int, len(items))
	for i, it := range items {
		c := 0
		for _, h := range it.keyU {
			if !common[h] {
				c++
			}
		}
		nKeyEff[i] = c
		need[i] = int(math.Ceil(*needfrac * float64(c)))
	}
	docs(func(w, n int, b []byte) {
		s := allSt[w]
		s.toks = tokenize(b, s.toks)
		s.hs = s.hs[:0]
		for _, t := range s.toks {
			s.hs = append(s.hs, fnv(t))
		}
		s.tch = s.tch[:0]
		add := func(item int32, role uint8, pos, idx int) {
			h := &s.hit[item]
			if len(h.keyU)+len(h.anchU)+len(h.keyN)+len(h.anchN)+len(h.anchX) == 0 {
				s.tch = append(s.tch, int(item))
			}
			switch role {
			case rKeyU:
				h.keyU = append(h.keyU, [2]int{pos, idx})
			case rAnchU:
				h.anchU = append(h.anchU, [2]int{pos, idx})
			case rKeyN:
				h.keyN = append(h.keyN, [2]int{pos, idx})
			case rAnchN:
				h.anchN = append(h.anchN, [2]int{pos, idx})
			case rAnchX:
				h.anchX = append(h.anchX, [2]int{pos, idx})
			}
		}
		for i, h := range s.hs {
			if rs, ok := uniMap[h]; ok && !common[h] {
				for _, r := range rs {
					add(r.item, r.role, i, int(h&0xffff))
				}
			}
			for n := 2; n <= 3 && i+n <= len(s.hs); n++ {
				if rs, ok := ngMap[ngHash(s.hs, i, n)]; ok {
					for _, r := range rs {
						add(r.item, r.role, i, 0)
					}
				}
			}
		}
		for _, ii := range s.tch {
			h := &s.hit[ii]
			r := &s.res[ii]
			if need[ii] > 0 {
				nx := h.anchX
				if len(nx) > 300 {
					nx = nx[:300]
				}
				for _, a := range nx {
					d := map[int]bool{}
					for _, k := range h.keyU {
						if k[0] >= a[0]-W && k[0] <= a[0]+W {
							d[k[1]] = true
						}
					}
					if len(d) >= need[ii] {
						r.CovNull++
						break
					}
				}
			}
			anch := append(append([][2]int{}, h.anchU...), h.anchN...)
			if len(anch) > 300 {
				anch = anch[:300]
			}
			if len(anch) > 0 {
				// key-in-doc (no anchor) uses distinct key words overall
				if need[ii] > 0 {
					d := map[int]bool{}
					for _, k := range h.keyU {
						d[k[1]] = true
					}
					if len(d) >= need[ii] {
						r.CovKey++
					}
				}
				okU, okN := false, false
				for _, a := range anch {
					if need[ii] > 0 && !okU {
						d := map[int]bool{}
						for _, k := range h.keyU {
							if k[0] >= a[0]-W && k[0] <= a[0]+W {
								d[k[1]] = true
							}
						}
						if len(d) >= need[ii] {
							okU = true
						}
					}
					if !okN {
						for _, k := range h.keyN {
							if k[0] >= a[0]-W && k[0] <= a[0]+W {
								okN = true
								break
							}
						}
					}
					if okU && okN {
						break
					}
				}
				if okU {
					r.CovUni++
				}
				if okN {
					r.CovNg++
				}
				if (okU || okN) && len(r.First) < 3 {
					r.First = append(r.First, n)
				}
			}
			*h = hits{h.keyU[:0], h.anchU[:0], h.keyN[:0], h.anchN[:0], h.anchX[:0]}
		}
	})
	type Out struct {
		ID, Set, Src           string
		NKeyU, NKeyEff, Need   int
		NKeyN                  int
		KeyWords               []string
		KeyDF                  []int
		CovUni, CovNg, CovNull int
		CovKeyDoc              int
		First                  []int
	}
	outs := make([]Out, len(items))
	for i, it := range items {
		o := Out{ID: it.ID, Set: it.Set, Src: it.Src, NKeyU: len(it.keyU), NKeyEff: nKeyEff[i], Need: need[i], NKeyN: it.NKeyN, KeyWords: it.keyUW}
		for _, h := range it.keyU {
			o.KeyDF = append(o.KeyDF, df[h])
		}
		for _, s := range allSt {
			o.CovUni += s.res[i].CovUni
			o.CovNg += s.res[i].CovNg
			o.CovNull += s.res[i].CovNull
			o.CovKeyDoc += s.res[i].CovKey
			o.First = append(o.First, s.res[i].First...)
		}
		sort.Ints(o.First)
		if len(o.First) > 3 {
			o.First = o.First[:3]
		}
		outs[i] = o
	}
	b, _ := json.MarshalIndent(map[string]any{"ndocs": ndocs, "dfcap_docs": cut, "window": W, "items": outs}, "", " ")
	os.WriteFile(*out, b, 0o644)
	fmt.Println("docs", ndocs, "items", len(items), "ok", math.Round(1))
}
