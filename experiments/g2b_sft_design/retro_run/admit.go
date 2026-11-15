// admit.go: retro admission pass (b-913l.8). English filter, exact + near-duplicate removal, decontamination vs eval items
// (cover.go key/anchor window logic + 8-word shingle overlap), N64 tagging. CPU only.
//
//	go run admit.go -out DIR -gamefaqs normalized.jsonl -screened 'DIR/screened/*.jsonl' -evals a.jsonl,b.jsonl,...
//
// Writes DIR/admitted.jsonl {id,group,n64,text}, DIR/dropped_decontam.jsonl, DIR/admission_receipt.json.
package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
)

const W = 40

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

func fnv(s string) uint64 {
	h := uint64(14695981039346656037)
	for i := 0; i < len(s); i++ {
		h ^= uint64(s[i])
		h *= 1099511628211
	}
	return h
}
func mix(h, g uint64) uint64 {
	return (h ^ (g + 0x9e3779b97f4a7c15 + (h << 6) + (h >> 2))) * 0xff51afd7ed558ccd
}
func stem(w string) string {
	if len(w) > 3 && w[len(w)-1] == 's' && w[len(w)-2] != 's' {
		return w[:len(w)-1]
	}
	return w
}
func tokenize(b []byte) []string {
	var dst []string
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
			dst = append(dst, stem(strings.ToLower(string(b[st:i]))))
			st = -1
		}
	}
	return dst
}
func hashes(ts []string) []uint64 {
	o := make([]uint64, len(ts))
	for i, t := range ts {
		o[i] = fnv(t)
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

type Item struct {
	ID            string
	keyU, anchU   []uint64
	keyN, anchN   []uint64
	nKeyEff, need int
}

func buildItem(id, q, a string) *Item {
	qt, at := tokenize([]byte(q)), tokenize([]byte(a))
	qs := map[string]bool{}
	for _, w := range qt {
		qs[w] = true
	}
	it := &Item{ID: id}
	for _, w := range uniq(at) {
		if !stop[w] && !qs[w] {
			it.keyU = append(it.keyU, fnv(w))
		}
	}
	for _, w := range uniq(qt) {
		if !stop[w] {
			it.anchU = append(it.anchU, fnv(w))
		}
	}
	ah, qh := hashes(at), hashes(qt)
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
	return it
}

type Rec struct {
	ID, Group, Text string
	N64             bool
	hs              []uint64
	sig             [24]uint64
}

var n64Re = regexp.MustCompile(`(?i)\bn64\b|nintendo 64|nintendo64|ultra ?64|mario 64|ocarina of time|majora|goldeneye|banjo[- ]kazooie|banjo[- ]tooie|diddy kong racing|mario kart 64|perfect dark|star fox 64|lylat|smash bros|pilotwings 64|wave race 64|conker|rdram|vr4300|rcp\b|rdp\b`)
var n64Path = regexp.MustCompile(`(?i)n64|nintendo[ _]64|ultra ?64|mario 64|ocarina|majora|goldeneye|kazooie|tooie|diddy kong|mario kart 64|perfect dark|star fox 64|smash bros|pilotwings 64|wave race 64|conker`)

var enStop = map[string]bool{}

func init() {
	for _, w := range strings.Fields("the and of to a in is that it you for on with as are this be or at by from your have not can will if but they an all there when use up one so out what do get") {
		enStop[w] = true
	}
}

func isEnglish(t string) bool {
	var letters, ascii, nonsp int
	for _, r := range t {
		if r == ' ' || r == '\n' || r == '\t' {
			continue
		}
		nonsp++
		if r < 128 {
			ascii++
			if (r|32) >= 'a' && (r|32) <= 'z' {
				letters++
			}
		}
	}
	if nonsp < 200 || float64(ascii)/float64(nonsp) < 0.97 || float64(letters)/float64(nonsp) < 0.60 {
		return false
	}
	ws := strings.Fields(strings.ToLower(t))
	if len(ws) < 40 {
		return false
	}
	c := 0
	for _, w := range ws {
		w = strings.Trim(w, ".,;:!?\"'()[]")
		if enStop[w] {
			c++
		}
	}
	return float64(c)/float64(len(ws)) >= 0.12
}

// keyNeed is the number of distinct key words that must sit near an anchor for the keywords+anchor drop. An item with fewer than
// minKeys non-common key words never fires that rule (one generic word beside an anchor dropped ~28% of general web docs with no
// 8-gram overlap in the 2026-11-15 audit); it is still caught by shingle8 and by a key n-gram run.
func keyNeed(c, minKeys int) int {
	if c < minKeys {
		return 0
	}
	return max(minKeys, int(math.Ceil(0.5*float64(c))))
}

// distinctIn counts distinct words (by hash) at the positions that fall in [lo, hi].
func distinctIn(hs []uint64, pos []int, lo, hi int) int {
	d := map[uint64]bool{}
	for _, k := range pos {
		if k >= lo && k <= hi {
			d[hs[k]] = true
		}
	}
	return len(d)
}

func main() {
	out := flag.String("out", "", "out dir")
	gf := flag.String("gamefaqs", "", "gamefaqs normalized.jsonl")
	scr := flag.String("screened", "", "glob of screened jsonl")
	evals := flag.String("evals", "", "comma list of eval jsonl")
	dfcap := flag.Float64("dfcap", 0.2, "")
	minKeys := flag.Int("minkeys", 3, "min distinct key words for keywords+anchor (1 = pre-audit behaviour)")
	minKN := flag.Int("minkn", 2, "min distinct key n-gram starts near an anchor for keyngram+anchor (1 = pre-audit behaviour)")
	flag.Parse()
	os.MkdirAll(*out, 0o755)
	rc := map[string]any{}

	// eval items
	var items []*Item
	shingles := map[uint64]bool{}
	addShingles := func(s string) {
		h := hashes(tokenize([]byte(s)))
		for i := 0; i+8 <= len(h); i++ {
			shingles[ngHash(h, i, 8)] = true
		}
	}
	var evalHashes []string
	for _, f := range strings.Split(*evals, ",") {
		b, err := os.ReadFile(f)
		if err != nil {
			panic(err)
		}
		s := sha256.Sum256(b)
		evalHashes = append(evalHashes, filepath.Base(f)+":"+hex.EncodeToString(s[:]))
		n := 0
		for _, line := range strings.Split(string(b), "\n") {
			if strings.TrimSpace(line) == "" {
				continue
			}
			var m map[string]any
			json.Unmarshal([]byte(line), &m)
			str := func(k string) string { v, _ := m[k].(string); return v }
			q := str("question")
			if q == "" {
				q = str("prompt")
			}
			var ans []string
			for _, k := range []string{"answer", "neutral_reference", "ultra_reference", "source_passage"} {
				if v := str(k); v != "" {
					ans = append(ans, v)
				}
			}
			addShingles(q)
			for _, a := range ans {
				addShingles(a)
				items = append(items, buildItem(fmt.Sprintf("%s#%d", filepath.Base(f), n), q, a))
			}
			n++
		}
		rc["eval_items_"+filepath.Base(f)] = n
	}
	rc["eval_files_sha256"] = evalHashes
	rc["eval_key_units"] = len(items)

	// load records
	var recs []*Rec
	load := func(path, group string) {
		fh, err := os.Open(path)
		if err != nil {
			panic(err)
		}
		defer fh.Close()
		br := bufio.NewReaderSize(fh, 1<<22)
		ln := 0
		for {
			line, err := br.ReadBytes('\n')
			if len(line) > 1 {
				var r struct {
					ID   string
					Text string
					Meta map[string]any
				}
				json.Unmarshal(line, &r)
				id := r.ID
				if id == "" {
					id = fmt.Sprintf("%s:%d", filepath.Base(path), ln)
				}
				p, _ := r.Meta["source_path"].(string)
				rec := &Rec{ID: id, Group: group, Text: r.Text}
				rec.N64 = p != "" && n64Path.MatchString(p) || (group == "ia" && filepath.Base(path) == "Nintendo_Ultra64_Programming_Manual.jsonl")
				recs = append(recs, rec)
				ln++
			}
			if err == io.EOF {
				break
			}
			if err != nil {
				panic(err)
			}
		}
	}
	load(*gf, "gamefaqs")
	files, _ := filepath.Glob(*scr)
	sort.Strings(files)
	for _, f := range files {
		load(f, "ia")
	}
	rc["input_passages"] = len(recs)
	inChars := 0
	for _, r := range recs {
		inChars += len(r.Text)
	}
	rc["input_chars"] = inChars

	// English filter
	kept := recs[:0:0]
	var wg sync.WaitGroup
	ok := make([]bool, len(recs))
	par := func(n int, f func(lo, hi int)) {
		const nw = 22
		per := (n + nw - 1) / nw
		for w := 0; w < nw; w++ {
			lo, hi := w*per, min((w+1)*per, n)
			if lo >= hi {
				continue
			}
			wg.Add(1)
			go func() { defer wg.Done(); f(lo, hi) }()
		}
		wg.Wait()
	}
	par(len(recs), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			ok[i] = isEnglish(recs[i].Text)
		}
	})
	for i, r := range recs {
		if ok[i] {
			kept = append(kept, r)
		}
	}
	rc["after_english"] = len(kept)
	recs = kept

	// exact dedup
	seen := map[[32]byte]bool{}
	kept = recs[:0:0]
	for _, r := range recs {
		k := sha256.Sum256([]byte(strings.Join(strings.Fields(strings.ToLower(r.Text)), " ")))
		if !seen[k] {
			seen[k] = true
			kept = append(kept, r)
		}
	}
	rc["after_exact_dedup"] = len(kept)
	recs = kept

	// near dedup: 24-perm minhash over 5-word shingles, 6 bands x 4, verify sig agreement >= 0.8
	par(len(recs), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			r := recs[i]
			h := hashes(tokenize([]byte(r.Text)))
			r.hs = nil
			for k := range r.sig {
				r.sig[k] = math.MaxUint64
			}
			for j := 0; j+5 <= len(h); j++ {
				base := ngHash(h, j, 5)
				for k := range r.sig {
					v := (base ^ (uint64(k+1) * 0x9e3779b97f4a7c15)) * (0xff51afd7ed558ccd + uint64(k)*2)
					v ^= v >> 29
					if v < r.sig[k] {
						r.sig[k] = v
					}
				}
			}
		}
	})
	buckets := map[[2]uint64]int{}
	kept = recs[:0:0]
	nd := 0
	for _, r := range recs {
		dup := false
		var keys [6][2]uint64
		for b := 0; b < 6; b++ {
			x := uint64(b)
			for k := 0; k < 4; k++ {
				x = mix(x, r.sig[b*4+k])
			}
			keys[b] = [2]uint64{uint64(b), x}
			if j, hit := buckets[keys[b]]; hit {
				agree := 0
				for k := range r.sig {
					if r.sig[k] == kept[j].sig[k] {
						agree++
					}
				}
				if agree >= 19 {
					dup = true
					break
				}
			}
		}
		if dup {
			nd++
			continue
		}
		kept = append(kept, r)
		for b := 0; b < 6; b++ {
			if _, hit := buckets[keys[b]]; !hit {
				buckets[keys[b]] = len(kept) - 1
			}
		}
	}
	rc["near_dup_removed"] = nd
	rc["after_near_dedup"] = len(kept)
	recs = kept

	// decontam pass 1: DF of item unigram words
	uni := map[uint64]bool{}
	for _, it := range items {
		for _, h := range it.keyU {
			uni[h] = true
		}
		for _, h := range it.anchU {
			uni[h] = true
		}
	}
	var mu sync.Mutex
	df := map[uint64]int{}
	par(len(recs), func(lo, hi int) {
		loc := map[uint64]int{}
		for i := lo; i < hi; i++ {
			s := map[uint64]bool{}
			for _, h := range hashes(tokenize([]byte(recs[i].Text))) {
				if uni[h] && !s[h] {
					s[h] = true
					loc[h]++
				}
			}
		}
		mu.Lock()
		for h, c := range loc {
			df[h] += c
		}
		mu.Unlock()
	})
	cut := int(*dfcap * float64(len(recs)))
	common := map[uint64]bool{}
	for h, c := range df {
		if c > cut {
			common[h] = true
		}
	}
	type ref struct {
		item int32
		role uint8
	}
	uniMap, ngMap := map[uint64][]ref{}, map[uint64][]ref{}
	for i, it := range items {
		c := 0
		for _, h := range it.keyU {
			if !common[h] {
				c++
				uniMap[h] = append(uniMap[h], ref{int32(i), 1})
			}
		}
		it.nKeyEff = c
		it.need = keyNeed(c, *minKeys)
		for _, h := range it.anchU {
			if !common[h] {
				uniMap[h] = append(uniMap[h], ref{int32(i), 2})
			}
		}
		for _, h := range it.keyN {
			ngMap[h] = append(ngMap[h], ref{int32(i), 3})
		}
		for _, h := range it.anchN {
			ngMap[h] = append(ngMap[h], ref{int32(i), 4})
		}
	}
	reason := make([]string, len(recs))
	par(len(recs), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			hs := hashes(tokenize([]byte(recs[i].Text)))
			for j := 0; j+8 <= len(hs); j++ {
				if shingles[ngHash(hs, j, 8)] {
					reason[i] = "shingle8"
					break
				}
			}
			if reason[i] != "" {
				continue
			}
			type pos struct{ ks, as, kn []int }
			hit := map[int32]*pos{}
			get := func(it int32) *pos {
				p := hit[it]
				if p == nil {
					p = &pos{}
					hit[it] = p
				}
				return p
			}
			for j, h := range hs {
				for _, r := range uniMap[h] {
					if r.role == 1 {
						p := get(r.item)
						p.ks = append(p.ks, j)
					} else {
						p := get(r.item)
						p.as = append(p.as, j)
					}
				}
				for n := 2; n <= 3 && j+n <= len(hs); n++ {
					for _, r := range ngMap[ngHash(hs, j, n)] {
						p := get(r.item)
						if r.role == 3 {
							p.kn = append(p.kn, j)
						} else if n == 2 {
							p.as = append(p.as, j)
						}
					}
				}
			}
			for it, p := range hit {
				if len(p.as) == 0 {
					continue
				}
				for _, a := range p.as {
					if distinctIn(hs, p.kn, a-W, a+W) >= *minKN {
						reason[i] = "keyngram+anchor:" + items[it].ID
					}
					if reason[i] == "" && items[it].need > 0 {
						if distinctIn(hs, p.ks, a-W, a+W) >= items[it].need {
							reason[i] = "keywords+anchor:" + items[it].ID
						}
					}
					if reason[i] != "" {
						break
					}
				}
				if reason[i] != "" {
					break
				}
			}
		}
	})

	fa, _ := os.Create(filepath.Join(*out, "admitted.jsonl"))
	fd, _ := os.Create(filepath.Join(*out, "dropped_decontam.jsonl"))
	wa, wd := bufio.NewWriterSize(fa, 1<<22), bufio.NewWriter(fd)
	nDrop, nShingle, nKey := 0, 0, 0
	dropBy := map[string]int{}
	cnt := map[string]int{}
	chars := map[string]int{}
	for i, r := range recs {
		if reason[i] != "" {
			nDrop++
			if strings.HasPrefix(reason[i], "shingle8") {
				nShingle++
			} else {
				nKey++
			}
			dropBy[r.Group+"/n64="+fmt.Sprint(r.N64)]++
			b, _ := json.Marshal(map[string]any{"id": r.ID, "reason": reason[i], "n64": r.N64})
			wd.Write(b)
			wd.WriteByte('\n')
			continue
		}
		n64 := r.N64 || len(n64Re.FindAllStringIndex(r.Text, 3)) >= 2
		r.N64 = n64
		b, _ := json.Marshal(map[string]any{"id": r.ID, "group": r.Group, "n64": n64, "text": r.Text})
		wa.Write(b)
		wa.WriteByte('\n')
		k := fmt.Sprintf("%s/n64=%v", r.Group, n64)
		cnt[k]++
		chars[k] += len(r.Text)
	}
	wa.Flush()
	wd.Flush()
	fa.Close()
	fd.Close()
	rc["decontam_dropped"] = nDrop
	rc["decontam_dropped_shingle8"] = nShingle
	rc["decontam_dropped_keyanchor"] = nKey
	rc["decontam_dropped_by_class"] = dropBy
	rc["admitted_passages_by_class"] = cnt
	rc["admitted_chars_by_class"] = chars
	rc["common_word_df_cut"] = cut
	for _, f := range []string{"admitted.jsonl", "dropped_decontam.jsonl"} {
		b, _ := os.ReadFile(filepath.Join(*out, f))
		s := sha256.Sum256(b)
		rc["sha256_"+f] = hex.EncodeToString(s[:])
	}
	jb, _ := json.MarshalIndent(rc, "", " ")
	os.WriteFile(filepath.Join(*out, "admission_receipt.json"), jb, 0o644)
	fmt.Println(string(jb))
}
