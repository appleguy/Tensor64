package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"math/rand"
	"os"
	"sort"
	"strings"
	"time"
	"unicode"
)

const numPerm = 128

// words lowercases and splits on non-letter/digit boundaries.
func words(text string) []string {
	return strings.FieldsFunc(strings.ToLower(text), func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) })
}

func mix64(x uint64) uint64 {
	x ^= x >> 33
	x *= 0xff51afd7ed558ccd
	x ^= x >> 33
	x *= 0xc4ceb9fe1a85ec53
	x ^= x >> 33
	return x
}

func fnv64(s string) uint64 {
	h := uint64(14695981039346656037)
	for i := 0; i < len(s); i++ {
		h = (h ^ uint64(s[i])) * 1099511628211
	}
	return h
}

// shingles returns hashes of all 5-word shingles (one shingle for docs shorter than 5 words).
func shingles(ws []string, k int) []uint64 {
	if len(ws) == 0 {
		return nil
	}
	wh := make([]uint64, len(ws))
	for i, w := range ws {
		wh[i] = fnv64(w)
	}
	n := len(ws) - k + 1
	if n < 1 {
		n, k = 1, len(ws)
	}
	out := make([]uint64, n)
	for i := 0; i < n; i++ {
		var h uint64
		for j := 0; j < k; j++ {
			h = (h ^ wh[i+j]) * 0x9E3779B97F4A7C15
			h ^= h >> 29
		}
		out[i] = mix64(h)
	}
	return out
}

// minhash: permutation k of shingle hash h is h1 + k*h2 (double hashing); the signature keeps
// the top 32 bits of each minimum.
func minhash(sh []uint64, sig []uint32) {
	var mins [numPerm]uint64
	for i := range mins {
		mins[i] = ^uint64(0)
	}
	for _, h := range sh {
		h1, h2 := h, mix64(h)|1
		v := h1
		for k := 0; k < numPerm; k++ {
			if v < mins[k] {
				mins[k] = v
			}
			v += h2
		}
	}
	for k := range mins {
		sig[k] = uint32(mins[k] >> 32)
	}
}

func bandHash(sig []uint32) uint64 {
	h := uint64(1469598103934665603)
	for _, v := range sig {
		h = (h ^ uint64(v)) * 1099511628211
	}
	return mix64(h)
}

func sigSim(a, b []uint32) float64 {
	n := 0
	for i := range a {
		if a[i] == b[i] {
			n++
		}
	}
	return float64(n) / float64(len(a))
}

type uf []int32

func (u uf) find(x int32) int32 {
	for u[x] != x {
		u[x] = u[u[x]]
		x = u[x]
	}
	return x
}
func (u uf) union(a, b int32) {
	ra, rb := u.find(a), u.find(b)
	if ra != rb {
		u[rb] = ra
	}
}

// candidates runs LSH banding and calls fn for each verified-candidate pair (i<j positions in sigs).
// Pairs within an oversized bucket are limited to each member vs the previous 32 members.
func candidates(sigs [][]uint32, bands, rows int, fn func(i, j int32)) {
	type bk struct {
		h uint64
		i int32
	}
	ks := make([]bk, 0, len(sigs))
	for b := 0; b < bands; b++ {
		ks = ks[:0]
		for i, s := range sigs {
			if s != nil {
				ks = append(ks, bk{bandHash(s[b*rows : (b+1)*rows]), int32(i)})
			}
		}
		sort.Slice(ks, func(x, y int) bool { return ks[x].h < ks[y].h || ks[x].h == ks[y].h && ks[x].i < ks[y].i })
		for s := 0; s < len(ks); {
			e := s + 1
			for e < len(ks) && ks[e].h == ks[s].h {
				e++
			}
			for x := s + 1; x < e; x++ {
				lo := max(s, x-32)
				for y := lo; y < x; y++ {
					fn(ks[y].i, ks[x].i)
				}
			}
			s = e
		}
	}
}

type nearOpts struct {
	bands, rows int
	thr         float64
	workers     int
}

func nearFlags(fs *flag.FlagSet, o *nearOpts) {
	fs.IntVar(&o.bands, "bands", 16, "LSH bands (bands*rows <= 128)")
	fs.IntVar(&o.rows, "rows", 8, "rows per band")
	fs.Float64Var(&o.thr, "threshold", 0.8, "minimum estimated Jaccard to link a candidate pair")
	fs.IntVar(&o.workers, "workers", 0, "worker goroutines (default: all CPUs)")
}

// signAll reads text for every selected doc and computes signatures and lengths.
func signAll(recs []Rec, include func(int) bool, workers int) (sigs [][]uint32, lens []int, secs float64, err error) {
	files, err := groupByFile(recs, include)
	if err != nil {
		return
	}
	sigs, lens = make([][]uint32, len(recs)), make([]int, len(recs))
	t0 := time.Now()
	err = parallelDocs(files, workers, func(i int, text string) {
		ws := words(text)
		lens[i] = len(text)
		if len(ws) == 0 {
			return
		}
		s := make([]uint32, numPerm)
		minhash(shingles(ws, 5), s)
		sigs[i] = s
	})
	secs = time.Since(t0).Seconds()
	return
}

func runNear(args []string) {
	fs := flag.NewFlagSet("near", flag.ExitOnError)
	var o nearOpts
	nearFlags(fs, &o)
	out := fs.String("out", "near.jsonl", "output JSONL (doc_id, dedup_cluster, keep, drop_reason)")
	exact := fs.String("exact", "", "exact.jsonl: skip docs it dropped")
	fs.Parse(args)
	if fs.NArg() == 0 || o.bands*o.rows > numPerm {
		die(fmt.Errorf("usage: dedup near [-bands 16 -rows 8 -threshold 0.8] [-exact exact.jsonl] [-out f] manifest.jsonl..."))
	}
	recs, err := loadManifests(fs.Args())
	die(err)
	skip := map[string]bool{}
	if *exact != "" {
		die(streamJSONL(*exact, func(d *DropRec) {
			if !d.Keep {
				skip[d.DocID] = true
			}
		}))
	}
	sigs, lens, secs, err := signAll(recs, func(i int) bool { return !skip[recs[i].DocID] }, o.workers)
	die(err)
	ndocs := 0
	for _, s := range sigs {
		if s != nil {
			ndocs++
		}
	}
	u := make(uf, len(recs))
	for i := range u {
		u[i] = int32(i)
	}
	var linked, tested int64
	t1 := time.Now()
	candidates(sigs, o.bands, o.rows, func(i, j int32) {
		tested++
		if sigSim(sigs[i], sigs[j]) >= o.thr {
			u.union(i, j)
			linked++
		}
	})
	// keep the longest doc per cluster (ties: lowest index)
	best := map[int32]int32{}
	size := map[int32]int{}
	for i := range recs {
		if sigs[i] == nil {
			continue
		}
		r := u.find(int32(i))
		size[r]++
		if b, ok := best[r]; !ok || lens[i] > lens[b] {
			best[r] = int32(i)
		}
	}
	w, err := newJSONL(*out)
	die(err)
	drops := 0
	for i := range recs {
		if sigs[i] == nil {
			die(w.put(DropRec{DocID: recs[i].DocID, Cluster: "n" + recs[i].DocID[:12], Keep: !skip[recs[i].DocID], Reason: map[bool]string{true: "exact_dup"}[skip[recs[i].DocID]]}))
			continue
		}
		r := u.find(int32(i))
		cl := "n" + recs[best[r]].DocID[:12]
		if best[r] == int32(i) {
			die(w.put(DropRec{DocID: recs[i].DocID, Cluster: cl, Keep: true}))
		} else {
			drops++
			die(w.put(DropRec{DocID: recs[i].DocID, Cluster: cl, Reason: "near_dup"}))
		}
	}
	die(w.close())
	fmt.Printf("near: docs=%d sign_secs=%.1f docs/s=%.0f lsh_secs=%.1f cand_pairs=%d linked=%d near_dropped=%d (%.2f%%) bands=%d rows=%d thr=%.2f\n",
		ndocs, secs, float64(ndocs)/secs, time.Since(t1).Seconds(), tested, linked, drops, 100*float64(drops)/float64(max(ndocs, 1)), o.bands, o.rows, o.thr)
}

func streamJSONL(path string, fn func(*DropRec)) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<16), 1<<24)
	for sc.Scan() {
		var d DropRec
		if err := json.Unmarshal(sc.Bytes(), &d); err != nil {
			return err
		}
		fn(&d)
	}
	return sc.Err()
}

func jaccard(a, b []uint64) float64 {
	i, j, inter := 0, 0, 0
	for i < len(a) && j < len(b) {
		switch {
		case a[i] == b[j]:
			inter++
			i++
			j++
		case a[i] < b[j]:
			i++
		default:
			j++
		}
	}
	u := len(a) + len(b) - inter
	if u == 0 {
		return 1
	}
	return float64(inter) / float64(u)
}

func uniqSorted(v []uint64) []uint64 {
	sort.Slice(v, func(i, j int) bool { return v[i] < v[j] })
	o := v[:0]
	for i, x := range v {
		if i == 0 || x != v[i-1] {
			o = append(o, x)
		}
	}
	return o
}

// runTune measures, on real docs, how each (bands, rows) layout recalls true Jaccard>=0.8 pairs.
// Candidates come from a loose layout (32x4) and are scored with exact shingle-set Jaccard.
func runTune(args []string) {
	fs := flag.NewFlagSet("tune", flag.ExitOnError)
	workers := fs.Int("workers", 0, "workers")
	maxPairs := fs.Int("max-pairs", 20000, "max loose-candidate pairs scored exactly")
	fs.Parse(args)
	recs, err := loadManifests(fs.Args())
	die(err)
	all := func(int) bool { return true }
	sigs, _, secs, err := signAll(recs, all, *workers)
	die(err)
	var loose [][2]int32
	candidates(sigs, 32, 4, func(i, j int32) {
		if sigSim(sigs[i], sigs[j]) >= 0.4 {
			loose = append(loose, [2]int32{i, j})
		}
	})
	rand.New(rand.NewSource(1)).Shuffle(len(loose), func(a, b int) { loose[a], loose[b] = loose[b], loose[a] })
	nloose := len(loose)
	if len(loose) > *maxPairs {
		loose = loose[:*maxPairs]
	}
	need := map[int32][]uint64{}
	for _, p := range loose {
		need[p[0]], need[p[1]] = nil, nil
	}
	files, err := groupByFile(recs, func(i int) bool { _, ok := need[int32(i)]; return ok })
	die(err)
	for _, fd := range files {
		die(scanText(fd.path, func(r int) bool { _, ok := fd.rows[r]; return ok }, func(r int, t string) {
			need[int32(fd.rows[r])] = uniqSorted(shingles(words(t), 5))
		}))
	}
	trueJ := make([]float64, len(loose))
	pos := 0
	for k, p := range loose {
		trueJ[k] = jaccard(need[p[0]], need[p[1]])
		if trueJ[k] >= 0.8 {
			pos++
		}
	}
	fmt.Printf("tune: docs=%d sign_secs=%.1f loose_pairs=%d scored=%d true_J>=0.8=%d\n", len(recs), secs, nloose, len(loose), pos)
	fmt.Println("bands rows  recall(J>=.8)  cand_pairs(J<.6)  s-curve@.7 @.8 @.9")
	idx := map[[2]int32]int{}
	for k, p := range loose {
		idx[p] = k
	}
	for _, br := range [][2]int{{4, 32}, {8, 16}, {9, 13}, {10, 12}, {16, 8}, {20, 6}, {25, 5}, {32, 4}} {
		b, r := br[0], br[1]
		hit := make([]bool, len(loose))
		for k, p := range loose {
			for x := 0; x < b; x++ {
				if bandHash(sigs[p[0]][x*r:(x+1)*r]) == bandHash(sigs[p[1]][x*r:(x+1)*r]) {
					hit[k] = true
					break
				}
			}
		}
		tp, fp := 0, 0
		for k := range loose {
			if hit[k] && trueJ[k] >= 0.8 {
				tp++
			}
			if hit[k] && trueJ[k] < 0.6 {
				fp++
			}
		}
		s := func(j float64) float64 { return 1 - pow(1-pow(j, r), b) }
		fmt.Printf("%5d %4d  %5d/%d=%.3f  %8d  %.3f %.3f %.3f\n", b, r, tp, pos, float64(tp)/float64(max(pos, 1)), fp, s(.7), s(.8), s(.9))
	}
}

func pow(x float64, n int) float64 {
	r := 1.0
	for i := 0; i < n; i++ {
		r *= x
	}
	return r
}
