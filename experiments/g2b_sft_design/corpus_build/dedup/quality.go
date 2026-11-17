package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

// Thresholds: a rule fires when its feature value exceeds (or, for floors, falls below) the limit.
type Thresholds struct {
	MinWords    int     // length floor
	MaxSymbol   float64 // non-alnum, non-basic-punct share of non-space runes
	MaxDigit    float64 // digit share of non-space runes
	MaxRepLine  float64 // share of line chars that duplicate an earlier line (docs with >=5 lines)
	MaxNonASCII float64 // non-ASCII rune share (also catches U+FFFD)
	MinStop     float64 // English stopword share of words (docs with >=100 words)
	MaxGarble   float64 // share of tokens that look OCR-garbled
	MaxBoiler   float64 // share of lines that are web/legal boilerplate
}

var defaultThr = Thresholds{MinWords: 50, MaxSymbol: 0.20, MaxDigit: 0.30, MaxRepLine: 0.50, MaxNonASCII: 0.30, MinStop: 0.18, MaxGarble: 0.25, MaxBoiler: 0.20}

var ruleNames = []string{"short", "symbol", "digit", "repeated_lines", "non_ascii", "low_stopword", "garble", "boilerplate", "structure"}

// QRec is the per-doc quality output.
type QRec struct {
	DocID   string    `json:"doc_id"`
	Score   float64   `json:"quality_score"`
	Keep    bool      `json:"keep"`
	Reasons []string  `json:"drop_reason,omitempty"`
	Words   int       `json:"words"`
	Ratios  []float64 `json:"ratios,omitempty"` // per rule: value/threshold badness (>1 fires); only in -samples mode
}

var stopwords = map[string]bool{}
var boilerRe = regexp.MustCompile(`(?i)(all rights reserved|click here|cookie|privacy policy|terms (of use|and conditions|of service)|subscribe to|sign up for|follow us on|copyright ©|©\s*\d{4}|skip to (main )?content|share this|read more|table of contents|^\s*(page|p\.)\s*\d+\s*$|^\s*\[?(illustration|image|photo)[^\]]*\]?\s*$)`)

func init() {
	for _, w := range strings.Fields("the of and to a in is that it was for on as with he be by at this had not are but from or have an they which one you were her all she there would their we him been has when who will more no if out so said what up its about into than them can only other new some could time these two may then do first any my now such like our over man me even most made after also did many before must through back years where much your way well down should because each just those people how too little state good very make world still own see men work long get here between both life being under never day same another know while last might us great old year off come since against go came right used take three") {
		stopwords[w] = true
	}
}

type feats struct {
	words int
	v     [8]float64 // raw feature values in ruleNames order
}

func isBasicPunct(r rune) bool {
	return strings.ContainsRune(".,;:'\"!?()-—–‘’“”[]/&%$*", r)
}

func computeFeats(text string) feats {
	var f feats
	ws := strings.Fields(text)
	f.words = len(ws)
	var nonSpace, digit, sym, nonASCII, runes int
	for _, r := range text {
		runes++
		if r >= utf8.RuneSelf {
			nonASCII++
		}
		if unicode.IsSpace(r) {
			continue
		}
		nonSpace++
		switch {
		case unicode.IsDigit(r):
			digit++
		case unicode.IsLetter(r) || isBasicPunct(r):
		default:
			sym++
		}
	}
	ns := float64(max(nonSpace, 1))
	f.v[1], f.v[2] = float64(sym)/ns, float64(digit)/ns
	f.v[4] = float64(nonASCII) / float64(max(runes, 1))
	// repeated lines + boilerplate
	lines := strings.Split(text, "\n")
	seen := map[string]bool{}
	var tot, dup, nl, boil int
	for _, l := range lines {
		l = strings.TrimSpace(l)
		if l == "" {
			continue
		}
		nl++
		tot += len(l)
		if seen[l] {
			dup += len(l)
		}
		seen[l] = true
		if len(l) < 200 && boilerRe.MatchString(l) {
			boil++
		}
	}
	if nl >= 5 {
		f.v[3] = float64(dup) / float64(max(tot, 1))
		f.v[7] = float64(boil) / float64(nl)
	}
	// stopwords + garble
	var stop, garble int
	for _, w := range ws {
		lw := strings.ToLower(strings.TrimFunc(w, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) }))
		if stopwords[lw] {
			stop++
		}
		if garbled(w, lw) {
			garble++
		}
	}
	fw := float64(max(f.words, 1))
	f.v[5] = float64(stop) / fw
	f.v[6] = float64(garble) / fw
	return f
}

// garbled flags tokens that are vowel-less letter runs (len>=4) or letters mixed with digits/symbols inside.
func garbled(raw, lw string) bool {
	if len(lw) >= 4 && !strings.ContainsAny(lw, "aeiouy0123456789") {
		return true
	}
	var l, d, s int
	for _, r := range raw {
		switch {
		case unicode.IsLetter(r):
			l++
		case unicode.IsDigit(r):
			d++
		case !isBasicPunct(r):
			s++
		}
	}
	return l > 0 && (d > 0 || s > 0)
}

// ratios returns per-rule badness (>1 means the rule drops the doc).
func (t Thresholds) ratios(f feats) [9]float64 {
	var r [9]float64
	r[0] = float64(t.MinWords) / float64(max(f.words, 1))
	r[1], r[2] = f.v[1]/t.MaxSymbol, f.v[2]/t.MaxDigit
	r[3], r[4] = f.v[3]/t.MaxRepLine, f.v[4]/t.MaxNonASCII
	if f.words >= 100 {
		r[5] = t.MinStop / max(f.v[5], 1e-9)
	}
	r[6], r[7] = f.v[6]/t.MaxGarble, f.v[7]/t.MaxBoiler
	return r
}

func qualityOf(t Thresholds, text string) (QRec, [9]float64) {
	f := computeFeats(text)
	r := t.ratios(f)
	q := QRec{Words: f.words, Keep: true}
	worst := 0.0
	for i, x := range r {
		worst = max(worst, x)
		if x > 1 {
			q.Keep = false
			q.Reasons = append(q.Reasons, "q_"+ruleNames[i])
		}
	}
	q.Score = max(0, min(1, 1-worst/2))
	q.Score = float64(int(q.Score*1000+0.5)) / 1000
	return q, r
}

// ArcadeRTFM rows are structured hardware records, not prose. Score their
// schema completeness rather than applying prose/OCR heuristics to JSON keys.
func qualityOfSource(t Thresholds, source, text string) (QRec, [9]float64) {
	if source != "arcadertfm_machines" {
		return qualityOf(t, text)
	}
	var ratios [9]float64
	q := QRec{Keep: false, Words: len(strings.Fields(text))}
	var row map[string]json.RawMessage
	ratio := 2.0
	if json.Unmarshal([]byte(text), &row) == nil && row != nil && hasNonemptyString(row["name"]) {
		core := 0
		for _, key := range []string{"cpu", "aud", "audio", "disp", "monitor", "inp", "dip", "ics", "pcbs", "edge_connector", "power", "cabinet_type"} {
			if hasNonemptyStructuredValue(row[key]) {
				core++
			}
		}
		if core >= 2 {
			ratio = 2 / float64(core)
		}
	}
	ratios[8] = ratio
	q.Keep = ratio <= 1
	q.Score = float64(int(max(0, min(1, 1-ratio/2))*1000+0.5)) / 1000
	if !q.Keep {
		q.Reasons = []string{"q_structure"}
	}
	return q, ratios
}

func hasNonemptyString(raw json.RawMessage) bool {
	var value string
	return json.Unmarshal(raw, &value) == nil && strings.TrimSpace(value) != ""
}

func hasNonemptyStructuredValue(raw json.RawMessage) bool {
	var array []json.RawMessage
	if json.Unmarshal(raw, &array) == nil && len(array) > 0 {
		return true
	}
	var object map[string]json.RawMessage
	if json.Unmarshal(raw, &object) == nil && len(object) > 0 {
		return true
	}
	return hasNonemptyString(raw)
}

type sample struct {
	DocID   string    `json:"doc_id"`
	Ratios  []float64 `json:"ratios"`
	Words   int       `json:"words"`
	Excerpt string    `json:"excerpt"`
}

func runQuality(args []string) {
	fs := flag.NewFlagSet("quality", flag.ExitOnError)
	out := fs.String("out", "quality.jsonl", "output JSONL (doc_id, quality_score, keep, drop_reason)")
	samples := fs.String("samples", "", "dir: write per-rule dropped/borderline-kept sample files for manual review")
	nS := fs.Int("nsamples", 30, "samples per rule and class")
	workers := fs.Int("workers", 0, "workers")
	t := defaultThr
	fs.IntVar(&t.MinWords, "min-words", t.MinWords, "length floor (words)")
	fs.Float64Var(&t.MaxSymbol, "max-symbol", t.MaxSymbol, "symbol ratio")
	fs.Float64Var(&t.MaxDigit, "max-digit", t.MaxDigit, "digit ratio")
	fs.Float64Var(&t.MaxRepLine, "max-repeated-lines", t.MaxRepLine, "repeated-line ratio")
	fs.Float64Var(&t.MaxNonASCII, "max-non-ascii", t.MaxNonASCII, "non-ASCII rate")
	fs.Float64Var(&t.MinStop, "min-stopword", t.MinStop, "stopword share floor")
	fs.Float64Var(&t.MaxGarble, "max-garble", t.MaxGarble, "OCR-garble token rate")
	fs.Float64Var(&t.MaxBoiler, "max-boilerplate", t.MaxBoiler, "boilerplate line share")
	fs.Parse(args)
	if fs.NArg() == 0 {
		die(fmt.Errorf("usage: dedup quality [-out f] [-samples dir] [thresholds] manifest.jsonl..."))
	}
	recs, err := loadManifests(fs.Args())
	die(err)
	files, err := groupByFile(recs, func(int) bool { return true })
	die(err)
	qs := make([]QRec, len(recs))
	type pool struct{ drop, keep []sample }
	pools := make([]pool, len(ruleNames))
	var mu sync.Mutex
	rng := rand.New(rand.NewSource(7))
	seen := make([][2]int, len(ruleNames))
	reservoir := func(dst *[]sample, n *int, s sample) {
		*n++
		if len(*dst) < *nS {
			*dst = append(*dst, s)
		} else if j := rng.Intn(*n); j < *nS {
			(*dst)[j] = s
		}
	}
	die(parallelDocs(files, *workers, func(i int, text string) {
		q, r := qualityOfSource(t, recs[i].Source, text)
		q.DocID = recs[i].DocID
		qs[i] = q
		if *samples == "" {
			return
		}
		var s *sample
		mk := func() sample {
			if s == nil {
				ex := strings.Join(strings.Fields(text), " ")
				if len(ex) > 160 {
					ex = ex[:160]
				}
				s = &sample{DocID: q.DocID[:10], Ratios: r[:], Words: q.Words, Excerpt: ex}
				for k := range s.Ratios {
					s.Ratios[k] = float64(int(s.Ratios[k]*100)) / 100
				}
			}
			return *s
		}
		mu.Lock()
		for k, x := range r {
			switch {
			case x > 1:
				reservoir(&pools[k].drop, &seen[k][0], mk())
			case x >= 0.6:
				reservoir(&pools[k].keep, &seen[k][1], mk())
			}
		}
		mu.Unlock()
	}))
	w, err := newJSONL(*out)
	die(err)
	drops := map[string]int{}
	kept := 0
	for _, q := range qs {
		if q.DocID == "" {
			continue
		}
		q.Ratios = nil
		die(w.put(q))
		if q.Keep {
			kept++
		}
		for _, r := range q.Reasons {
			drops[r]++
		}
	}
	die(w.close())
	var names []string
	for k := range drops {
		names = append(names, k)
	}
	sort.Strings(names)
	fmt.Printf("quality: docs=%d kept=%d dropped=%d\n", len(recs), kept, len(recs)-kept)
	for _, k := range names {
		fmt.Printf("  %-22s %d\n", k, drops[k])
	}
	if *samples != "" {
		die(os.MkdirAll(*samples, 0o755))
		for k, p := range pools {
			for cls, ss := range map[string][]sample{"dropped": p.drop, "kept_borderline": p.keep} {
				sw, err := newJSONL(filepath.Join(*samples, ruleNames[k]+"."+cls+".jsonl"))
				die(err)
				for _, s := range ss {
					die(sw.put(s))
				}
				die(sw.close())
			}
		}
	}
}
