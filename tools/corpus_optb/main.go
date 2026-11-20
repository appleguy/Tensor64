// corpus_optb: option-B corpus prep. Reads JSONL ({"text": ...}) sources in priority order and applies, per
// document: whole-document filter (same rules as fresh-run-20261119/filter/main.go), English stopword check,
// persona/refusal screen, optional advice/listicle filter, optional wiki-footer strip, eval decontamination
// (10-word shingles), exact dedup and MinHash-LSH near-dup dedup shared across all inputs (first source wins).
// Writes OUTDIR/<src>.jsonl ({"text","src"}), OUTDIR/<src>.stats.json (counts, per-stage CPU times) and
// OUTDIR/<src>.samples.jsonl (dropped and kept examples).
//
// usage: corpus_optb -out DIR [-workers N] [-decon file1,file2] [-nominhash] -in 'src|path|opt,opt' [-in ...]
// opts: nofilter (skip code/math/vocab filter), advice, wiki, maxrows=N, noenglish, nopersona, nodedup
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// ---- filter rules (copied verbatim from fresh-run-20261119/filter/main.go) ----
var strongCode = regexp.MustCompile("```|#include|#define |<\\?php|</?(div|span|script|html|body|table|td|tr|br|img|a href)\\b|console\\.log|System\\.out|printf\\(|std::|\\bdef [a-zA-Z_]\\w*\\(|\\bfunction\\s*\\w*\\s*\\(|\\bpublic (static |class |void )|\\bimport [a-z_][\\w.]* *;|\\bfrom [a-z_][\\w.]* import\\b|=>|\\+\\+|\\b(var|let|const) [a-zA-Z_]\\w* *=|\\w+\\[\\w*\\]\\s*=|\\bnull\\b;|\\bself\\.\\w+|\\w+\\(\\)\\s*[;{]|\\bSELECT .* FROM\\b|\\$\\w+ *=|0x[0-9a-fA-F]{2,}")
var codeLine = regexp.MustCompile(`(?m)^\s*(\S.*[(=].*[;{}]\s*$|[{}]\s*$|(if|for|while|return|elif|int|void|char|float|class|struct)\b.*[({;]\s*$)`)
var strongMath = regexp.MustCompile(`\\(frac|sqrt|sum|int|begin|end|cdot|times|alpha|beta|theta|pi|infty|leq|geq|mathbb|left|right)\b|\\\(|\\\[|\$\$|\$[^$\n ]*[\^_\\][^$\n]*\$|[a-zA-Z0-9)]\s*\^\s*[0-9a-z(]|\b[a-z]\s*\(\s*[a-z]\s*\)\s*=|\b\d+\s*[+\-*/×÷]\s*\d+\s*=|\b[a-zA-Z]\s*[+\-*/]\s*\d+\s*=|=\s*-?\d+\s*[+\-*/×÷]\s*\d+|\b\d+/\d+\s*[+\-*/=]|[≤≥≠≈∑∫√π∞±∂∆]`)
var mathWords = regexp.MustCompile(`(?i)\b(equation|equations|theorem|lemma|integral|derivative|polynomial|algebra|algebraic|calculus|matrix|matrices|vector|logarithm|coefficient|denominator|numerator|quadratic|trigonometry|sine|cosine|tangent|hypotenuse|exponent|exponential|probability|variance|formula|formulas|arithmetic|multiply|multiplication|divide|division|subtract|subtraction|fraction|fractions|decimal|decimals|percent|percentage|geometry|perimeter|radius|diameter|solve|solving|calculate|calculation|proof|prove|integer|integers|prime numbers|graph of|axis|slope|function of)\b`)
var progWords = regexp.MustCompile(`(?i)\b(python|javascript|java|c\+\+|php|ruby|perl|html|css|sql|json|api|compiler|programming|programmer|source code|syntax|debug|debugging|github|repository|algorithm|algorithms|array|arrays|boolean|variable|variables|function call|runtime|stack overflow|linux|terminal|command line|script|scripts|coding|software developer|backend|frontend|database query|regex|parameter|parameters)\b`)

func asciiShare(t string) float64 {
	letters, ascii := 0, 0
	for _, r := range t {
		if r > 127 {
			if (r >= 0x2010 && r <= 0x206F) || r == 0xA0 || r == 0xB7 || r == 0xE9 {
				continue
			}
			letters++
			continue
		}
		if (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') {
			letters++
			ascii++
		}
	}
	if letters == 0 {
		return 0
	}
	return float64(ascii) / float64(letters)
}

func distinct(re *regexp.Regexp, t string) int {
	m := map[string]bool{}
	for _, w := range re.FindAllString(t, -1) {
		m[strings.ToLower(w)] = true
	}
	return len(m)
}

func classify(t string, minLen int) string {
	if len(t) < minLen {
		return "short"
	}
	if asciiShare(t) < 0.99 {
		return "nonenglish"
	}
	if strongCode.MatchString(t) || len(codeLine.FindAllStringIndex(t, 3)) >= 2 {
		return "code"
	}
	if strongMath.MatchString(t) {
		return "math"
	}
	words := float64(len(strings.Fields(t)))
	if dm := distinct(mathWords, t); dm >= 3 || (dm >= 2 && words < 400) {
		return "mathvocab"
	}
	if dp := distinct(progWords, t); dp >= 3 || (dp >= 2 && words < 400) {
		return "progvocab"
	}
	return "keep"
}

// ---- new screens ----

var personaPhrases = []string{"as an ai", "as a ai", "as an artificial intelligence", "as a language model", "as an language model", "as a large language model", "as an llm", "as a llm",
	"language model", "openai", "chatgpt", "i'm sorry, but i can", "i am sorry, but i can", "i'm afraid i can", "i am afraid i can", "i'm sorry but i can", "i'm sorry, but i am unable", "i am sorry, but i am unable",
	"i can't help with", "i cannot help with", "i can't assist", "i cannot assist", "i can't provide", "i cannot provide", "i can't fulfill", "i cannot fulfill", "i can't comply", "i cannot comply", "i am unable to help", "i am unable to assist",
	"i'm just an ai"}

// personaHit is the fast literal-phrase form of the persona/refusal screen (case-insensitive).
func personaHit(t string) bool {
	l := strings.ToLower(t)
	if strings.Contains(l, "’") {
		l = strings.ReplaceAll(l, "’", "'")
	}
	for _, p := range personaPhrases {
		for from := 0; ; {
			i := strings.Index(l[from:], p)
			if i < 0 {
				break
			}
			i += from
			j := i + len(p)
			if (i == 0 || !isLetter(l[i-1])) && (j >= len(l) || !isLetter(l[j])) {
				return true
			}
			from = i + 1
		}
	}
	return false
}

func isLetter(c byte) bool { return c >= 'a' && c <= 'z' }

var listTitleRe = regexp.MustCompile(`(?i)^\W*(top\s+)?(\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|fifty|\w+teen)\s+(\w+\s+){0,3}(ways|tips|things|reasons|steps|signs|ideas|mistakes|secrets|habits|tricks|hacks|rules|strategies|methods|techniques|lessons|benefits|must[- ]haves|questions to|foods to|places to)\b`)
var howtoTitleRe = regexp.MustCompile(`(?i)\b(how to|tips (for|on|to)|ways to|steps to|best way to|tricks (for|to)|hacks|dos and don'?ts|checklist|cheat sheet)\b`)
var bulletRe = regexp.MustCompile(`(?i)^\s*(\d{1,2}[.)]|[-*•–]|step\s*\d+|tip\s*#?\d+)\s+\S`)
var tipMarkerRe = regexp.MustCompile(`(?im)^\s*(step|tip|way|reason|rule|idea|mistake|sign)\s*#?\s*\d+\b`)
var nWaysRe = regexp.MustCompile(`(?i)\b\d{1,2}\s+(\w+\s+){0,2}(ways|tips|steps|tricks|hacks|ideas|reasons)\b`)

// adviceClass returns "" if the text is not an advice/listicle page, else a reason name.
func adviceClass(t string) string {
	title := t
	if nl := strings.IndexByte(t, '\n'); nl >= 0 {
		title = t[:nl]
	}
	if len(title) > 200 {
		title = title[:200]
	}
	if listTitleRe.MatchString(title) {
		return "advice_listtitle"
	}
	nonempty, bullets := 0, 0
	for _, l := range strings.Split(t, "\n") {
		if strings.TrimSpace(l) == "" {
			continue
		}
		nonempty++
		if bulletRe.MatchString(l) {
			bullets++
		}
	}
	head := t
	if len(head) > 300 {
		head = head[:300]
	}
	markers := len(tipMarkerRe.FindAllStringIndex(t, 3))
	if howtoTitleRe.MatchString(title) && (bullets >= 3 || markers >= 3) {
		return "advice_howto_list"
	}
	if bullets >= 5 && float64(bullets) >= 0.35*float64(nonempty) {
		return "advice_bulleted"
	}
	if markers >= 3 {
		return "advice_tipmarkers"
	}
	if howtoTitleRe.MatchString(head) && len(nWaysRe.FindAllStringIndex(t, 2)) >= 1 {
		return "advice_nways"
	}
	if len(nWaysRe.FindAllStringIndex(t, 3)) >= 3 {
		return "advice_nways3"
	}
	return ""
}

// stemRe: coarse STEM-topic screen for the facts sources (opt "stem"); false-reject biased.
var stemRe = regexp.MustCompile(`(?i)\b(molecul\w*|protein\w*|enzyme\w*|chemical\w*|chemistry|compound\w*|isotope\w*|atom|atoms|atomic|electron\w*|proton\w*|neutron\w*|quantum|physics|physicist\w*|genes?|genetic\w*|dna|rna|chromosome\w*|bacteri\w*|virus\w*|species|genus|taxonom\w*|mathemati\w*|astronom\w*|galax\w*|spectr\w*|wavelength|frequency|voltage|semiconductor\w*|thermodynamic\w*|biolog\w*|organism\w*|syndrome|disease\w*|clinical|patients?|medicine|medical|surgery|therapy|protocol|software|algorithm\w*|computer\w*|network|cryptograph\w*|engineering|engineer)\b`)

var wikiTailRe = regexp.MustCompile(`(?m)^(References|Other websites|Related pages|Further reading|External links|Notes|Sources|See also|Footnotes|Bibliography|Other pages)\s*$`)

func stripWiki(t string) string {
	if loc := wikiTailRe.FindStringIndex(t); loc != nil {
		t = t[:loc[0]]
	}
	return strings.TrimSpace(t)
}

var stopSet = map[string]bool{"the": true, "and": true, "of": true, "to": true, "a": true, "in": true, "is": true, "that": true, "it": true, "for": true, "was": true, "with": true, "as": true, "on": true, "he": true, "she": true, "they": true, "his": true, "her": true, "at": true, "by": true, "are": true, "this": true, "be": true}

// ---- word hashing, shingles ----
const pm = 0x9E3779B97F4A7C15

func mix64(x uint64) uint64 {
	x ^= x >> 30
	x *= 0xbf58476d1ce4e5b9
	x ^= x >> 27
	x *= 0x94d049bb133111eb
	x ^= x >> 31
	return x
}

// words hashes lowercase ASCII alnum runs; returns hashes and the stop-word count.
func words(t string, buf []uint64) ([]uint64, int) {
	buf = buf[:0]
	stop := 0
	var h uint64 = 14695981039346656037
	n := 0
	var wb [8]byte
	wl := 0
	flush := func() {
		if n > 0 {
			buf = append(buf, mix64(h))
			if wl <= 5 && stopSet[string(wb[:wl])] {
				stop++
			}
		}
		h = 14695981039346656037
		n = 0
		wl = 0
	}
	for i := 0; i < len(t); i++ {
		c := t[i]
		if c >= 'A' && c <= 'Z' {
			c += 32
		}
		switch {
		case (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'):
			h = (h ^ uint64(c)) * 1099511628211
			if wl < 8 {
				wb[wl] = c
			}
			wl++
			n++
		case c == '\'' && n > 0 && i+1 < len(t) && t[i+1] >= 'a' && t[i+1] <= 'z':
			// apostrophe inside a word (don't -> dont)
		default:
			flush()
		}
	}
	flush()
	return buf, stop
}

func shingle(w []uint64, i, n int) uint64 {
	var h uint64
	for k := 0; k < n; k++ {
		h = h*pm + w[i+k]
	}
	return mix64(h)
}

const nPerm = 64
const bands = 8
const rows = 8

var permA, permB [nPerm]uint64

func init() {
	r := rand.New(rand.NewSource(7))
	for i := range permA {
		permA[i] = r.Uint64() | 1
		permB[i] = r.Uint64()
	}
}

func bandKeys(w []uint64, out *[bands]uint64) bool {
	if len(w) < 8 {
		return false
	}
	var mins [nPerm]uint64
	for i := range mins {
		mins[i] = ^uint64(0)
	}
	for i := 0; i+5 <= len(w); i++ {
		h := shingle(w, i, 5)
		for k := 0; k < nPerm; k++ {
			v := permA[k]*h + permB[k]
			if v < mins[k] {
				mins[k] = v
			}
		}
	}
	for b := 0; b < bands; b++ {
		x := uint64(b) * 0x51ed270b
		for r := 0; r < rows; r++ {
			x = x*pm + mins[b*rows+r]
		}
		out[b] = mix64(x)
	}
	return true
}

// ---- stage timers ----
type stageT struct{ ns, n, bytes atomic.Int64 }

var (
	tRead, tDecode, tFilter, tEnglish, tPersona, tAdvice, tWords, tDecon, tMinhash, tExact, tDedup, tWrite stageT
)

func timed(s *stageT, nbytes int, f func()) {
	t0 := time.Now()
	f()
	s.ns.Add(int64(time.Since(t0)))
	s.n.Add(1)
	s.bytes.Add(int64(nbytes))
}

type input struct {
	src, path string
	opts      map[string]string
}

type multi []string

func (m *multi) String() string     { return strings.Join(*m, ";") }
func (m *multi) Set(v string) error { *m = append(*m, v); return nil }

type job struct {
	seq   int
	lines [][]byte
}
type item struct {
	reason string
	text   string
	exact  uint64
	hasBK  bool
	bk     [bands]uint64
	out    []byte
	chars  int
}
type chunkRes struct {
	seq   int
	items []item
}

type stageJS struct {
	CPUSec  float64 `json:"cpu_sec"`
	Calls   int64   `json:"calls"`
	MB      float64 `json:"mb"`
	RowsCPS float64 `json:"rows_per_cpu_sec"`
	MBCPS   float64 `json:"mb_per_cpu_sec"`
}
type srcStats struct {
	Src       string             `json:"src"`
	Path      string             `json:"path"`
	Opts      map[string]string  `json:"opts"`
	Rows      int                `json:"rows"`
	Bytes     int64              `json:"input_bytes"`
	Kept      int                `json:"kept"`
	KeptChars int64              `json:"kept_chars"`
	Dropped   map[string]int     `json:"dropped"`
	WallSec   float64            `json:"wall_sec"`
	RowsPerS  float64            `json:"rows_per_wall_sec"`
	MBPerS    float64            `json:"input_mb_per_wall_sec"`
	Stages    map[string]stageJS `json:"stages"`
	Workers   int                `json:"workers"`
}

func snap(m map[string]*stageT) map[string]stageJS {
	o := map[string]stageJS{}
	for k, s := range m {
		sec := float64(s.ns.Load()) / 1e9
		j := stageJS{CPUSec: sec, Calls: s.n.Load(), MB: float64(s.bytes.Load()) / 1e6}
		if sec > 0 {
			j.RowsCPS = float64(j.Calls) / sec
			j.MBCPS = j.MB / sec
		}
		o[k] = j
	}
	return o
}
func resetStages() {
	for _, s := range []*stageT{&tRead, &tDecode, &tFilter, &tEnglish, &tPersona, &tAdvice, &tWords, &tDecon, &tMinhash, &tExact, &tDedup, &tWrite} {
		s.ns.Store(0)
		s.n.Store(0)
		s.bytes.Store(0)
	}
}

var (
	exactSeen = map[uint64]struct{}{}
	bandSeen  = map[uint64]struct{}{}
	deconSet  = map[uint64]struct{}{}
)

func loadDecon(files []string) int {
	var wbuf []uint64
	for _, f := range files {
		fh, err := os.Open(f)
		if err != nil {
			fmt.Fprintln(os.Stderr, "decon open:", err)
			os.Exit(2)
		}
		br := bufio.NewReaderSize(fh, 1<<20)
		for {
			line, err := br.ReadBytes('\n')
			if len(line) > 0 {
				var o map[string]any
				if json.Unmarshal(line, &o) == nil {
					if s, ok := o["text"].(string); ok {
						wbuf, _ = words(s, wbuf)
						for i := 0; i+10 <= len(wbuf); i++ {
							deconSet[shingle(wbuf, i, 10)] = struct{}{}
						}
					}
				}
			}
			if err != nil {
				break
			}
		}
		fh.Close()
	}
	return len(deconSet)
}

func main() {
	var ins multi
	out := flag.String("out", "", "output dir")
	workers := flag.Int("workers", 8, "parallel workers")
	deconF := flag.String("decon", "", "comma list of eval files: .jsonl (text field) or .txt (one prompt per line)")
	noMinhash := flag.Bool("nominhash", false, "skip near-dup")
	flag.Var(&ins, "in", "src|path|opts (repeatable, priority order)")
	flag.Parse()
	if *out == "" || len(ins) == 0 {
		flag.Usage()
		os.Exit(2)
	}
	os.MkdirAll(*out, 0o755)
	if *deconF != "" {
		var jf []string
		for _, f := range strings.Split(*deconF, ",") {
			if strings.HasSuffix(f, ".txt") {
				data, _ := os.ReadFile(f)
				tmp := filepath.Join(*out, ".decon_txt.jsonl")
				var b bytes.Buffer
				for _, l := range strings.Split(string(data), "\n") {
					if strings.TrimSpace(l) != "" {
						j, _ := json.Marshal(map[string]string{"text": l})
						b.Write(j)
						b.WriteByte('\n')
					}
				}
				os.WriteFile(tmp, b.Bytes(), 0o644)
				jf = append(jf, tmp)
			} else {
				jf = append(jf, f)
			}
		}
		fmt.Fprintf(os.Stderr, "decon shingles: %d\n", loadDecon(jf))
	}
	for _, spec := range ins {
		p := strings.Split(spec, "|")
		in := input{src: p[0], path: p[1], opts: map[string]string{}}
		if len(p) > 2 {
			for _, o := range strings.Split(p[2], ",") {
				if o == "" {
					continue
				}
				kv := strings.SplitN(o, "=", 2)
				v := "1"
				if len(kv) == 2 {
					v = kv[1]
				}
				in.opts[kv[0]] = v
			}
		}
		runInput(in, *out, *workers, *noMinhash)
	}
}

func runInput(in input, outDir string, nWorkers int, noMinhash bool) {
	resetStages()
	maxRows := -1
	if v, ok := in.opts["maxrows"]; ok {
		maxRows, _ = strconv.Atoi(v)
	}
	fh, err := os.Open(in.path)
	if err != nil {
		fmt.Fprintln(os.Stderr, "open:", err)
		os.Exit(2)
	}
	defer fh.Close()
	br := bufio.NewReaderSize(fh, 4<<20)
	of, _ := os.Create(filepath.Join(outDir, in.src+".jsonl"))
	bw := bufio.NewWriterSize(of, 8<<20)
	st := &srcStats{Src: in.src, Path: in.path, Opts: in.opts, Dropped: map[string]int{}, Workers: nWorkers}
	doFilter := in.opts["nofilter"] == ""
	doEnglish := in.opts["noenglish"] == ""
	doPersona := in.opts["nopersona"] == ""
	doAdvice := in.opts["advice"] != ""
	doWiki := in.opts["wiki"] != ""
	doDedup := in.opts["nodedup"] == ""
	doStem := in.opts["stem"] != ""
	minLen := 200
	if v, ok := in.opts["minlen"]; ok {
		minLen, _ = strconv.Atoi(v)
	}

	jobs := make(chan job, nWorkers*2)
	results := make(chan chunkRes, nWorkers*2)
	var wg sync.WaitGroup
	for w := 0; w < nWorkers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			var wbuf []uint64
			for j := range jobs {
				items := make([]item, len(j.lines))
				for li, line := range j.lines {
					it := &items[li]
					var rec struct {
						Text string `json:"text"`
					}
					ok := true
					timed(&tDecode, len(line), func() { ok = json.Unmarshal(line, &rec) == nil })
					if !ok {
						it.reason = "badjson"
						continue
					}
					text := rec.Text
					if doWiki {
						text = stripWiki(text)
					} else {
						text = strings.TrimSpace(text)
					}
					it.chars = len(text)
					if doFilter {
						c := ""
						timed(&tFilter, len(text), func() { c = classify(text, minLen) })
						if c != "keep" {
							it.reason, it.text = c, text
							continue
						}
					} else if len(text) < minLen {
						it.reason, it.text = "short", text
						continue
					}
					stop := 0
					timed(&tWords, len(text), func() { wbuf, stop = words(text, wbuf) })
					if doEnglish {
						bad := false
						timed(&tEnglish, len(text), func() { bad = len(wbuf) == 0 || float64(stop)/float64(len(wbuf)) < 0.12 })
						if bad {
							it.reason, it.text = "notenglish_stopwords", text
							continue
						}
					}
					if doPersona {
						bad := false
						timed(&tPersona, len(text), func() { bad = personaHit(text) })
						if bad {
							it.reason, it.text = "persona", text
							continue
						}
					}
					if doStem {
						bad := false
						timed(&tAdvice, len(text), func() { bad = stemRe.MatchString(text) })
						if bad {
							it.reason, it.text = "stem", text
							continue
						}
					}
					if doAdvice {
						a := ""
						timed(&tAdvice, len(text), func() { a = adviceClass(text) })
						if a != "" {
							it.reason, it.text = a, text
							continue
						}
					}
					if len(deconSet) > 0 {
						hit := false
						timed(&tDecon, len(text), func() {
							for i := 0; i+10 <= len(wbuf); i++ {
								if _, ok := deconSet[shingle(wbuf, i, 10)]; ok {
									hit = true
									return
								}
							}
						})
						if hit {
							it.reason, it.text = "decontam", text
							continue
						}
					}
					if doDedup {
						timed(&tExact, len(text), func() {
							var h uint64 = 1469598103934665603
							for _, x := range wbuf {
								h = h*pm + x
							}
							it.exact = mix64(h ^ uint64(len(wbuf)))
						})
						if !noMinhash {
							timed(&tMinhash, len(text), func() { it.hasBK = bandKeys(wbuf, &it.bk) })
						}
					}
					it.text = text
					timed(&tWrite, len(text), func() {
						var b bytes.Buffer
						enc := json.NewEncoder(&b)
						enc.SetEscapeHTML(false)
						enc.Encode(map[string]string{"text": text, "src": in.src})
						it.out = b.Bytes()
					})
				}
				results <- chunkRes{j.seq, items}
			}
		}()
	}
	var readBytes atomic.Int64
	go func() {
		seq, n := 0, 0
		var cur [][]byte
		for {
			var line []byte
			var err error
			timed(&tRead, 0, func() {
				line, err = br.ReadBytes('\n')
				readBytes.Add(int64(len(line)))
				tRead.bytes.Add(int64(len(line)))
			})
			if len(line) > 1 {
				cur = append(cur, line)
				n++
			}
			done := err != nil || (maxRows >= 0 && n >= maxRows)
			if len(cur) >= 256 || (done && len(cur) > 0) {
				jobs <- job{seq, cur}
				seq++
				cur = nil
			}
			if done {
				break
			}
		}
		close(jobs)
		wg.Wait()
		close(results)
	}()
	t0 := time.Now()
	pending := map[int]chunkRes{}
	next := 0
	rng := rand.New(rand.NewSource(1996))
	dropSeen := map[string]int{}
	dropSamp := map[string][]string{}
	keptSeen := 0
	var keptSamp []string
	const sampleCap = 20
	clip := func(t string) string {
		if len(t) > 700 {
			return t[:700]
		}
		return t
	}
	handle := func(it *item) {
		st.Rows++
		reason := it.reason
		if reason == "" && doDedup {
			timed(&tDedup, 0, func() {
				if _, ok := exactSeen[it.exact]; ok {
					reason = "dup_exact"
					return
				}
				if it.hasBK {
					for _, k := range it.bk {
						if _, ok := bandSeen[k]; ok {
							reason = "dup_near"
							return
						}
					}
				}
				exactSeen[it.exact] = struct{}{}
				if it.hasBK {
					for _, k := range it.bk {
						bandSeen[k] = struct{}{}
					}
				}
			})
		}
		if reason != "" {
			st.Dropped[reason]++
			if it.text != "" {
				dropSeen[reason]++
				if len(dropSamp[reason]) < sampleCap {
					dropSamp[reason] = append(dropSamp[reason], clip(it.text))
				} else if k := rng.Intn(dropSeen[reason]); k < sampleCap {
					dropSamp[reason][k] = clip(it.text)
				}
			}
			return
		}
		st.Kept++
		st.KeptChars += int64(it.chars)
		bw.Write(it.out)
		keptSeen++
		if len(keptSamp) < sampleCap {
			keptSamp = append(keptSamp, clip(it.text))
		} else if k := rng.Intn(keptSeen); k < sampleCap {
			keptSamp[k] = clip(it.text)
		}
	}
	for r := range results {
		pending[r.seq] = r
		for {
			c, ok := pending[next]
			if !ok {
				break
			}
			delete(pending, next)
			for i := range c.items {
				handle(&c.items[i])
			}
			next++
		}
	}
	bw.Flush()
	of.Close()
	st.WallSec = time.Since(t0).Seconds()
	st.Bytes = readBytes.Load()
	st.RowsPerS = float64(st.Rows) / st.WallSec
	st.MBPerS = float64(st.Bytes) / 1e6 / st.WallSec
	st.Stages = snap(map[string]*stageT{"read": &tRead, "decode": &tDecode, "filter": &tFilter, "english": &tEnglish,
		"persona": &tPersona, "advice": &tAdvice, "wordhash": &tWords, "decon": &tDecon, "minhash": &tMinhash,
		"exact": &tExact, "dedup_lookup": &tDedup, "encode_out": &tWrite})
	b, _ := json.MarshalIndent(st, "", " ")
	os.WriteFile(filepath.Join(outDir, in.src+".stats.json"), b, 0o644)
	sf, _ := os.Create(filepath.Join(outDir, in.src+".samples.jsonl"))
	for reason, ss := range dropSamp {
		for _, s := range ss {
			j, _ := json.Marshal(map[string]string{"class": "dropped:" + reason, "text": s})
			sf.Write(append(j, '\n'))
		}
	}
	for _, s := range keptSamp {
		j, _ := json.Marshal(map[string]string{"class": "kept", "text": s})
		sf.Write(append(j, '\n'))
	}
	sf.Close()
	fmt.Printf("%s: rows %d kept %d wall %.1fs (%.0f rows/s, %.1f MB/s) dropped %v\n", in.src, st.Rows, st.Kept, st.WallSec, st.RowsPerS, st.MBPerS, st.Dropped)
}
