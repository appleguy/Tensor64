// g4agate: year / archaic / OCR-noise gates over screened G4a jsonl rows (see README).
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"unicode"
)

var yearRe = regexp.MustCompile(`[_/-]((?:1[0-9]|20)[0-9]{2})-[01][0-9]-[0-3][0-9]`)

var archaic = map[string]bool{}

func init() {
	for _, w := range strings.Fields("thou thee thy thine hath doth hast dost wilt shalt wherefore whence thence hither thither whither ye ere oft nay yea verily methinks prithee betwixt amongst whilst forsooth anon") {
		archaic[w] = true
	}
}

const (
	minYear     = 1850
	maxArchaic  = 3.0  // per 1000 words
	maxOCRNoise = 0.05 // odd-rune fraction ('?' counts as odd)
	maxBadWord  = 0.12 // fraction of words that are OCR fragments
)

// badWord flags OCR fragments: stray single letters, vowel-less tokens of 4+ letters, letter/digit mixes.
func badWord(w string) bool {
	n, vowel, digit, letter := 0, false, false, false
	for _, c := range w {
		n++
		switch {
		case unicode.IsDigit(c):
			digit = true
		case unicode.IsLetter(c):
			letter = true
			if strings.ContainsRune("aeiouyAEIOUY", c) {
				vowel = true
			}
		}
	}
	if n == 1 {
		return !strings.ContainsRune("aAiI", []rune(w)[0])
	}
	return (digit && letter) || (n >= 4 && !vowel)
}

func isPlain(r rune) bool {
	if unicode.IsLetter(r) || unicode.IsDigit(r) || unicode.IsSpace(r) {
		return true
	}
	return strings.ContainsRune(".,;:'\"!-()[]&$%/’‘“”—–", r)
}

type row struct {
	ID   string `json:"id"`
	Text string `json:"text"`
}

func gate(r row) string {
	if m := yearRe.FindStringSubmatch(r.ID); m != nil {
		if y, _ := strconv.Atoi(m[1]); y < minYear {
			return "year_before_1850"
		}
	}
	odd, total := 0, 0
	words, arch, bad := 0, 0, 0
	inWord, start := false, 0
	for i, c := range r.Text {
		total++
		if !isPlain(c) {
			odd++
		}
		if unicode.IsLetter(c) || c == '\'' {
			if !inWord {
				inWord, start = true, i
			}
		} else if inWord {
			inWord = false
			words++
			if badWord(r.Text[start:i]) {
				bad++
			}
			if archaic[strings.ToLower(r.Text[start:i])] {
				arch++
			}
		}
	}
	if inWord {
		words++
		if badWord(r.Text[start:]) {
			bad++
		}
		if archaic[strings.ToLower(r.Text[start:])] {
			arch++
		}
	}
	if total == 0 {
		return "empty"
	}
	if float64(odd)/float64(total) > maxOCRNoise || (words > 0 && float64(bad)/float64(words) > maxBadWord) {
		return "ocr_noise"
	}
	if words > 0 && float64(arch)*1000/float64(words) >= maxArchaic {
		return "archaic"
	}
	return ""
}

func process(in, out string) {
	f, err := os.Open(in)
	must(err)
	defer f.Close()
	o, err := os.Create(out)
	must(err)
	w := bufio.NewWriterSize(o, 1<<20)
	br := bufio.NewReaderSize(f, 1<<22)
	counts := map[string]int{}
	for {
		line, err := br.ReadBytes('\n')
		if len(bytes.TrimSpace(line)) > 0 {
			var r row
			if jerr := json.Unmarshal(line, &r); jerr != nil {
				counts["bad_json"]++
			} else if reason := gate(r); reason != "" {
				counts["rejected_"+reason]++
			} else {
				counts["kept"]++
				w.Write(line)
				if line[len(line)-1] != '\n' {
					w.WriteByte('\n')
				}
			}
		}
		if err != nil {
			break
		}
	}
	must(w.Flush())
	o.Close()
	b, _ := json.MarshalIndent(map[string]any{"counts": counts, "min_year": minYear, "max_archaic_per_1k": maxArchaic, "max_ocr_noise": maxOCRNoise}, "", " ")
	must(os.WriteFile(strings.TrimSuffix(out, ".jsonl")+".gate.json", b, 0o644))
}

func must(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "g4agate:", err)
		os.Exit(1)
	}
}

func main() {
	in := flag.String("in", "", "input dir of screened *.jsonl")
	out := flag.String("out", "", "output dir")
	workers := flag.Int("workers", 8, "parallel files")
	flag.Parse()
	must(os.MkdirAll(*out, 0o755))
	files, _ := filepath.Glob(filepath.Join(*in, "*.jsonl"))
	jobs := make(chan string)
	var wg sync.WaitGroup
	for i := 0; i < *workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for f := range jobs {
				dst := filepath.Join(*out, filepath.Base(f))
				if _, err := os.Stat(strings.TrimSuffix(dst, ".jsonl") + ".gate.json"); err == nil {
					continue
				}
				process(f, dst)
			}
		}()
	}
	for _, f := range files {
		jobs <- f
	}
	close(jobs)
	wg.Wait()
	fmt.Println("G4A_GATE_DONE", len(files), "files")
}
