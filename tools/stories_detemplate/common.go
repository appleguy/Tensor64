package main

// The corpus de-templater reads JSONL without changing the original files.
import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"unicode"
)

type document struct {
	Text string `json:"text"`
}

func scanJSONL(filename string, maxDocs int, fn func(int, string) error) (int, error) {
	f, err := os.Open(filename)
	if err != nil {
		return 0, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 32<<20)
	i := 0
	for sc.Scan() {
		if maxDocs > 0 && i >= maxDocs {
			break
		}
		var doc document
		if err := json.Unmarshal(sc.Bytes(), &doc); err != nil {
			return i, fmt.Errorf("%s record %d: %w", filename, i+1, err)
		}
		if strings.TrimSpace(doc.Text) == "" {
			return i, fmt.Errorf("%s record %d: missing text", filename, i+1)
		}
		if err := fn(i, doc.Text); err != nil {
			return i, err
		}
		i++
	}
	return i, sc.Err()
}

func saveJSON(filename string, v any) error {
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(filename, append(b, '\n'), 0644)
}

func words(s string) []string {
	return strings.FieldsFunc(strings.ToLower(s), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r)
	})
}

// Deterministic, order-independent selection for sample-based measurements.
func mix64(x uint64) uint64 {
	x += 0x9e3779b97f4a7c15
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ^ (x >> 27)) * 0x94d049bb133111eb
	return x ^ (x >> 31)
}
func pickSample(i int, mod uint64) bool { return mix64(uint64(i)+7927)%mod == 0 }

const base uint64 = 0x9e3779b185ebca87

var powers [11]uint64

func init() {
	powers[0] = 1
	for n := 1; n < len(powers); n++ {
		powers[n] = powers[n-1] * base
	}
}

func wordHash(w string) uint64 {
	h := uint64(14695981039346656037)
	for i := 0; i < len(w); i++ {
		h = (h ^ uint64(w[i])) * 1099511628211
	}
	return h
}
func prefixes(ws []string) []uint64 {
	p := make([]uint64, len(ws)+1)
	for i, w := range ws {
		p[i+1] = p[i]*base + wordHash(w)
	}
	return p
}
func phraseHash(p []uint64, start, length int) uint64 {
	return (p[start+length] - p[start]*powers[length]) ^ (uint64(length) * 0x6a09e667f3bcc909)
}

var stop = func() map[string]bool {
	ws := strings.Fields("a an the and or but if is are was were be been being to of for on at in into from by with as that this those these they them their he him his she her hers it its you your yours we us our i me my mine then than so yet do does did had has have will would could should can may might must not no yes just very more most less there here where when why how what who which whom whose any all each every some many much few several one two three first last before after while about over under above below up down out off again also because although though until unless even only both either neither nor once ever never always sometimes often usually almost already still really quite rather such other another same different new old good bad little big small great long short too well back away through along around upon among across between beside without within during since like said says say know knew known want wanted make made take took get got give gave come came go went see saw look looked feel felt think thought found find time day night morning evening people person boy girl man woman child children family friend friends house home village town city forest tree river road path door window room sun moon stars sky water food something anything everything nothing someone anyone everyone nobody")
	m := make(map[string]bool, len(ws))
	for _, w := range ws {
		m[w] = true
	}
	return m
}()

func meaningfulPhrase(ws []string) bool {
	for _, w := range ws {
		if len(w) >= 4 && !stop[w] {
			return true
		}
	}
	return false
}

func firstLastSentences(s string) (string, string) {
	// Sentence boundary requires terminal punctuation followed by whitespace, quote or EOF.
	first, last := "", ""
	start := 0
	for i := 0; i < len(s); i++ {
		if s[i] != '.' && s[i] != '!' && s[i] != '?' {
			continue
		}
		if i+1 < len(s) && s[i+1] != ' ' && s[i+1] != '\n' &&
			s[i+1] != '\r' && s[i+1] != '\t' && s[i+1] != '"' && s[i+1] != '\'' {
			continue
		}
		candidate := sentenceNorm(s[start : i+1])
		if candidate != "" {
			if first == "" {
				first = candidate
			}
			last = candidate
		}
		start = i + 1
	}
	tail := sentenceNorm(s[start:])
	if tail != "" {
		if first == "" {
			first = tail
		}
		last = tail
	}
	return first, last
}

func sentenceNorm(s string) string {
	// Preserve just lexical identity, not whitespace/quoting variants.
	return strings.Join(words(s), " ")
}

func endsMoral(s string) bool {
	l := strings.ToLower(s)
	if len(l) > 450 {
		l = l[len(l)-450:]
	}
	for _, cue := range []string{
		"learned that", "realized that", "understood that", "discovered that",
		"taught them that", "taught him that", "taught her that",
		"the moral of", "the lesson was", "the real treasure", "the true treasure",
		"the importance of", "true meaning of", "the value of", "what truly mattered", "what really mattered",
		"the greatest gift", "friendship was", "kindness was", "love was the",
	} {
		if strings.Contains(l, cue) {
			return true
		}
	}
	return false
}

func excerpt(s string, maxRunes int) string {
	s = strings.Join(strings.Fields(s), " ")
	r := []rune(s)
	if len(r) <= maxRunes {
		return s
	}
	return string(r[:maxRunes]) + "…"
}
