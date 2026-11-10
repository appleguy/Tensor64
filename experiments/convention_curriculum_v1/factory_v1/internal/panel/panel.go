// Package panel prepares and validates evaluation-only correctness candidates.
package panel

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"regexp"
	"strings"
	"unicode"
)

type Item struct {
	ID        string `json:"id"`
	Prompt    string `json:"prompt"`
	Reference string `json:"reference"`
	SourceSHA string `json:"source_sha"`
	Category  string `json:"category"`
	Rubric    string `json:"rubric,omitempty"`
}
type Pair struct {
	Question string `json:"question"`
	Answer   string `json:"answer"`
	Evidence string `json:"evidence"`
	Kind     string `json:"kind"`
}
type Drop struct {
	ID      string   `json:"id"`
	Reasons []string `json:"reasons"`
}

var thinkingRE = regexp.MustCompile(`(?i)</?(?:think|analysis)(?:\s[^>]*)?>`)
var wordRE = regexp.MustCompile(`[\p{L}\p{N}]+`)
var banned = map[string]bool{"passage": true, "text": true, "article": true, "author": true}
var pronoun = map[string]bool{"he": true, "she": true, "it": true, "they": true, "him": true, "her": true, "them": true, "his": true, "hers": true, "its": true, "their": true, "theirs": true, "this": true, "that": true, "these": true, "those": true, "we": true, "i": true, "you": true, "your": true, "our": true, "my": true}

func SHA(s string) string     { h := sha256.Sum256([]byte(s)); return hex.EncodeToString(h[:]) }
func words(s string) []string { return wordRE.FindAllString(strings.ToLower(s), -1) }

// Near uses exact normalized word sequences or word-set Jaccard >= .8 with
// at least five words on both sides. Short strings also match at one
// normalized-character edit for strings of 6–40 runes.
func Near(a, b string) bool {
	x, y := words(a), words(b)
	if len(x) == 0 || len(y) == 0 {
		return false
	}
	if strings.Join(x, " ") == strings.Join(y, " ") {
		return true
	}
	if len(x) < 5 || len(y) < 5 {
		return shortNear(strings.Join(x, " "), strings.Join(y, " "))
	}
	m := map[string]bool{}
	n := map[string]bool{}
	for _, w := range x {
		m[w] = true
	}
	for _, w := range y {
		n[w] = true
	}
	in := 0
	for w := range m {
		if n[w] {
			in++
		}
	}
	return in*5 >= (len(m)+len(n)-in)*4
}
func shortNear(a, b string) bool {
	x, y := []rune(a), []rune(b)
	if len(x) < 6 || len(y) < 6 || len(x) > 40 || len(y) > 40 || len(x)-len(y) > 1 || len(y)-len(x) > 1 {
		return false
	}
	i, j, edits := 0, 0, 0
	for i < len(x) && j < len(y) {
		if x[i] == y[j] {
			i++
			j++
			continue
		}
		edits++
		if edits > 1 {
			return false
		}
		if len(x) > len(y) {
			i++
		} else if len(y) > len(x) {
			j++
		} else {
			i++
			j++
		}
	}
	edits += (len(x) - i) + (len(y) - j)
	return edits <= 1
}
func Duplicate(i Item, existing []Item) bool {
	for _, e := range existing {
		if Near(i.Prompt, e.Prompt) || Near(i.Reference, e.Reference) {
			return true
		}
	}
	return false
}
func Validate(id, passage, sourceSHA string, p Pair, existing []Item) (Item, *Drop) {
	i := Item{ID: id, Prompt: strings.TrimSpace(p.Question), Reference: strings.TrimSpace(p.Answer), SourceSHA: sourceSHA, Category: "facts"}
	if p.Kind == "name" || p.Kind == "number" {
		i.Category = "names_numbers"
	}
	reasons := []string{}
	if strings.TrimSpace(p.Evidence) == "" || !strings.Contains(passage, p.Evidence) {
		reasons = append(reasons, "evidence_not_verbatim")
	}
	if thinkingRE.MatchString(i.Reference) {
		reasons = append(reasons, "answer_contains_thinking_markup")
	}
	if len(words(i.Reference)) > 25 {
		reasons = append(reasons, "answer_over_25_words")
	}
	q := words(i.Prompt)
	if len(q) == 0 || len(words(i.Reference)) == 0 {
		reasons = append(reasons, "empty_question_or_answer")
	}
	for _, w := range q {
		if banned[w] {
			reasons = append(reasons, "question_mentions_source")
			break
		}
	}
	if len(q) > 0 && pronoun[q[0]] {
		reasons = append(reasons, "question_starts_pronoun")
	}
	switch p.Kind {
	case "name", "number", "date", "place", "cause", "description":
	default:
		reasons = append(reasons, "invalid_kind")
	}
	if Duplicate(i, existing) {
		reasons = append(reasons, "duplicate_or_near_duplicate")
	}
	if len(reasons) > 0 {
		return Item{}, &Drop{id, reasons}
	}
	return i, nil
}
func Render(template, id, passage string) (string, error) {
	if strings.Count(template, "{{source_id}}") != 1 || strings.Count(template, "{{passage}}") != 1 {
		return "", fmt.Errorf("invalid template placeholders")
	}
	return strings.ReplaceAll(strings.Replace(template, "{{source_id}}", id, 1), "{{passage}}", passage), nil
}

// Window retains a contiguous byte-for-byte UTF-8 prefix of <= 1500 words.
func Window(text string) string {
	starts := wordRE.FindAllStringIndex(text, 1501)
	if len(starts) <= 1500 {
		return text
	}
	end := starts[1500][0]
	for end > 0 && unicode.IsSpace(rune(text[end-1])) {
		end--
	}
	return text[:end]
}
func DecodePairs(data []byte) ([]Pair, error) {
	var obj struct {
		Pairs []Pair `json:"pairs"`
	}
	d := json.NewDecoder(strings.NewReader(string(data)))
	d.DisallowUnknownFields()
	if err := d.Decode(&obj); err != nil {
		return nil, err
	}
	var extra any
	if err := d.Decode(&extra); err != io.EOF {
		return nil, fmt.Errorf("invalid trailing JSON")
	}
	if obj.Pairs == nil || len(obj.Pairs) > 3 {
		return nil, fmt.Errorf("pairs must contain 0..3 items")
	}
	return obj.Pairs, nil
}
