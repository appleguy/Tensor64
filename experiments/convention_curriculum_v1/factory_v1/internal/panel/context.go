package panel

import (
	"errors"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

var boilerplate = regexp.MustCompile(`(?i)^\s*(?:navigation|jump to:|click here|log in|sign in|subscribe|privacy policy|terms of use|cookie policy|all rights reserved|menu)(?:\b|\s|:|$)`)

// Context keeps only whole, original sentences containing the exact evidence.
// Lines identified as navigation are removed before locating evidence. If the
// evidence itself is in a removed line or cannot fit, the candidate is held.
func Context(passage, evidence string) (string, error) {
	if evidence == "" || !strings.Contains(passage, evidence) {
		return "", errors.New("evidence_not_verbatim")
	}
	lines := strings.SplitAfter(passage, "\n")
	kept := make([]string, 0, len(lines))
	for _, line := range lines {
		if !boilerplate.MatchString(line) {
			kept = append(kept, line)
		}
	}
	clean := strings.Join(kept, "")
	pos := strings.Index(clean, evidence)
	if pos < 0 {
		return "", errors.New("evidence_in_boilerplate")
	}
	endEvidence := pos + len(evidence)
	// Newline and terminal punctuation followed by whitespace are deterministic
	// sentence boundaries. Never change bytes within the retained evidence.
	starts := []int{0}
	for i := 0; i < len(clean); {
		r, n := utf8.DecodeRuneInString(clean[i:])
		next := i + n
		boundary := r == '\n'
		if r == '.' || r == '!' || r == '?' {
			if next == len(clean) {
				boundary = true
			} else {
				rr, _ := utf8.DecodeRuneInString(clean[next:])
				boundary = unicode.IsSpace(rr)
			}
		}
		if boundary && next < len(clean) {
			starts = append(starts, next)
		}
		i = next
	}
	starts = append(starts, len(clean))
	begin, end := 0, len(clean)
	for i := 0; i < len(starts)-1; i++ {
		if starts[i] <= pos && pos < starts[i+1] {
			begin = starts[i]
		}
		if starts[i] < endEvidence && endEvidence <= starts[i+1] {
			end = starts[i+1]
			break
		}
	}
	window := strings.TrimSpace(clean[begin:end])
	if !strings.Contains(window, evidence) {
		return "", errors.New("evidence_lost_from_window")
	}
	if len(words(window)) > 120 {
		return "", errors.New("window_over_120_words")
	}
	if len(words(window)) == 0 {
		return "", errors.New("empty_window")
	}
	return window, nil
}

// UserContent is the text of a USER turn; the caller must add the native
// BOS/USER/EOT/ASSISTANT controls, as in g2b_sft_design/templates.py.
func UserContent(context, question string) string {
	return "Context:\n" + context + "\n\nQuestion: " + strings.TrimSpace(question)
}
