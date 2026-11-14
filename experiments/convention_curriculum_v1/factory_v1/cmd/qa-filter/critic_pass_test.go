package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestBindAcceptedRejectsAmbiguityAndDrift(t *testing.T) {
	sha := strings.Repeat("a", 64)
	base := `{"drafts":{"candidates":[{"candidate_id":"c","candidate_sha256":"` + sha + `","messages":[{"role":"user","content":"Question?"},{"role":"assistant","content":"Answer."}]}]},"reviews":[{"candidate_id":"c","candidate_sha256":"` + sha + `","verdict":"accept"}]}`
	for _, tc := range []struct {
		name, data string
		valid      bool
	}{
		{"bound", base, true},
		{"changed digest", strings.Replace(base, sha, strings.Repeat("b", 64), 1), false},
		{"missing candidate", strings.Replace(base, `"candidate_id":"c"`, `"candidate_id":"other"`, 1), false},
		{"duplicate candidate", strings.Replace(base, `}]},"reviews"`, `},{"candidate_id":"c","candidate_sha256":"`+sha+`"}]},"reviews"`, 1), false},
		{"conflicting reviews", strings.Replace(base, `"verdict":"accept"}]`, `"verdict":"accept"},{"candidate_id":"c","candidate_sha256":"`+sha+`","verdict":"reject"}]`, 1), false},
		{"bad digest", strings.ReplaceAll(base, sha, "not-a-digest"), false},
		{"empty question", strings.Replace(base, "Question?", " ", 1), false},
		{"empty answer", strings.Replace(base, "Answer.", " ", 1), false},
		{"wrong role", strings.Replace(base, `"role":"assistant"`, `"role":"system"`, 1), false},
		{"tab in ID", strings.ReplaceAll(base, `"candidate_id":"c"`, `"candidate_id":"c\tbad"`), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var b bundle
			if err := json.Unmarshal([]byte(tc.data), &b); err != nil {
				t.Fatal(err)
			}
			_, err := bindAccepted(b)
			if (err == nil) != tc.valid {
				t.Fatalf("valid=%v err=%v", tc.valid, err)
			}
		})
	}
}

func TestCriticPassSelection(t *testing.T) {
	d := t.TempDir()
	old := filepath.Join(d, "reviewed-v0.json")
	if err := os.WriteFile(old, []byte(`{}`), 0600); err != nil {
		t.Fatal(err)
	}
	if p, e := selectedReviewed(d, true); e != nil || p != "" {
		t.Fatal(p, e)
	}
	if p, e := selectedReviewed(d, false); e != nil || p != old {
		t.Fatal(p, e)
	}
	fresh := filepath.Join(d, "qa-critic-reviewed.json")
	if err := os.WriteFile(fresh, []byte(`{}`), 0600); err != nil {
		t.Fatal(err)
	}
	if p, e := selectedReviewed(d, true); e != nil || p != fresh {
		t.Fatal(p, e)
	}
}
