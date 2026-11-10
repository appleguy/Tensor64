package main

import (
	"encoding/json"
	"testing"
)

func TestSourceBlocks(t *testing.T) {
	s, err := source("intro\n<<<\nA story.\n>>>\nrules\n<<<\nFacts.\n>>>\nend")
	if err != nil || s != "A story.\n\nFacts." {
		t.Fatalf("%q %v", s, err)
	}
	if _, err := source("no block"); err == nil {
		t.Fatal("prompt without source accepted")
	}
}

func TestParseReviews(t *testing.T) {
	cs := []candidate{{CandidateID: "u-01", CandidateSHA: "h1"}}
	ok := map[string]bool{}
	for _, k := range checks {
		ok[k] = true
	}
	good := review{CandidateID: "u-01", CandidateSHA: "h1", Verdict: "accept", Checks: ok, Scores: map[string]int{"correctness": 4, "coherence": 3, "usefulness": 3, "voice": 3}, Defects: []string{}}
	b, _ := json.Marshal(map[string]any{"reviews": []review{good}})
	if _, err := parseReviews("```json\n"+string(b)+"\n```", cs); err != nil {
		t.Fatal(err)
	}
	bad := good
	bad.Scores = map[string]int{"correctness": 2, "coherence": 3, "usefulness": 3, "voice": 3}
	b, _ = json.Marshal(map[string]any{"reviews": []review{bad}})
	if _, err := parseReviews(string(b), cs); err == nil {
		t.Fatal("accept with a low score accepted")
	}
	stale := good
	stale.CandidateSHA = "other"
	b, _ = json.Marshal(map[string]any{"reviews": []review{stale}})
	if _, err := parseReviews(string(b), cs); err == nil {
		t.Fatal("stale hash accepted")
	}
}
