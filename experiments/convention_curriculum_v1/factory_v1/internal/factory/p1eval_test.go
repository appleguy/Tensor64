package factory

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestP1EvalSourceBinding(t *testing.T) {
	root := t.TempDir()
	text := strings.Repeat("original text ", 20)
	d := map[string]any{"doc_id": "d1", "role": "eval", "split": "EVAL", "source_family": "webdomain:example.com", "topic_class": "science_nature_stable_knowledge", "sha256": shaText(text), "exclusion": nil, "rights": map[string]any{"status": "not_flagged_by_pinned_gate"}, "original_utf8": map[string]any{"offset": 0, "length": len(text)}}
	raw, _ := json.Marshal(d)
	raw = append(raw, '\n')
	receipt := "pinned receipt"
	for name, body := range map[string]string{"EVAL.jsonl": string(raw), "EVAL.utf8.bin": text, "receipt.json": receipt} {
		if err := os.WriteFile(filepath.Join(root, name), []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
	}
	c, err := loadP1Eval(root, shaText(receipt), shaText(string(raw)))
	if err != nil {
		t.Fatal(err)
	}
	s := c.Sources[0]
	if s.Role != "selection" || s.ApprovedForTraining || s.P2 != nil || s.P1Eval == nil {
		t.Fatalf("invalid evaluation isolation: %+v", s)
	}
	check := func(s Source) error {
		return verifyP1EvalSources([]Source{s}, root, shaText(receipt), shaText(string(raw)))
	}
	if err = check(s); err != nil {
		t.Fatal(err)
	}
	for _, mutate := range []func(*Source){func(s *Source) { s.Text = "tampered" }, func(s *Source) { s.ApprovedForTraining = true }, func(s *Source) { s.Role = "train" }, func(s *Source) { s.P1Eval.DocumentOffset++ }} {
		bad := s
		b := *s.P1Eval
		bad.P1Eval = &b
		mutate(&bad)
		if check(bad) == nil {
			t.Fatal("altered binding accepted")
		}
	}
	if err = os.WriteFile(filepath.Join(root, "EVAL.utf8.bin"), []byte(strings.Repeat("x", len(text))), 0600); err != nil {
		t.Fatal(err)
	}
	if check(s) == nil {
		t.Fatal("altered bytes accepted")
	}
}
