package factory

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"testing"
)

func TestCallBudgetCountsUnknownIntents(t *testing.T) {
	root := t.TempDir()
	for _, max := range []int{0, 401} {
		if checkCallBudget(root, max) == nil {
			t.Fatalf("invalid max %d", max)
		}
	}
	if err := checkCallBudget(root, 1); err != nil {
		t.Fatal(err)
	}
	dir := filepath.Join(root, "units", "u", "calls", "one")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "intent.json"), []byte("{}"), 0600); err != nil {
		t.Fatal(err)
	}
	if checkCallBudget(root, 1) == nil {
		t.Fatal("unknown intent must consume budget")
	}
	if err := checkCallBudget(root, 2); err != nil {
		t.Fatal(err)
	}
}

func TestRootQANullParentPreservesOriginal(t *testing.T) {
	p := filepath.Join(t.TempDir(), "response.json")
	raw := []byte(`{"records":[{"candidate_id":"x"}]}`)
	if err := os.WriteFile(p, raw, 0600); err != nil {
		t.Fatal(err)
	}
	out, err := normalizeMissingQAParent(p)
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(b, []byte(`"parent_candidate_id":null`)) {
		t.Fatal(string(b))
	}
	original, _ := os.ReadFile(p)
	if !bytes.Equal(raw, original) {
		t.Fatal("original mutated")
	}
	if again, err := normalizeMissingQAParent(p); err != nil || again != out {
		t.Fatal(again, err)
	}
}

func TestRepairableOutputErrorIsNarrow(t *testing.T) {
	for _, msg := range []string{"invalid JSON at line 1", "fabricated evidence quote", "record schema mismatch or untrusted metadata injection"} {
		if !repairableOutputError(errors.New(msg)) {
			t.Fatal(msg)
		}
	}
	for _, msg := range []string{"rate limit 429", "unknown effect", "disk full", "invalid model receipt"} {
		if repairableOutputError(errors.New(msg)) {
			t.Fatal(msg)
		}
	}
}

func TestUnknownCallIntentsAreNotRemoved(t *testing.T) {
	root := t.TempDir()
	for _, name := range []string{"unknown", "complete"} {
		dir := filepath.Join(root, name)
		if err := os.MkdirAll(dir, 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "intent.json"), []byte("{}"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(root, "complete", "receipt.json"), []byte("{}"), 0600); err != nil {
		t.Fatal(err)
	}
	rows, err := unknownCallIntents(root)
	if err != nil {
		t.Fatal(err)
	}
	if len(rows) != 1 || rows[0] != filepath.Join(root, "unknown", "intent.json") {
		t.Fatalf("%v", rows)
	}
	if _, err := os.Stat(rows[0]); err != nil {
		t.Fatal(err)
	}
}

func TestRenewableBudgetCountsNewIntentsOnly(t *testing.T) {
	root := t.TempDir()
	for _, name := range []string{"before", "during"} {
		dir := filepath.Join(root, "units", name)
		if err := os.MkdirAll(dir, 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "intent.json"), []byte("{}"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	if checkCallBudgetMode(root, 1, true, 1) == nil {
		t.Fatal("new intent must exhaust invocation budget")
	}
	if err := checkCallBudgetMode(root, 1, true, 2); err != nil {
		t.Fatal(err)
	}
	if checkCallBudgetMode(root, 1, false, 2) == nil {
		t.Fatal("default lifetime budget must count prior intents")
	}
	if checkCallBudgetMode(root, 1, true, 3) == nil {
		t.Fatal("decreased count must fail")
	}
}

func TestUniqueNBSPQuoteDoesNotAlterContent(t *testing.T) {
	got, ok := uniqueNBSPQuote("before alpha\u00a0beta after", "alpha beta")
	if !ok || got != "alpha\u00a0beta" {
		t.Fatal(got, ok)
	}
	if _, ok := uniqueNBSPQuote("alpha\u00a0beta and alpha beta", "alpha beta"); ok {
		t.Fatal("ambiguous quote accepted")
	}
	if _, ok := uniqueNBSPQuote("alpha\u00a0gamma", "alpha beta"); ok {
		t.Fatal("fabricated quote accepted")
	}
}

func TestNormalizeEvidenceSpacesKeepsRawAndRequiresSource(t *testing.T) {
	p := filepath.Join(t.TempDir(), "response.json")
	raw := []byte(`{"records":[{"evidence":[{"source_id":"p2","quote":"alpha beta","target_span":"answer"}]}]}`)
	if err := os.WriteFile(p, raw, 0600); err != nil {
		t.Fatal(err)
	}
	unchanged, err := normalizeEvidenceSpaces(p, "other", "alpha\u00a0beta")
	if err != nil || unchanged != p {
		t.Fatal(unchanged, err)
	}
	derived, err := normalizeEvidenceSpaces(p, "p2", "alpha\u00a0beta")
	if err != nil || derived == p {
		t.Fatal(derived, err)
	}
	body, err := os.ReadFile(derived)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(body, []byte("alpha\u00a0beta")) {
		t.Fatal(string(body))
	}
	original, err := os.ReadFile(p)
	if err != nil || !bytes.Equal(raw, original) {
		t.Fatal("raw response changed", err)
	}
}

func TestUniqueQuoteRestoresSourceCase(t *testing.T) {
	got, ok := uniqueNBSPQuote("Human trafficking exists", "Human Trafficking exists")
	if !ok || got != "Human trafficking exists" {
		t.Fatal(got, ok)
	}
	if _, ok := uniqueNBSPQuote("Word word", "WORD"); ok {
		t.Fatal("ambiguous case match")
	}
}
