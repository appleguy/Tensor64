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
