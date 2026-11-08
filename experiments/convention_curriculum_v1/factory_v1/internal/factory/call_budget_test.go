package factory

import (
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
