package main

import (
	"os"
	"path/filepath"
	"testing"
)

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
