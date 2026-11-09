package factory

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLeadAuditSkip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "skip.tsv")
	if err := os.WriteFile(path, []byte("g1-1\tmedical\ng1-2\tcode manual\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("T64_QA_SKIP_FILE", path)
	if got, err := leadAuditSkip("g1-2"); err != nil || got != "code manual" {
		t.Fatalf("got %q, %v", got, err)
	}
	if got, err := leadAuditSkip("g1-3"); err != nil || got != "" {
		t.Fatalf("got %q, %v", got, err)
	}
	t.Setenv("T64_QA_SKIP_FILE", "")
	if got, _ := leadAuditSkip("g1-1"); got != "" {
		t.Fatalf("unset file still skipped: %q", got)
	}
}
