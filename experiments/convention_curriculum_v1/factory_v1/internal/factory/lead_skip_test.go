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

func TestLeadAuditNote(t *testing.T) {
	path := filepath.Join(t.TempDir(), "notes.tsv")
	if err := os.WriteFile(path, []byte("g1-1\tAsk about lodestone; no healing claims.\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("T64_QA_NOTE_FILE", path)
	if got, err := leadAuditNote("g1-1"); err != nil || got != "Ask about lodestone; no healing claims." {
		t.Fatalf("got %q, %v", got, err)
	}
	if got, err := leadAuditNote("g1-2"); err != nil || got != "" {
		t.Fatalf("got %q, %v", got, err)
	}
}

func TestLeadAuditSuperseded(t *testing.T) {
	path := filepath.Join(t.TempDir(), "superseded.tsv")
	if err := os.WriteFile(path, []byte("g1-1\t/q/redo/run\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("T64_QA_SUPERSEDED_FILE", path)
	if got, err := leadAuditSuperseded("g1-1", "/q/shard1-w2/run"); err != nil || got != "/q/redo/run" {
		t.Fatalf("got %q, %v", got, err)
	}
	if got, _ := leadAuditSuperseded("g1-1", "/q/redo/run/"); got != "" {
		t.Fatalf("replacement root excluded itself: %q", got)
	}
	if got, _ := leadAuditSuperseded("g1-2", "/q/shard1-w2/run"); got != "" {
		t.Fatalf("unlisted unit superseded: %q", got)
	}
}
