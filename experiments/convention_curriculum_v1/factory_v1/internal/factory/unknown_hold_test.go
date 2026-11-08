package factory

import (
	"os"
	"path/filepath"
	"testing"
)

func TestUnknownHoldDetailsPreservesJournal(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "units", "u", "neutral", "calls", "critic")
	if err := os.MkdirAll(filepath.Join(dir, "nar-receipt"), 0700); err != nil {
		t.Fatal(err)
	}
	intent := filepath.Join(dir, "intent.json")
	if err := os.WriteFile(intent, []byte("intent"), 0600); err != nil {
		t.Fatal(err)
	}
	journal := filepath.Join(dir, "nar-receipt", "receipt.jsonl")
	raw := []byte("{\"threadId\":\"thread-1\"}\n{\"threadId\":\"thread-1\"}\n{\"threadId\":\"thread-2\"}\n")
	if err := os.WriteFile(journal, raw, 0600); err != nil {
		t.Fatal(err)
	}
	holds, err := unknownHoldDetails(root, []string{intent})
	if err != nil {
		t.Fatal(err)
	}
	if len(holds) != 1 || holds[0].IntentPath != "units/u/neutral/calls/critic/intent.json" || holds[0].Reason == "" || len(holds[0].ThreadIDs) != 2 || holds[0].ThreadIDs[0] != "thread-1" {
		t.Fatalf("bad hold: %+v", holds)
	}
	after, err := os.ReadFile(journal)
	if err != nil || string(after) != string(raw) {
		t.Fatalf("journal modified: %v", err)
	}
	if _, err := unknownHoldDetails(root, []string{filepath.Join(root, "..", "outside")}); err == nil {
		t.Fatal("outside intent accepted")
	}
}
