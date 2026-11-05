package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestWriteOnce(t *testing.T) {
	p := filepath.Join(t.TempDir(), "raw.json")
	if e := writeNew(p, []byte("original")); e != nil {
		t.Fatal(e)
	}
	if e := writeNew(p, []byte("overwrite")); e == nil {
		t.Fatal("overwrote raw draft")
	}
	b, e := os.ReadFile(p)
	if e != nil || string(b) != "original" {
		t.Fatal("raw draft changed")
	}
}
func TestProvenanceValidation(t *testing.T) {
	ss := []Source{{ID: "a"}, {ID: "b"}}
	for _, raw := range []string{`{"pairs":[{"source_id":"a","neutral":"x","ultra":"y"}]}`, `{"pairs":[{"source_id":"a","neutral":"x","ultra":"y"},{"source_id":"a","neutral":"x","ultra":"y"}]}`, `{"pairs":[{"source_id":"a","neutral":"","ultra":"y"},{"source_id":"b","neutral":"x","ultra":"y"}]}`} {
		if _, e := validate([]byte(raw), ss); e == nil {
			t.Fatal("accepted missing/duplicate/empty provenance")
		}
	}
}
