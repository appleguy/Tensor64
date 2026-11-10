package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"tensor64/curriculum-factory-v1/internal/factory"
	"tensor64/curriculum-factory-v1/internal/panel"
	"testing"
)

type fake struct {
	calls int
	fail  bool
}

func (f *fake) Invoke(_ context.Context, r factory.ModelRequest) (factory.ModelResult, error) {
	f.calls++
	if f.fail {
		return factory.ModelResult{}, errors.New("unknown effect")
	}
	return factory.ModelResult{Response: `{"pairs":[]}`, Endpoint: "test"}, nil
}
func TestIntentAndResume(t *testing.T) {
	root := t.TempDir()
	r := request{ID: "g1-123", Prompt: "test", PromptSHA: "p"}
	f := &fake{}
	if e := execute(root, "set", r, f); e != nil {
		t.Fatal(e)
	}
	if e := execute(root, "set", r, f); e != nil || f.calls != 1 {
		t.Fatal(e, f.calls)
	}
	r.ID = "g1-124"
	f.fail = true
	if execute(root, "set", r, f) == nil {
		t.Fatal("expected error")
	}
	f.fail = false
	if execute(root, "set", r, f) == nil || f.calls != 2 {
		t.Fatal("unknown effect replayed")
	}
	if _, e := os.Stat(filepath.Join(root, "units", r.ID, "held.json")); e != nil {
		t.Fatal(e)
	}
}

func TestSecondWindowOffsetsAndBoundaries(t *testing.T) {
	text := strings.Repeat("éword ", 1600)
	w, start, end := secondWindow(text)
	if start != len(panel.Window(text)) || end != start+len(w) || text[start:end] != w || len(strings.Fields(w)) != 100 {
		t.Fatal(start, end, len(strings.Fields(w)))
	}
	if w, _, _ := secondWindow(strings.Repeat("word ", 1000)); w != "" {
		t.Fatal("overlapping second window")
	}
	text = strings.Repeat("word ", 3200)
	w, start, end = secondWindow(text)
	if start != len(panel.Window(text)) || end != start+len(w) || len(strings.Fields(w)) != 1500 {
		t.Fatal(start, end, len(strings.Fields(w)))
	}
}
