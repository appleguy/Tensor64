package main

import (
	"context"
	"errors"
	"tensor64/curriculum-factory-v1/internal/factory"
	"tensor64/curriculum-factory-v1/internal/panel"
	"testing"
)

type fake struct {
	calls int
	fail  bool
}

func (f *fake) Invoke(_ context.Context, _ factory.ModelRequest) (factory.ModelResult, error) {
	f.calls++
	if f.fail {
		return factory.ModelResult{}, errors.New("unknown")
	}
	return factory.ModelResult{Response: `{"entailed":true,"answerable":true,"meaningful":true,"reason":"supported"}`}, nil
}
func TestVerdictAndResume(t *testing.T) {
	for _, s := range []string{`{"entailed":true}`, `{"entailed":true,"answerable":true,"reason":"ok"}`, `{"entailed":true,"answerable":true,"reason":"ok"} junk`, `{"entailed":true,"answerable":true,"reason":"ok","extra":1}`} {
		if _, e := parseVerdict(s); e == nil {
			t.Fatal(s)
		}
	}
	v, err := parseVerdict(`{"entailed":true,"answerable":true,"meaningful":false,"reason":"page title"}`)
	if err != nil || v.Meaningful == nil || *v.Meaningful {
		t.Fatal("expected meaningful=false", err)
	}
	c := candidate{Item: panel.Item{ID: "g1-123-01", Reference: "Paris"}, Question: "Where?", Context: "In Paris.", Evidence: "Paris"}
	r := t.TempDir()
	f := &fake{}
	if e := review(r, "in", c, []byte("row"), f); e != nil {
		t.Fatal(e)
	}
	if e := review(r, "later-snapshot", c, []byte("row"), f); e != nil || f.calls != 1 {
		t.Fatal(e, f.calls)
	}
	c.ID = "g1-123-02"
	f.fail = true
	if review(r, "in", c, []byte("row"), f) == nil {
		t.Fatal("expected failure")
	}
	f.fail = false
	if review(r, "in", c, []byte("row"), f) == nil || f.calls != 2 {
		t.Fatal("unknown effect replayed")
	}
}
