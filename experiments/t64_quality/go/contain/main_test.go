package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func words(prefix string, n int) []string {
	w := make([]string, n)
	for i := range w {
		w[i] = fmt.Sprintf("%s%d", prefix, i)
	}
	return w
}

func writeJSONL(t *testing.T, path string, rows []row) {
	t.Helper()
	var sb strings.Builder
	for _, r := range rows {
		b, _ := json.Marshal(r)
		sb.Write(b)
		sb.WriteByte('\n')
	}
	if err := os.WriteFile(path, []byte(sb.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}

// naive polynomial hash of one window, the definition the rolling update must reproduce
func naive(w []string) uint64 {
	var h uint64
	for _, x := range w {
		h = h*P + wordHash(x)
	}
	return h
}

func collect(text string) []uint64 {
	var out []uint64
	shingles(text, func(h uint64) { out = append(out, h) })
	return out
}

func TestRollingHashEqualsNaivePerWindow(t *testing.T) {
	w := words("w", 60)
	got := collect(strings.Join(w, " "))
	if len(got) != 60-n+1 {
		t.Fatalf("windows %d want %d", len(got), 60-n+1)
	}
	for i, h := range got {
		if want := naive(w[i : i+n]); h != want {
			t.Fatalf("window %d: rolling %x naive %x", i, h, want)
		}
	}
}

func TestShortTextHasNoShingles(t *testing.T) {
	if got := collect(strings.Join(words("a", n-1), " ")); len(got) != 0 {
		t.Fatalf("got %d shingles for %d words", len(got), n-1)
	}
	if got := collect(strings.Join(words("a", n), " ")); len(got) != 1 {
		t.Fatalf("got %d shingles for exactly %d words", len(got), n)
	}
}

func TestCaseAndWhitespaceDoNotChangeShingles(t *testing.T) {
	a := collect("The quick Brown fox jumps over the lazy dog and then runs far away from here")
	b := collect("the  QUICK brown\nfox\tjumps over THE lazy dog and then runs far away from   here ")
	if len(a) == 0 || len(a) != len(b) {
		t.Fatalf("lengths %d %d", len(a), len(b))
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("window %d differs", i)
		}
	}
}

func setup(t *testing.T, inRows map[string][]row, ref []row) (string, []string) {
	t.Helper()
	dir := t.TempDir()
	in := filepath.Join(dir, "in")
	if err := os.Mkdir(in, 0o755); err != nil {
		t.Fatal(err)
	}
	for dom, rows := range inRows {
		writeJSONL(t, filepath.Join(in, "stageB_"+dom+".jsonl"), rows)
	}
	refPath := filepath.Join(dir, "ref.jsonl")
	writeJSONL(t, refPath, ref)
	return in, []string{refPath}
}

func byID(docs []docRec) map[string]docRec {
	m := map[string]docRec{}
	for _, d := range docs {
		m[d.ID] = d
	}
	return m
}

func TestSelfContainmentIsComplete(t *testing.T) {
	a := strings.Join(words("a", 100), " ")
	b := strings.Join(words("b", 100), " ")
	in, refs := setup(t, map[string][]row{"books": {{ID: "A", Text: a}}, "qa": {{ID: "B", Text: b}}}, []row{{ID: "r", Text: a}})
	d := byID(run(in, refs, 2))
	if d["A"].Total != 88 || d["A"].Matched != 88 || d["A"].Frac != 1 || d["A"].Domain != "books" {
		t.Fatalf("A: %+v", d["A"])
	}
	if d["B"].Matched != 0 || d["B"].FirstRef != "" {
		t.Fatalf("B: %+v", d["B"])
	}
	if !strings.HasPrefix(d["A"].FirstRef, "ref.jsonl:1 (88)") {
		t.Fatalf("first ref %q", d["A"].FirstRef)
	}
}

func TestShortExcerptInsideLongerReferenceIsFound(t *testing.T) {
	// 30-word excerpt of the input sits inside a longer reference document: 30-13+1 = 18 shared windows
	a := words("a", 100)
	long := append(append(words("x", 200), a[40:70]...), words("y", 200)...)
	in, refs := setup(t, map[string][]row{"books": {{ID: "A", Text: strings.Join(a, " ")}}}, []row{{ID: "r", Text: strings.Join(long, " ")}})
	d := byID(run(in, refs, 1))
	if d["A"].Matched != 18 {
		t.Fatalf("matched %d want 18", d["A"].Matched)
	}
}

func TestRepeatedPhraseCountsDistinctShinglesOnce(t *testing.T) {
	phrase := strings.Join(words("p", n), " ")
	text := phrase + " " + phrase + " " + phrase
	in, refs := setup(t, map[string][]row{"books": {{ID: "A", Text: text}}}, []row{{ID: "r", Text: phrase}})
	d := byID(run(in, refs, 1))
	// windows over the tripled text: 3n-n+1 total, of which the n rotations of the phrase are distinct
	if d["A"].Total != n || d["A"].Matched != 1 {
		t.Fatalf("total %d matched %d", d["A"].Total, d["A"].Matched)
	}
}

func TestSharedShingleCreditsEveryOwner(t *testing.T) {
	s := strings.Join(words("s", n), " ")
	in, refs := setup(t, map[string][]row{"books": {{ID: "A", Text: s}, {ID: "B", Text: s}}}, []row{{ID: "r", Text: s}})
	d := byID(run(in, refs, 1))
	if d["A"].Matched != 1 || d["B"].Matched != 1 {
		t.Fatalf("A %+v B %+v", d["A"], d["B"])
	}
}

func TestWorkerCountDoesNotChangeResult(t *testing.T) {
	dir := t.TempDir()
	in := filepath.Join(dir, "in")
	_ = os.Mkdir(in, 0o755)
	a := strings.Join(words("a", 200), " ")
	writeJSONL(t, filepath.Join(in, "stageB_books.jsonl"), []row{{ID: "A", Text: a}})
	var refs []string
	for i := 0; i < 5; i++ {
		p := filepath.Join(dir, fmt.Sprintf("ref%d.jsonl", i))
		writeJSONL(t, p, []row{{ID: "r", Text: strings.Join(words("a", 200)[i*20:i*20+60], " ")}})
		refs = append(refs, p)
	}
	one := run(in, refs, 1)[0]
	many := run(in, refs, 5)[0]
	if one.Matched != many.Matched || one.Matched == 0 {
		t.Fatalf("1 worker %d, 5 workers %d", one.Matched, many.Matched)
	}
}
