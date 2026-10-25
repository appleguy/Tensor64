package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func cfgShingle(k int) config { return config{Mode: "shingle", N: k, Norm: "ws"} }

func cfgExact() config { return exactConfig() }

// scan builds the input and reference files and runs the chosen configuration.
func scan(t *testing.T, cfg config, in map[string][]row, ref []row, workers int) map[string]docRec {
	t.Helper()
	dir, refs := setup(t, in, ref)
	return byID(runCfg(dir, refs, workers, cfg))
}

func TestShingleLengthOptionChangesWindowSize(t *testing.T) {
	// a 10-word excerpt of the input sits in a longer reference doc: 10-8+1 = 3 shared 8-word windows, 0 shared 13-word windows
	a := words("a", 40)
	ref := append(append(words("x", 30), a[5:15]...), words("y", 30)...)
	in := map[string][]row{"qa": {{ID: "A", Text: strings.Join(a, " ")}}}
	r := []row{{ID: "r", Text: strings.Join(ref, " ")}}
	d8 := scan(t, cfgShingle(8), in, r, 1)["A"]
	if d8.Total != 40-8+1 || d8.Matched != 3 {
		t.Fatalf("8-word windows: total %d matched %d, want %d and 3", d8.Total, d8.Matched, 40-8+1)
	}
	d13 := scan(t, cfgShingle(13), in, r, 1)["A"]
	if d13.Total != 40-13+1 || d13.Matched != 0 {
		t.Fatalf("13-word windows: total %d matched %d, want %d and 0", d13.Total, d13.Matched, 40-13+1)
	}
}

func TestDefaultRunIsThirteenWordShingles(t *testing.T) {
	a := strings.Join(words("a", 20), " ")
	in := map[string][]row{"qa": {{ID: "A", Text: a}}}
	d := scan(t, defaultConfig(), in, []row{{ID: "r", Text: a}}, 1)["A"]
	if defaultConfig().N != 13 || d.Total != 8 || d.Matched != 8 {
		t.Fatalf("default config %+v, doc %+v", defaultConfig(), d)
	}
}

func TestAlnumNormalizationIgnoresPunctuationAndCase(t *testing.T) {
	got := strings.Join(normWords("Hello, WORLD! It's “fine”.", "alnum"), "|")
	if got != "hello|world|it|s|fine" {
		t.Fatalf("alnum words %q", got)
	}
	if got := strings.Join(normWords("Hello, WORLD!  It's", "ws"), "|"); got != "hello,|world!|it's" {
		t.Fatalf("ws words %q", got)
	}
}

func TestExactFindsShortSentenceDespitePunctuationAndCase(t *testing.T) {
	// a 6-word item (shorter than the 8-word prefix) inside a long reference doc written with different punctuation
	item := "The cat sat on the mat."
	long := strings.Join(words("x", 50), " ") + " the CAT sat, on the mat! " + strings.Join(words("y", 50), " ")
	d := scan(t, cfgExact(), map[string][]row{"blimp": {{ID: "hit", Text: item}, {ID: "miss", Text: "The cat sat on a mat."}}},
		[]row{{ID: "r", Text: long}}, 1)
	if d["hit"].Total != 1 || d["hit"].Matched != 1 || d["hit"].Frac != 1 || !strings.HasPrefix(d["hit"].FirstRef, "ref.jsonl:1 (1)") {
		t.Fatalf("hit: %+v", d["hit"])
	}
	if d["miss"].Total != 1 || d["miss"].Matched != 0 || d["miss"].FirstRef != "" {
		t.Fatalf("miss: %+v", d["miss"])
	}
}

func TestExactNeedsTheWholeStringNotJustThePrefix(t *testing.T) {
	// 12-word item; the reference holds its first 8 words and then something else, so the prefix hits but the string does not
	item := words("w", 12)
	ref := append(append([]string{}, item[:8]...), words("z", 12)...)
	// a second reference doc holds the full item in the middle of other text
	full := append(append(words("p", 5), item...), words("q", 5)...)
	in := map[string][]row{"qa": {{ID: "A", Text: strings.Join(item, " ")}}}
	prefixOnly := scan(t, cfgExact(), in, []row{{ID: "r", Text: strings.Join(ref, " ")}}, 1)["A"]
	if prefixOnly.Matched != 0 {
		t.Fatalf("prefix-only reference must not match: %+v", prefixOnly)
	}
	whole := scan(t, cfgExact(), in, []row{{ID: "r", Text: strings.Join(full, " ")}}, 1)["A"]
	if whole.Matched != 1 {
		t.Fatalf("whole string present must match: %+v", whole)
	}
}

func TestExactEveryItemLengthOneToTwenty(t *testing.T) {
	cfg := cfgExact()
	cfg.MinWords = 1
	var items []row
	var refText []string
	for L := 1; L <= 20; L++ {
		w := words(fmt.Sprintf("L%02dw", L), L)
		items = append(items, row{ID: fmt.Sprintf("len%02d", L), Text: strings.Join(w, " ")})
		refText = append(refText, strings.Join(w, " "), "sep")
	}
	// one item that is absent for each length: same words with the last word swapped
	for L := 1; L <= 20; L++ {
		w := words(fmt.Sprintf("L%02dw", L), L)
		w[L-1] = "swapped"
		items = append(items, row{ID: fmt.Sprintf("bad%02d", L), Text: strings.Join(w, " ")})
	}
	d := scan(t, cfg, map[string][]row{"x": items}, []row{{ID: "r", Text: strings.Join(refText, " ")}}, 2)
	for L := 1; L <= 20; L++ {
		if got := d[fmt.Sprintf("len%02d", L)].Matched; got != 1 {
			t.Errorf("length %d present item matched %d", L, got)
		}
		if got := d[fmt.Sprintf("bad%02d", L)].Matched; got != 0 {
			t.Errorf("length %d swapped item matched %d", L, got)
		}
	}
}

func TestExactMinWordsSkipsTinyItems(t *testing.T) {
	in := map[string][]row{"x": {{ID: "tiny", Text: "yes it is"}, {ID: "ok", Text: "yes it is so"}}}
	ref := []row{{ID: "r", Text: "well yes it is so indeed"}}
	d := scan(t, cfgExact(), in, ref, 1) // default MinWords 4
	if d["tiny"].Total != 0 || d["tiny"].Matched != 0 {
		t.Fatalf("tiny must be skipped: %+v", d["tiny"])
	}
	if d["ok"].Total != 1 || d["ok"].Matched != 1 {
		t.Fatalf("ok: %+v", d["ok"])
	}
	cfg := cfgExact()
	cfg.MinWords = 3
	if got := scan(t, cfg, in, ref, 1)["tiny"]; got.Total != 1 || got.Matched != 1 {
		t.Fatalf("min-words 3 must scan tiny: %+v", got)
	}
}

func TestExactCountsOccurrencesAndCreditsEveryOwner(t *testing.T) {
	item := strings.Join(words("s", 9), " ")
	in := map[string][]row{"x": {{ID: "A", Text: item}, {ID: "B", Text: strings.ToUpper(item)}}}
	ref := []row{{ID: "r1", Text: item + " gap " + item + " gap " + item}}
	d := scan(t, cfgExact(), in, ref, 1)
	for _, id := range []string{"A", "B"} {
		if d[id].Matched != 1 || d[id].FirstRef != "ref.jsonl:1 (3)" {
			t.Fatalf("%s: %+v", id, d[id])
		}
	}
}

func TestExactEmptyAndPunctuationOnlyItemsAreNotScanned(t *testing.T) {
	cfg := cfgExact()
	cfg.MinWords = 0
	d := scan(t, cfg, map[string][]row{"x": {{ID: "empty", Text: ""}, {ID: "punct", Text: "?! ... --"}}},
		[]row{{ID: "r", Text: "anything here at all ? ! ..."}}, 1)
	if d["empty"].Total != 0 || d["punct"].Total != 0 || d["empty"].Matched+d["punct"].Matched != 0 {
		t.Fatalf("empty %+v punct %+v", d["empty"], d["punct"])
	}
}

func TestExactResultIsIndependentOfWorkerCountAndFileOrder(t *testing.T) {
	dir := t.TempDir()
	in := filepath.Join(dir, "in")
	_ = os.Mkdir(in, 0o755)
	item := strings.Join(words("q", 10), " ")
	writeJSONL(t, filepath.Join(in, "stageB_x.jsonl"), []row{{ID: "A", Text: item}})
	var refs []string
	for i := 0; i < 6; i++ {
		p := filepath.Join(dir, fmt.Sprintf("ref%d.jsonl", i))
		text := "no match here at all"
		if i%2 == 1 { // refs 1, 3, 5 hold the item, on different lines
			text = "pre " + item + " post"
		}
		writeJSONL(t, p, []row{{ID: "pad", Text: "pad"}, {ID: "r", Text: text}})
		refs = append(refs, p)
	}
	one := runCfg(in, refs, 1, cfgExact())[0]
	many := runCfg(in, refs, 6, cfgExact())[0]
	rev := []string{refs[5], refs[4], refs[3], refs[2], refs[1], refs[0]}
	reversed := runCfg(in, rev, 6, cfgExact())[0]
	if one != many || one != reversed || one.FirstRef != "ref1.jsonl:2 (3)" {
		t.Fatalf("1 worker %+v, 6 workers %+v, reversed %+v", one, many, reversed)
	}
}

func TestExactPrefixLengthOptionDoesNotChangeResults(t *testing.T) {
	item := words("m", 15)
	ref := append(append(words("a", 7), item...), words("b", 7)...)
	in := map[string][]row{"x": {{ID: "A", Text: strings.Join(item, " ")}, {ID: "B", Text: strings.Join(item[:14], " ") + " other"}}}
	r := []row{{ID: "r", Text: strings.Join(ref, " ")}}
	for _, k := range []int{1, 3, 8, 15, 40} {
		cfg := cfgExact()
		cfg.N = k
		d := scan(t, cfg, in, r, 1)
		if d["A"].Matched != 1 || d["B"].Matched != 0 {
			t.Fatalf("prefix %d: A %+v B %+v", k, d["A"], d["B"])
		}
	}
}

func TestConfigValidation(t *testing.T) {
	bad := []config{{Mode: "fuzzy", N: 8, Norm: "ws"}, {Mode: "exact", N: 8, Norm: "stem"}, {Mode: "exact", N: 0, Norm: "ws"}}
	for _, c := range bad {
		if c.validate() == nil {
			t.Errorf("config %+v must be rejected", c)
		}
	}
	if defaultConfig().validate() != nil || exactConfig().validate() != nil {
		t.Fatal("default configs must be valid")
	}
}
