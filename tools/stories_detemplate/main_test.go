package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestJaccardThreshold(t *testing.T) {
	base := make([]string, 100)
	for i := range base {
		base[i] = fmt.Sprintf("word%d", i)
	}
	similar := append([]string(nil), base...)
	similar[9] = "streams"
	dissimilar := strings.Fields("a boat sailed across the wide ocean while sailors watched the distant clouds and listened to the waves under the moon at midnight")
	a, b, c := fiveShingles(base), fiveShingles(similar), fiveShingles(dissimilar)
	if !jaccardAtLeast80(a, b) {
		t.Fatal("one word substitution should retain >=0.8 5-shingle Jaccard")
	}
	if jaccardAtLeast80(a, c) {
		t.Fatal("unrelated documents considered near")
	}
	near := newNearIndex()
	near.add(a)
	if !near.isNear(b) {
		t.Fatal("LSH failed to find known near duplicate")
	}
	if near.isNear(c) {
		t.Fatal("false positive survived Jaccard check")
	}
}

func TestStopwordsAndPhrases(t *testing.T) {
	if meaningfulPhrase(strings.Fields("and the with from while before after")) {
		t.Fatal("stopword phrase selected")
	}
	if !meaningfulPhrase(strings.Fields("and the mysterious passageway with an old door")) {
		t.Fatal("content phrase excluded")
	}
	w := words("Blue-blue! A blue  river.")
	if strings.Join(w, " ") != "blue blue a blue river" {
		t.Fatalf("tokens: %q", w)
	}
	p := prefixes(w)
	if phraseHash(p, 0, 2) == phraseHash(p, 1, 2) {
		t.Fatal("distinct phrases hash equal")
	}
}

func TestEndMoralHeuristic(t *testing.T) {
	if !endsMoral("The bird flew away. They learned that kindness mattered.") {
		t.Fatal("explicit moral not detected")
	}
	if endsMoral("The bird flew away. It landed on a fence.") {
		t.Fatal("invented a moral")
	}
}

func TestSmallRunAndMotifCap(t *testing.T) {
	dir := t.TempDir()
	in := filepath.Join(dir, "stories.jsonl")
	f, err := os.Create(in)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 30; i++ {
		txt := "The children found an old magical key in the garden and made a wish. "
		txt += strings.Repeat("Suddenly they saw "+string(rune('a'+i))+" lanterns on the hill and climbed it slowly. ", 3)
		b, _ := json.Marshal(document{Text: txt})
		if _, err = f.Write(append(b, '\n')); err != nil {
			t.Fatal(err)
		}
	}
	if err = f.Close(); err != nil {
		t.Fatal(err)
	}
	analysisPath := filepath.Join(dir, "analysis.json")
	if err = runAnalyze(in, analysisPath, 1, 0); err != nil {
		t.Fatal(err)
	}
	// Avoid near matching in this integration test: an explicit cap should
	// always be honored even if a story's broader theme is shared.
	if err = runFilter(in, analysisPath, dir, "sample", 0.1, 2, -1, 0); err != nil {
		t.Fatal(err)
	}
	var stats filterStats
	if err = readStruct(filepath.Join(dir, "filter_stats.json"), &stats); err != nil {
		t.Fatal(err)
	}
	if stats.Kept+stats.DropMotif+stats.DropNear+stats.DropExact != 30 {
		t.Fatalf("bad accounting: %+v", stats)
	}
	if stats.DropMotif == 0 {
		t.Fatalf("expected motif cap to reject some stories: %+v", stats)
	}
	for _, m := range stats.Motifs {
		if m.Count > 2 {
			t.Fatalf("motif exceeded absolute cap: %+v", m)
		}
	}
}

func TestNearLSHRecallAtThreshold(t *testing.T) {
	trials, recovered := 0, 0
	for seed := 0; seed < 200; seed++ {
		w := make([]string, 200)
		for i := range w {
			w[i] = fmt.Sprintf("term%dseed%d", i, seed)
		}
		similar := append([]string(nil), w...)
		for _, p := range []int{10, 60, 110, 160} {
			similar[p] = fmt.Sprintf("replacement%dseed%d", p, seed)
		}
		a, b := fiveShingles(w), fiveShingles(similar)
		if !jaccardAtLeast80(a, b) {
			t.Fatal("generated pair is below threshold")
		}
		n := newNearIndex()
		n.add(a)
		if n.isNear(b) {
			recovered++
		}
		trials++
	}
	t.Logf("near-LSH seeded threshold recall %d/%d", recovered, trials)
	if float64(recovered)/float64(trials) < 0.95 {
		t.Fatalf("LSH recall at threshold is too low: %d/%d", recovered, trials)
	}
}
