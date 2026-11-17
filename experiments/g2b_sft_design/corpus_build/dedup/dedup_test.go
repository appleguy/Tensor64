package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/parquet-go/parquet-go"
)

const base = "The quick brown fox jumps over the lazy dog while the farmer watches the river flow past the old stone bridge and the village bells ring across the quiet valley every single evening in autumn"

func writeParquet(t *testing.T, path string, texts []string) {
	t.Helper()
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	rows := make([]textCols, len(texts))
	for i, s := range texts {
		rows[i].Text = s
	}
	if err := parquet.Write(f, rows); err != nil {
		t.Fatal(err)
	}
	f.Close()
}

func writeManifest(t *testing.T, path, pq string, hashes []string) {
	t.Helper()
	var sb strings.Builder
	for i, h := range hashes {
		id := fmt.Sprintf("%064x", i+1+len(path)*1000)
		h = fmt.Sprintf("%016s", h)
		fmt.Fprintf(&sb, `{"doc_id":%q,"source":"s","content_hash":%q,"d640_tokens":10,"shard_offset":"%s#row=%d"}`+"\n", id, h, pq, i)
	}
	if err := os.WriteFile(path, []byte(sb.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}

func readDrops(t *testing.T, path string) map[string]DropRec {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	out := map[string]DropRec{}
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		var d DropRec
		if err := json.Unmarshal(sc.Bytes(), &d); err != nil {
			t.Fatal(err)
		}
		out[d.DocID] = d
	}
	return out
}

func TestExactKeepsFirst(t *testing.T) {
	d := t.TempDir()
	m1, m2 := filepath.Join(d, "a.jsonl"), filepath.Join(d, "bb.jsonl")
	writeManifest(t, m1, "x.parquet", []string{"h1", "h2", "h1"})
	writeManifest(t, m2, "x.parquet", []string{"h2", "h3"})
	out, pairs := filepath.Join(d, "e.jsonl"), filepath.Join(d, "p.json")
	runExact([]string{"-out", out, "-pairs", pairs, "-tmp", d, "-parts", "4", m1, m2})
	got := readDrops(t, out)
	if len(got) != 5 {
		t.Fatalf("rows=%d", len(got))
	}
	kept := 0
	for _, r := range got {
		if r.Keep {
			kept++
		}
	}
	if kept != 3 {
		t.Fatalf("kept=%d want 3 (h1,h2,h3)", kept)
	}
	b, _ := os.ReadFile(pairs)
	if !strings.Contains(string(b), `"dropped": 2`) {
		t.Fatalf("pairs: %s", b)
	}
}

func TestShinglesAndMinhash(t *testing.T) {
	a := words("Hello, World! foo-bar 42")
	if strings.Join(a, " ") != "hello world foo bar 42" {
		t.Fatalf("words=%v", a)
	}
	var s1, s2, s3 [numPerm]uint32
	minhash(shingles(words(base), 5), s1[:])
	minhash(shingles(words(base+" and then some"), 5), s2[:])
	minhash(shingles(words("completely different text about astronomy and the orbits of distant planets around bright stars in the galaxy far away from here"), 5), s3[:])
	if sigSim(s1[:], s1[:]) != 1 {
		t.Fatal("self sim")
	}
	if sigSim(s1[:], s2[:]) < 0.7 || sigSim(s1[:], s3[:]) > 0.1 {
		t.Fatalf("sims %v %v", sigSim(s1[:], s2[:]), sigSim(s1[:], s3[:]))
	}
}

func TestNearKeepsLongestFromParquet(t *testing.T) {
	d := t.TempDir()
	pq := filepath.Join(d, "s.parquet")
	other := "Astronomers measured the orbit of a distant comet across many nights using a small telescope and carefully recorded each position against the background stars before publishing their tables"
	writeParquet(t, pq, []string{base, base + " and the harvest festival follows soon", other, base})
	m := filepath.Join(d, "m.jsonl")
	writeManifest(t, m, pq, []string{"a", "b", "c", "d"})
	out := filepath.Join(d, "n.jsonl")
	runNear([]string{"-out", out, "-workers", "2", m})
	got := readDrops(t, out)
	recs, _ := loadManifests([]string{m})
	if !got[recs[1].DocID].Keep {
		t.Fatal("longest doc should be kept")
	}
	if got[recs[0].DocID].Keep || got[recs[3].DocID].Keep {
		t.Fatal("shorter near-dups should drop")
	}
	if !got[recs[2].DocID].Keep {
		t.Fatal("unrelated doc dropped")
	}
	if got[recs[0].DocID].Cluster != got[recs[1].DocID].Cluster {
		t.Fatal("cluster ids differ")
	}
}

func TestQuality(t *testing.T) {
	good := strings.Repeat("The committee met on Tuesday and decided that the budget would be reviewed again in the spring. ", 8)
	cases := []struct {
		name, text, reason string
	}{
		{"short", "too short to keep", "q_short"},
		{"digits", strings.Repeat("12 345 678 90 1.5 22 ", 40), "q_digit"},
		{"repeated", strings.Repeat("this is the same line of text over and over again for testing\n", 20), "q_repeated_lines"},
		{"nonascii", strings.Repeat("привет мир это тест ", 40), "q_non_ascii"},
	}
	q, _ := qualityOf(defaultThr, good)
	if !q.Keep || q.Score < 0.5 {
		t.Fatalf("good doc: %+v", q)
	}
	for _, c := range cases {
		q, _ := qualityOf(defaultThr, c.text)
		if q.Keep || !strings.Contains(strings.Join(q.Reasons, ","), c.reason) {
			t.Errorf("%s: keep=%v reasons=%v", c.name, q.Keep, q.Reasons)
		}
	}
}

func TestArcadeStructuredQuality(t *testing.T) {
	valid := `{"id":"88games","name":"'88 Games","cpu":[{"n":"Z80"}],"disp":[{"w":320}]}`
	q, ratios := qualityOfSource(defaultThr, "arcadertfm_machines", valid)
	if !q.Keep || q.Score != 0.5 || ratios[8] != 1 {
		t.Fatalf("valid structured record: q=%+v ratios=%v", q, ratios)
	}
	idlessBoard := `{"name":"Sound board","audio":{"type":"mono"},"ics":[{"part":"8155"}]}`
	q, _ = qualityOfSource(defaultThr, "arcadertfm_machines", idlessBoard)
	if !q.Keep {
		t.Fatalf("detailed id-less board record: %+v", q)
	}
	invalid := `{"id":"blank","name":"No hardware sections","cpu":[{"n":"Z80"}]}`
	q, _ = qualityOfSource(defaultThr, "arcadertfm_machines", invalid)
	if q.Keep || len(q.Reasons) != 1 || q.Reasons[0] != "q_structure" {
		t.Fatalf("incomplete structured record: %+v", q)
	}
	q, _ = qualityOfSource(defaultThr, "common_corpus", valid)
	if q.Keep || !strings.Contains(strings.Join(q.Reasons, ","), "q_short") {
		t.Fatalf("non-retro source bypassed prose quality: %+v", q)
	}
}

func TestMerge(t *testing.T) {
	d := t.TempDir()
	pq := filepath.Join(d, "s.parquet")
	long := base + ". " + base + ". " + base
	writeParquet(t, pq, []string{long, long, "tiny"})
	m := filepath.Join(d, "m.jsonl")
	writeManifest(t, m, pq, []string{"h", "h", "z"})
	e, n, q, o := filepath.Join(d, "e"), filepath.Join(d, "n"), filepath.Join(d, "q"), filepath.Join(d, "o")
	runExact([]string{"-out", e, "-pairs", filepath.Join(d, "p"), "-tmp", d, m})
	runNear([]string{"-out", n, "-exact", e, m})
	runQuality([]string{"-out", q, m})
	runMerge([]string{"-exact", e, "-near", n, "-quality", q, "-out", o, m})
	b, _ := os.ReadFile(o)
	lines := strings.Split(strings.TrimSpace(string(b)), "\n")
	if len(lines) != 3 {
		t.Fatalf("lines=%d", len(lines))
	}
	var f [3]Final
	for i, l := range lines {
		json.Unmarshal([]byte(l), &f[i])
	}
	if f[1].Keep != true && f[0].Keep != true {
		t.Fatal("one of the exact dups must survive")
	}
	if f[0].Keep == f[1].Keep && f[0].Keep {
		t.Fatal("exact dup not dropped")
	}
	if f[2].Keep || !strings.Contains(f[2].Reason, "q_short") {
		t.Fatalf("tiny doc: %+v", f[2])
	}
}
