package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func needTools(t *testing.T) {
	for _, b := range []string{"curl", "zstd"} {
		if _, err := exec.LookPath(b); err != nil {
			t.Skip(b, "not installed")
		}
	}
}

func writeZstd(t *testing.T, path, content string) {
	cmd := exec.Command("zstd", "-q", "-f", "-o", path)
	cmd.Stdin = strings.NewReader(content)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatal(err, string(out))
	}
}

func rowsOf(prefix string, n, words int) string {
	var b strings.Builder
	for i := 0; i < n; i++ {
		w := make([]string, words)
		for j := range w {
			w[j] = fmt.Sprintf("%s%dw%d", prefix, i, j)
		}
		j, _ := json.Marshal(map[string]string{"text": strings.Join(w, " "), "url": "u"})
		b.Write(j)
		b.WriteByte('\n')
	}
	return b.String()
}

// Two objects in one pipe and two copies: both copies carry identical bytes, the second object starts at its ledger
// line, and an object without a final newline gets one (rows never join).
func TestFeedLedgerAndCopies(t *testing.T) {
	needTools(t)
	d := t.TempDir()
	a := rowsOf("a", 3, 5)
	b := strings.TrimSuffix(rowsOf("b", 2, 5), "\n")
	writeZstd(t, filepath.Join(d, "a.jsonl.zstd"), a)
	writeZstd(t, filepath.Join(d, "b.jsonl.zstd"), b)
	list := filepath.Join(d, "list.txt")
	os.WriteFile(list, []byte(filepath.Join(d, "a.jsonl.zstd")+"\n"+filepath.Join(d, "b.jsonl.zstd")+"\n"), 0o644)
	led := filepath.Join(d, "ledger.jsonl")
	fifos := filepath.Join(d, "fifo")
	got := make([]string, 2)
	var wg sync.WaitGroup
	for c := 0; c < 2; c++ {
		wg.Add(1)
		go func(c int) {
			defer wg.Done()
			p := filepath.Join(fifos, fmt.Sprintf("c%d_00.jsonl", c))
			for i := 0; i < 400; i++ {
				if _, err := os.Stat(p); err == nil {
					break
				}
				time.Sleep(25 * time.Millisecond)
			}
			f, err := os.Open(p)
			if err != nil {
				t.Error(err)
				return
			}
			defer f.Close()
			all, _ := io.ReadAll(f)
			got[c] = string(all)
		}(c)
	}
	feed([]string{"-list", list, "-k", "1", "-copies", "2", "-dir", fifos, "-ledger", led})
	wg.Wait()
	want := a + b + "\n"
	for c := range got {
		if got[c] != want {
			t.Fatalf("copy %d differs: got %d bytes want %d", c, len(got[c]), len(want))
		}
	}
	fh, _ := os.Open(led)
	sc := bufio.NewScanner(fh)
	var es []ledgerEntry
	for sc.Scan() {
		var e ledgerEntry
		json.Unmarshal(sc.Bytes(), &e)
		es = append(es, e)
	}
	if len(es) != 2 || es[0].StartLine != 1 || es[0].Lines != 3 || es[1].StartLine != 4 || es[1].Lines != 2 || !es[1].AddedNL || es[0].AddedNL {
		t.Fatalf("ledger wrong: %+v", es)
	}
	lines := strings.Split(strings.TrimSuffix(got[0], "\n"), "\n")
	if !strings.Contains(lines[es[1].StartLine-1], "b0w0") {
		t.Fatalf("ledger start line %d does not hold the first row of the second object: %q", es[1].StartLine, lines[es[1].StartLine-1])
	}
}

func TestFeedReportsMissingObject(t *testing.T) {
	needTools(t)
	d := t.TempDir()
	_, _, _, _, err := streamObject(filepath.Join(d, "nope.jsonl.zstd"), io.Discard)
	if err == nil {
		t.Fatal("expected an error for a missing object")
	}
}

func TestMkctrl(t *testing.T) {
	needTools(t)
	d := t.TempDir()
	for _, n := range []string{"h", "m", "l"} {
		writeZstd(t, filepath.Join(d, n+".jsonl.zstd"), rowsOf(n+"x", 10, 40))
	}
	out := filepath.Join(d, "ctrl")
	mkctrl([]string{"-out", out, "-high", filepath.Join(d, "h.jsonl.zstd"), "-medium", filepath.Join(d, "m.jsonl.zstd"),
		"-low", filepath.Join(d, "l.jsonl.zstd"), "-min-words", "30"})
	count := func(name string) (n int, rows []ctrlRow) {
		fh, err := os.Open(filepath.Join(out, name))
		if err != nil {
			t.Fatal(err)
		}
		sc := bufio.NewScanner(fh)
		sc.Buffer(make([]byte, 1<<20), 1<<24)
		for sc.Scan() {
			var r ctrlRow
			json.Unmarshal(sc.Bytes(), &r)
			rows = append(rows, r)
		}
		return len(rows), rows
	}
	n1, c1 := count("ctrl_c1.jsonl")
	n2a, c2a := count("ctrl_c2a.jsonl")
	n2b, c2b := count("ctrl_c2b.jsonl")
	n3, c3 := count("ctrl_c3.jsonl")
	if n1 != 20 || n2a != 5 || n2b != 5 || n3 != 20 {
		t.Fatalf("counts %d %d %d %d", n1, n2a, n2b, n3)
	}
	w1 := strings.Fields(c1[0].Text)
	if len(strings.Fields(c2a[0].Text)) != len(w1)/2 || strings.Join(strings.Fields(c2a[0].Text), " ") != strings.Join(w1[:len(w1)/2], " ") {
		t.Fatal("c2a is not the first half of c1 row 0")
	}
	b := strings.Fields(c2b[0].Text)
	if len(b) != len(w1) || strings.Join(b[:len(w1)/2], " ") != strings.Join(w1[:len(w1)/2], " ") || strings.Join(b[len(w1)/2:], " ") == strings.Join(w1[len(w1)/2:], " ") {
		t.Fatal("c2b should keep the first half and shuffle the second")
	}
	if strings.Join(strings.Fields(c3[0].Text), " ") == strings.Join(w1, " ") {
		t.Fatal("c3 was not shuffled")
	}
}

// -curl-args reach curl: an impossible size limit makes the object fail with a curl error.
func TestCurlArgsPassThrough(t *testing.T) {
	needTools(t)
	d := t.TempDir()
	writeZstd(t, filepath.Join(d, "a.jsonl.zstd"), rowsOf("a", 50, 20))
	curlExtra = []string{"--max-filesize", "10"}
	defer func() { curlExtra = nil }()
	_, _, _, _, err := streamObject(filepath.Join(d, "a.jsonl.zstd"), io.Discard)
	if err == nil || !strings.Contains(err.Error(), "curl") {
		t.Fatalf("expected a curl error from --max-filesize, got %v", err)
	}
}
