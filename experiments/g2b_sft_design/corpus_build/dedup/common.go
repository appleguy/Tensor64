// Command dedup: bulk exact/near dedup and quality filtering for the D640 corpus manifests.
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"runtime"
	"strconv"
	"strings"
	"sync"

	"github.com/parquet-go/parquet-go"
)

// Rec is the subset of the tokenize_parquet.py manifest record the tools read.
type Rec struct {
	DocID       string `json:"doc_id"`
	Source      string `json:"source"`
	ContentHash string `json:"content_hash"`
	Tokens      int    `json:"d640_tokens"`
	ShardOffset string `json:"shard_offset"` // "<abs parquet path>#row=<n>"
}

// Loc splits shard_offset into parquet path and row number.
func (r *Rec) Loc() (string, int, error) {
	i := strings.LastIndex(r.ShardOffset, "#row=")
	if i < 0 {
		return "", 0, fmt.Errorf("bad shard_offset %q", r.ShardOffset)
	}
	n, err := strconv.Atoi(r.ShardOffset[i+5:])
	return r.ShardOffset[:i], n, err
}

// streamManifest calls fn for every record of a JSONL manifest.
func streamManifest(path string, fn func(*Rec) error) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	br := bufio.NewReaderSize(f, 1<<20)
	for {
		line, err := br.ReadBytes('\n')
		if len(line) > 1 {
			var r Rec
			if jerr := json.Unmarshal(line, &r); jerr != nil {
				return fmt.Errorf("%s: %w", path, jerr)
			}
			if ferr := fn(&r); ferr != nil {
				return ferr
			}
		}
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
	}
}

type jsonlWriter struct {
	f  *os.File
	bw *bufio.Writer
}

func newJSONL(path string) (*jsonlWriter, error) {
	f, err := os.Create(path)
	if err != nil {
		return nil, err
	}
	return &jsonlWriter{f, bufio.NewWriterSize(f, 1<<20)}, nil
}

func (w *jsonlWriter) put(v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	w.bw.Write(b)
	return w.bw.WriteByte('\n')
}

func (w *jsonlWriter) close() error {
	if err := w.bw.Flush(); err != nil {
		return err
	}
	return w.f.Close()
}

type textCols struct {
	Text string `parquet:"text"`
}
type answerCols struct {
	Text string `parquet:"answer"`
}
type contentCols struct {
	Text string `parquet:"content"`
}

// scanText streams the text column of a parquet file, calling fn(row, text) for rows
// where want(row) is true. Row numbers count every row of the file, matching the
// manifest's shard_offset. The text string is owned by the callee.
func scanText(path string, want func(int) bool, fn func(int, string)) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	st, err := f.Stat()
	if err != nil {
		return err
	}
	pf, err := parquet.OpenFile(f, st.Size())
	if err != nil {
		return err
	}
	has := func(n string) bool { _, ok := pf.Schema().Lookup(n); return ok }
	switch {
	case has("text"):
		return scanTyped[textCols](pf, func(c *textCols) string { return c.Text }, want, fn)
	case has("answer"):
		return scanTyped[answerCols](pf, func(c *answerCols) string { return c.Text }, want, fn)
	case has("content"):
		return scanTyped[contentCols](pf, func(c *contentCols) string { return c.Text }, want, fn)
	}
	return fmt.Errorf("%s: no text/answer/content column", path)
}

func scanTyped[T any](pf *parquet.File, get func(*T) string, want func(int) bool, fn func(int, string)) error {
	r := parquet.NewGenericReader[T](pf)
	defer r.Close()
	buf := make([]T, 512)
	row := 0
	for {
		n, err := r.Read(buf)
		for i := 0; i < n; i++ {
			if want(row) {
				fn(row, strings.Clone(get(&buf[i])))
			}
			row++
		}
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
	}
}

// fileDocs groups manifest record indices by parquet file, preserving row order.
type fileDocs struct {
	path string
	rows map[int]int // parquet row -> index into docs slice
}

func groupByFile(recs []Rec, include func(int) bool) ([]*fileDocs, error) {
	idx := map[string]*fileDocs{}
	var order []*fileDocs
	for i := range recs {
		if !include(i) {
			continue
		}
		p, row, err := recs[i].Loc()
		if err != nil {
			return nil, err
		}
		fd := idx[p]
		if fd == nil {
			fd = &fileDocs{path: p, rows: map[int]int{}}
			idx[p] = fd
			order = append(order, fd)
		}
		fd.rows[row] = i
	}
	return order, nil
}

type item struct {
	idx  int
	text string
}

// parallelDocs reads every selected doc of each file and runs work(idx, text) on all CPUs.
func parallelDocs(files []*fileDocs, workers int, work func(idx int, text string)) error {
	if workers <= 0 {
		workers = runtime.NumCPU()
	}
	for _, fd := range files {
		ch := make(chan item, workers*4)
		var wg sync.WaitGroup
		for w := 0; w < workers; w++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for it := range ch {
					work(it.idx, it.text)
				}
			}()
		}
		err := scanText(fd.path, func(r int) bool { _, ok := fd.rows[r]; return ok },
			func(r int, t string) { ch <- item{fd.rows[r], t} })
		close(ch)
		wg.Wait()
		if err != nil {
			return err
		}
	}
	return nil
}

func loadManifests(paths []string) ([]Rec, error) {
	var recs []Rec
	for _, p := range paths {
		if err := streamManifest(p, func(r *Rec) error { recs = append(recs, *r); return nil }); err != nil {
			return nil, err
		}
	}
	return recs, nil
}

func die(err error) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "dedup:", err)
		os.Exit(1)
	}
}
