// decontam: drop docs sharing 13-word shingles with a reference corpus (PG-19). Sampled shingles (hash%8==0) keep the set small.
// usage: decontam -ref ref.jsonl -in DIR -out DIR [-min 10]
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"hash/fnv"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
)

const n, samp = 13, 8

type row struct{ Text string `json:"text"` }

func grams(t string, f func(uint64)) {
	w := strings.Fields(strings.ToLower(t))
	for i := 0; i+n <= len(w); i++ {
		h := fnv.New64a()
		for _, x := range w[i : i+n] {
			h.Write([]byte(x))
			h.Write([]byte{' '})
		}
		if s := h.Sum64(); s%samp == 0 {
			f(s)
		}
	}
}

func lines(path string, f func([]byte)) {
	fh, err := os.Open(path)
	if err != nil { panic(err) }
	defer fh.Close()
	br := bufio.NewReaderSize(fh, 1<<22)
	for {
		l, err := br.ReadBytes('\n')
		if len(bytes.TrimSpace(l)) > 0 { f(l) }
		if err != nil { return }
	}
}

func main() {
	ref := flag.String("ref", "", "")
	in := flag.String("in", "", "")
	out := flag.String("out", "", "")
	min := flag.Int("min", 10, "sampled-shingle matches to drop a doc")
	flag.Parse()
	set := map[uint64]struct{}{}
	lines(*ref, func(l []byte) {
		var r row
		if json.Unmarshal(l, &r) == nil { grams(r.Text, func(h uint64) { set[h] = struct{}{} }) }
	})
	fmt.Println("ref sampled shingles", len(set))
	files, _ := filepath.Glob(filepath.Join(*in, "*.jsonl"))
	var kept, dropped atomic.Int64
	var wg sync.WaitGroup
	sem := make(chan struct{}, runtime.NumCPU()/2)
	for _, p := range files {
		wg.Add(1); sem <- struct{}{}
		go func(p string) {
			defer wg.Done(); defer func() { <-sem }()
			o, _ := os.Create(filepath.Join(*out, filepath.Base(p)))
			w := bufio.NewWriterSize(o, 1<<20)
			lines(p, func(l []byte) {
				var r row
				if json.Unmarshal(l, &r) != nil { return }
				c := 0
				grams(r.Text, func(h uint64) { if _, ok := set[h]; ok { c++ } })
				if c >= *min { dropped.Add(1); return }
				kept.Add(1); w.Write(l)
				if l[len(l)-1] != '\n' { w.WriteByte('\n') }
			})
			w.Flush(); o.Close()
		}(p)
	}
	wg.Wait()
	fmt.Printf("DECONTAM_DONE kept %d dropped %d\n", kept.Load(), dropped.Load())
}
