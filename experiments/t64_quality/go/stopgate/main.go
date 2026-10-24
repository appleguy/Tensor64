// stopgate: drop jsonl docs whose English function-word ratio (first 5000 bytes of text) is below a threshold.
// usage: stopgate -in DIR -out DIR -min 0.12 file1.jsonl ...   (prints "file in out" per file)
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
)

var sw = map[string]bool{}

func init() {
	for _, w := range strings.Fields("the of and to in is that for with as was on by it at from you a") {
		sw[w] = true
	}
}

func ratio(t string) float64 {
	if len(t) > 5000 {
		t = t[:5000]
	}
	f := strings.Fields(strings.ToLower(t))
	if len(f) == 0 {
		return 0
	}
	n := 0
	for _, w := range f {
		if sw[w] {
			n++
		}
	}
	return float64(n) / float64(len(f))
}

func main() {
	in := flag.String("in", "", "")
	out := flag.String("out", "", "")
	min := flag.Float64("min", 0.12, "")
	flag.Parse()
	files := flag.Args()
	var wg sync.WaitGroup
	var mu sync.Mutex
	sem := make(chan struct{}, 16)
	for _, name := range files {
		wg.Add(1)
		sem <- struct{}{}
		go func(name string) {
			defer wg.Done()
			defer func() { <-sem }()
			f, err := os.Open(filepath.Join(*in, name))
			if err != nil {
				panic(err)
			}
			defer f.Close()
			o, _ := os.Create(filepath.Join(*out, name))
			defer o.Close()
			w := bufio.NewWriterSize(o, 1<<20)
			defer w.Flush()
			r := bufio.NewReaderSize(f, 1<<22)
			nin, nout := 0, 0
			for {
				line, err := r.ReadBytes('\n')
				if len(line) > 0 {
					nin++
					var d struct {
						Text string `json:"text"`
					}
					if json.Unmarshal(bytes.TrimSpace(line), &d) == nil && ratio(d.Text) >= *min {
						w.Write(line)
						nout++
					}
				}
				if err != nil {
					break
				}
			}
			mu.Lock()
			fmt.Printf("%s %d %d\n", name, nin, nout)
			mu.Unlock()
		}(name)
	}
	wg.Wait()
}
