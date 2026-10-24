// srctok: per-source token totals for a root (length.npy int64 aligned with docmeta.jsonl ids).
package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"sort"
	"strings"
)

func main() {
	root := os.Args[1]
	b, _ := os.ReadFile(root + "/general.doc_spans.length.npy")
	hl := int(binary.LittleEndian.Uint16(b[8:10]))
	data := b[10+hl:]
	f, _ := os.Open(root + "/docmeta.jsonl")
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<26)
	tok, docs := map[string]int64{}, map[string]int{}
	i := 0
	for sc.Scan() {
		var m struct{ ID string `json:"id"` }
		json.Unmarshal(sc.Bytes(), &m)
		src := strings.SplitN(m.ID, ":", 2)[0]
		tok[src] += int64(binary.LittleEndian.Uint64(data[i*8:]))
		docs[src]++
		i++
	}
	ks := []string{}
	for k := range tok {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	for _, k := range ks {
		fmt.Printf("| %s | %d | %d |\n", k, docs[k], tok[k])
	}
}
