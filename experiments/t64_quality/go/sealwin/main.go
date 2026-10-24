// sealwin: cut sealed ~1 KB windows (one per doc) from a jsonl corpus file for the teacher benchmark.
// usage: sealwin FILE DOMAIN N STRIDE_SKIP >> windows.jsonl
package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"unicode/utf8"
)

func main() {
	f, _ := os.Open(os.Args[1])
	dom := os.Args[2]
	n, _ := strconv.Atoi(os.Args[3])
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<28)
	out := bufio.NewWriter(os.Stdout)
	defer out.Flush()
	got := 0
	for sc.Scan() && got < n {
		var d struct{ Text string }
		if json.Unmarshal(sc.Bytes(), &d) != nil || len(d.Text) < 4000 {
			continue
		}
		h := sha256.Sum256([]byte(d.Text))
		if os.Getenv("SEAL_ALL") == "" && h[0]%7 != 0 { // deterministic ~1/7 doc subsample (SEAL_ALL=1 keeps every doc)
			continue
		}
		off := 1000 + (int(h[1])<<8|int(h[2]))%(len(d.Text)-3000)
		for off < len(d.Text) && !utf8.RuneStart(d.Text[off]) {
			off++
		}
		w := d.Text[off : off+1024]
		for len(w) > 0 && !utf8.ValidString(w) {
			w = w[:len(w)-1]
		}
		wh := sha256.Sum256([]byte(w))
		b, _ := json.Marshal(map[string]any{"domain": dom, "sha16": hex.EncodeToString(wh[:8]), "doc_sha16": hex.EncodeToString(h[:8]), "bytes": len(w), "text": w})
		fmt.Fprintln(out, string(b))
		got++
	}
}
