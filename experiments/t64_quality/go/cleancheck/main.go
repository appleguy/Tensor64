// cleancheck: verify retro final rows' text == CRLF->LF + trim of the raw input text (Go replacement for retro_screen_v2.clean_text, minus NFC).
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"strings"
)

type row struct {
	ID   string `json:"id"`
	Text string `json:"text"`
}

func scan(path string, fn func(row)) {
	f, err := os.Open(path)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<30)
	for sc.Scan() {
		var r row
		json.Unmarshal(sc.Bytes(), &r)
		fn(r)
	}
}

func main() {
	// usage: cleancheck FINAL.jsonl INPUT.jsonl
	want := map[string]string{}
	scan(os.Args[1], func(r row) {
		i := strings.Index(r.ID, ":")
		want[r.ID[i+1:]] = r.Text
	})
	same, diff, missing := 0, 0, 0
	scan(os.Args[2], func(r row) {
		w, ok := want[r.ID]
		if !ok {
			missing++
			return
		}
		c := strings.TrimSpace(strings.ReplaceAll(strings.ReplaceAll(r.Text, "\r\n", "\n"), "\r", "\n"))
		if c == w {
			same++
		} else {
			diff++
			fmt.Printf("DIFF %s lenClean=%d lenFinal=%d ascii=%v\n", r.ID, len(c), len(w), isASCII(c))
		}
	})
	fmt.Printf("final_rows=%d identical=%d differ=%d input_not_in_final=%d\n", len(want), same, diff, missing)
}

func isASCII(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] >= 0x80 {
			return false
		}
	}
	return true
}
