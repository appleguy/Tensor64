package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"
)

// Final is the merge output, keyed by doc_id, for the refresh lane's manifest.
type Final struct {
	DocID   string   `json:"doc_id"`
	Cluster string   `json:"dedup_cluster"`
	Keep    bool     `json:"keep"`
	Reason  string   `json:"drop_reason,omitempty"`
	Score   *float64 `json:"quality_score"`
}

// runMerge joins exact/near/quality outputs. dedup_cluster is the near cluster id (or the exact
// cluster id for exact drops); drop_reason lists every firing reason, "+"-joined, exact first.
func runMerge(args []string) {
	fs := flag.NewFlagSet("merge", flag.ExitOnError)
	exact := fs.String("exact", "", "exact.jsonl")
	near := fs.String("near", "", "near.jsonl")
	qual := fs.String("quality", "", "quality.jsonl")
	out := fs.String("out", "dedup_quality.jsonl", "output JSONL")
	fs.Parse(args)
	if fs.NArg() == 0 {
		die(fmt.Errorf("usage: dedup merge [-exact f] [-near f] [-quality f] [-out f] manifest.jsonl..."))
	}
	ex, nr := map[string]DropRec{}, map[string]DropRec{}
	if *exact != "" {
		die(streamJSONL(*exact, func(d *DropRec) { ex[d.DocID] = *d }))
	}
	if *near != "" {
		die(streamJSONL(*near, func(d *DropRec) { nr[d.DocID] = *d }))
	}
	ql := map[string]QRec{}
	if *qual != "" {
		f, err := os.Open(*qual)
		die(err)
		sc := bufio.NewScanner(f)
		sc.Buffer(make([]byte, 1<<16), 1<<24)
		for sc.Scan() {
			var q QRec
			die(json.Unmarshal(sc.Bytes(), &q))
			ql[q.DocID] = q
		}
		die(sc.Err())
		f.Close()
	}
	w, err := newJSONL(*out)
	die(err)
	n, kept := 0, 0
	for _, m := range fs.Args() {
		die(streamManifest(m, func(r *Rec) error {
			f := Final{DocID: r.DocID, Keep: true}
			var reasons []string
			if e, ok := ex[r.DocID]; ok {
				f.Cluster = e.Cluster
				if !e.Keep {
					reasons = append(reasons, e.Reason)
				}
			}
			if d, ok := nr[r.DocID]; ok {
				if d.Reason == "near_dup" || f.Cluster == "" {
					f.Cluster = d.Cluster
				}
				if d.Reason == "near_dup" {
					reasons = append(reasons, d.Reason)
				}
			}
			if q, ok := ql[r.DocID]; ok {
				s := q.Score
				f.Score = &s
				reasons = append(reasons, q.Reasons...)
			}
			f.Keep, f.Reason = len(reasons) == 0, strings.Join(reasons, "+")
			n++
			if f.Keep {
				kept++
			}
			return w.put(f)
		}))
	}
	die(w.close())
	fmt.Printf("merge: docs=%d kept=%d dropped=%d\n", n, kept, n-kept)
}
