package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// DropRec is the per-doc output of exact and near (keyed by doc_id).
type DropRec struct {
	DocID   string `json:"doc_id"`
	Cluster string `json:"dedup_cluster"`
	Keep    bool   `json:"keep"`
	Reason  string `json:"drop_reason,omitempty"`
}

type exactRow struct {
	hash   string
	seq    int
	docID  string
	source string
}

// runExact: global exact dedup on content_hash. Pass 1 hash-partitions (hash,seq,doc,source)
// to temp files; pass 2 groups one partition at a time, so memory is ~1/parts of the corpus.
// The first record (manifest argument order, then line order) in each hash group is kept.
func runExact(args []string) {
	fs := flag.NewFlagSet("exact", flag.ExitOnError)
	out := fs.String("out", "exact.jsonl", "output JSONL (doc_id, dedup_cluster, keep, drop_reason)")
	pairs := fs.String("pairs", "exact_pairs.json", "per-source-pair removal counts")
	tmp := fs.String("tmp", "", "temp dir for partitions (default: next to -out)")
	parts := fs.Int("parts", 64, "hash partitions (bounds memory)")
	fs.Parse(args)
	if fs.NArg() == 0 {
		die(fmt.Errorf("usage: dedup exact [-out f] [-pairs f] [-parts n] manifest.jsonl..."))
	}
	if *tmp == "" {
		*tmp = filepath.Dir(*out)
	}
	dir, err := os.MkdirTemp(*tmp, "exact-parts-")
	die(err)
	defer os.RemoveAll(dir)
	ws := make([]*bufio.Writer, *parts)
	fsx := make([]*os.File, *parts)
	for i := range ws {
		fsx[i], err = os.Create(filepath.Join(dir, fmt.Sprintf("p%03d", i)))
		die(err)
		ws[i] = bufio.NewWriterSize(fsx[i], 1<<18)
	}
	seq, total := 0, 0
	err = func() error {
		for _, m := range fs.Args() {
			if err := streamManifest(m, func(r *Rec) error {
				if len(r.ContentHash) < 16 {
					return fmt.Errorf("%s: record %s lacks content_hash", m, r.DocID)
				}
				p := hashPart(r.ContentHash, *parts)
				fmt.Fprintf(ws[p], "%s\t%d\t%s\t%s\n", r.ContentHash, seq, r.DocID, r.Source)
				seq++
				return nil
			}); err != nil {
				return err
			}
		}
		return nil
	}()
	die(err)
	total = seq
	for i := range ws {
		die(ws[i].Flush())
		die(fsx[i].Close())
	}
	w, err := newJSONL(*out)
	die(err)
	pairCount := map[string]int{}
	kept, dropped := 0, 0
	for i := 0; i < *parts; i++ {
		rows := readPart(filepath.Join(dir, fmt.Sprintf("p%03d", i)))
		sort.Slice(rows, func(a, b int) bool {
			if rows[a].hash != rows[b].hash {
				return rows[a].hash < rows[b].hash
			}
			return rows[a].seq < rows[b].seq
		})
		for s := 0; s < len(rows); {
			e := s + 1
			for e < len(rows) && rows[e].hash == rows[s].hash {
				e++
			}
			cl := "x" + rows[s].hash[:12]
			die(w.put(DropRec{DocID: rows[s].docID, Cluster: cl, Keep: true}))
			kept++
			for j := s + 1; j < e; j++ {
				die(w.put(DropRec{DocID: rows[j].docID, Cluster: cl, Reason: "exact_dup"}))
				pairCount[rows[s].source+" -> "+rows[j].source]++ // kept source -> removed source
				dropped++
			}
			s = e
		}
	}
	die(w.close())
	summary := map[string]any{"rows": total, "kept": kept, "dropped": dropped, "removed_by_source_pair": pairCount}
	b, _ := json.MarshalIndent(summary, "", " ")
	die(os.WriteFile(*pairs, b, 0o644))
	fmt.Printf("exact: rows=%d kept=%d dropped=%d (%.2f%%)\n", total, kept, dropped, 100*float64(dropped)/float64(max(total, 1)))
}

func hashPart(h string, n int) int {
	var v uint32
	for i := 0; i < 8; i++ {
		c := h[i]
		switch {
		case c >= 'a':
			c = c - 'a' + 10
		default:
			c -= '0'
		}
		v = v<<4 | uint32(c&15)
	}
	return int(v % uint32(n))
}

func readPart(path string) []exactRow {
	f, err := os.Open(path)
	die(err)
	defer f.Close()
	var rows []exactRow
	intern := map[string]string{}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<16), 1<<20)
	for sc.Scan() {
		p := strings.Split(sc.Text(), "\t")
		var s int
		fmt.Sscanf(p[1], "%d", &s)
		src, ok := intern[p[3]]
		if !ok {
			src = p[3]
			intern[src] = src
		}
		rows = append(rows, exactRow{p[0], s, p[2], src})
	}
	die(sc.Err())
	return rows
}
