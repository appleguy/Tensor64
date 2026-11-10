// qa-source-score retrieves P2 TRAIN candidates by their content only.
// Results are unreviewed; scores are not source, rights, or safety admission.
package main

import (
	"bufio"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"tensor64/curriculum-factory-v1/internal/factory"
)

type row struct {
	ID        string `json:"doc_id"`
	Role      string `json:"role"`
	Split     string `json:"split"`
	SHA       string `json:"sha256"`
	Family    string `json:"source_family"`
	Exclusion any    `json:"exclusion"`
	Rights    struct {
		Status string `json:"status"`
	} `json:"rights"`
	Original struct {
		Offset int64 `json:"offset"`
		Length int64 `json:"length"`
	} `json:"original_utf8"`
}
type result struct {
	ID        string `json:"doc_id"`
	SHA       string `json:"sha256"`
	Family    string `json:"source_family"`
	Offset    int64  `json:"offset"`
	Length    int64  `json:"length"`
	Retro     int    `json:"retro_score"`
	Narrative int    `json:"narrative_score"`
}

func run() error {
	manifest := flag.String("manifest", "", "P2 TRAIN.jsonl")
	data := flag.String("data", "", "P2 TRAIN.utf8.bin")
	minRetro := flag.Int("retro", 2, "minimum distinct retro signals")
	minStory := flag.Int("story", 3, "minimum distinct narrative signals")
	maxRows := flag.Int("max-rows", 0, "max rows scanned (0 means all)")
	flag.Parse()
	if *manifest == "" || *data == "" || *minRetro < 1 || *minStory < 1 || *maxRows < 0 {
		return errors.New("requires --manifest and --data; thresholds must be positive")
	}
	mf, e := os.Open(*manifest)
	if e != nil {
		return e
	}
	defer mf.Close()
	df, e := os.Open(*data)
	if e != nil {
		return e
	}
	defer df.Close()
	enc := json.NewEncoder(os.Stdout)
	scan := bufio.NewScanner(mf)
	scan.Buffer(make([]byte, 4096), 16*1024*1024)
	n := 0
	for scan.Scan() {
		if *maxRows > 0 && n >= *maxRows {
			break
		}
		n++
		var r row
		if e = json.Unmarshal(scan.Bytes(), &r); e != nil {
			return fmt.Errorf("row %d: %w", n, e)
		}
		if r.ID == "" || r.Role != "train" || r.Split != "TRAIN" || r.Exclusion != nil || r.Rights.Status != "not_flagged_by_pinned_gate" || r.Original.Offset < 0 || r.Original.Length < 8 || r.Original.Length > 4000000 {
			continue
		}
		b := make([]byte, r.Original.Length)
		if _, e = df.ReadAt(b, r.Original.Offset); e != nil {
			if e == io.EOF {
				return fmt.Errorf("row %d: short document", n)
			}
			return e
		}
		// Match over the actual initial excerpt that the factory can bind.
		excerpt := b
		if len(excerpt) > 2000 {
			excerpt = excerpt[:2000]
		}
		scores := factory.ScoreSourceContent(string(excerpt))
		if scores.Retro < *minRetro && scores.Narrative < *minStory {
			continue
		}
		h := sha256.Sum256(b)
		if hex.EncodeToString(h[:]) != r.SHA {
			return fmt.Errorf("row %d: document digest mismatch", n)
		}
		if e = enc.Encode(result{r.ID, r.SHA, r.Family, r.Original.Offset, r.Original.Length, scores.Retro, scores.Narrative}); e != nil {
			return e
		}
	}
	return scan.Err()
}
func main() {
	if e := run(); e != nil {
		fmt.Fprintln(os.Stderr, e)
		os.Exit(1)
	}
}
