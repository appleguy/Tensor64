// qa-status reports qualified snapshot counts, never unqualified live guesses.
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"time"
)

const root = "/Volumes/NVM/Tensor64-Private/working/qa-pilot"

type count struct {
	Labels int `json:"unique_assistant_eos_labels"`
}
type meta struct {
	Unix          float64 `json:"asof_unix"`
	Reconstructed bool    `json:"reconstructed"`
}
type sample struct {
	at            time.Time
	counts        [4]int
	total         int
	reconstructed bool
	dir           string
}

func readCount(path string) (int, error) {
	b, e := os.ReadFile(path)
	if e != nil {
		return 0, e
	}
	var c count
	e = json.Unmarshal(b, &c)
	return c.Labels, e
}
func samples(root string) []sample {
	paths, _ := filepath.Glob(filepath.Join(root, "shard1-snapshot-*"))
	var out []sample
	for _, p := range paths {
		total, e := readCount(filepath.Join(p, "count-all.json"))
		if e != nil {
			continue
		}
		var s sample
		s.total = total
		s.dir = p
		valid := true
		for i := range s.counts {
			s.counts[i], e = readCount(filepath.Join(p, fmt.Sprintf("count-w%d.json", i+1)))
			if e != nil {
				valid = false
				break
			}
		}
		if !valid {
			continue
		}
		if b, e := os.ReadFile(filepath.Join(p, "asof.json")); e == nil {
			var m meta
			if json.Unmarshal(b, &m) != nil || m.Unix <= 0 {
				continue
			}
			s.at = time.Unix(0, int64(m.Unix*1e9))
			s.reconstructed = m.Reconstructed
		} else if fi, e := os.Stat(filepath.Join(p, "w1/run-report.json")); e == nil {
			s.at = fi.ModTime()
		} else {
			continue
		}
		out = append(out, s)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].at.Before(out[j].at) })
	return out
}
func line(ss []sample) string {
	if len(ss) == 0 {
		return "No complete qualified snapshot available."
	}
	cur := ss[len(ss)-1]
	msg := fmt.Sprintf("as-of %s w1=%d w2=%d w3=%d w4=%d total_unique=%d", cur.at.Format(time.RFC3339), cur.counts[0], cur.counts[1], cur.counts[2], cur.counts[3], cur.total)
	target := cur.at.Add(-time.Hour)
	var base *sample
	for i := range ss[:len(ss)-1] {
		if !ss[i].at.After(target.Add(time.Second)) {
			base = &ss[i]
		}
	}
	if base == nil {
		return msg + " last-hour-rate=unavailable eta=unavailable"
	}
	hours := cur.at.Sub(base.at).Hours()
	rate := float64(cur.total-base.total) / hours
	label := "measured"
	if base.reconstructed || cur.reconstructed {
		label = "reconstructed-approx"
	}
	if hours > 1.1 {
		label = "multi-hour-average"
	}
	msg += fmt.Sprintf(" rate_%s=%.0f_labels/hour window=%.2fh", label, rate, hours)
	if rate <= 0 {
		return msg + " eta=unavailable"
	}
	left := 250000 - cur.total
	if left < 0 {
		left = 0
	}
	eta := cur.at.Add(time.Duration(float64(time.Hour) * float64(left) / rate))
	return msg + " projected_completion=" + eta.Format(time.RFC3339)
}
func main() { fmt.Println(line(samples(root))) }
