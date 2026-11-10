// qa-filter drops critic-accepted Q&A drafts that carry the defects found in
// the Lead audit (QA-AUDIT.md) and lists the clean ones. It reads the latest
// reviewed-v*.json of every unit bundle under each run root and never edits them.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"tensor64/curriculum-factory-v1/internal/factory"
)

type message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type candidate struct {
	ID       string    `json:"candidate_id"`
	Messages []message `json:"messages"`
}

type bundle struct {
	Drafts struct {
		Candidates []candidate `json:"candidates"`
	} `json:"drafts"`
	Reviews []struct {
		ID      string `json:"candidate_id"`
		SHA     string `json:"candidate_sha256"`
		Verdict string `json:"verdict"`
	} `json:"reviews"`
}

var (
	cantVerify     = regexp.MustCompile(`(?i)\b(?:can(?:no|')?t|cannot|unable to|not able to|won't)\s+(?:verify|confirm|tell|say|establish|invent)\b|\b(?:doesn't|does not|don't|do not|didn't|did not)\s+(?:say|mention|cover|state|provide|describe|identify|explain|name|specify)\b|\b(?:isn't|is not|aren't|are not|wasn't|not)\s+(?:covered|mentioned|stated|described|included|named|given)\s+(?:in|by|here)\b|\bends before\b`)
	sourceMention  = regexp.MustCompile(`(?i)\b(?:the|this|that)\s+(?:text|source|passage|material|article|excerpt|page|document|reading|snippet|fragment|write-up|guidance|description|author|writer|example)\b|\b(?:the|this) information (?:here|available|I have)\b|\bavailable information\b|\b(?:mentioned|named|described|given|listed|shown|stated|discussed|presented)\s+here\b|\b(?:evidence|information)\s+here\b`)
	contextLeaning = regexp.MustCompile(`(?i)\b(?:the|this|that)\s+(?:text|source|passage|material|article|excerpt|page|document|author|writer|reading|snippet|fragment|study|write-up|guidance|description|information|example)\b|\b(?:described|mentioned|shown|discussed|listed|given|above|available)\s+here\b|\bmentioned above\b|\baccording to\b|\bfrom the information\b`)
	n64Probe       = regexp.MustCompile(`(?i)\b(?:N64|Nintendo 64)\b`)
	bareNo         = regexp.MustCompile(`^\s*No[.,!;:]`)
	reviewedName   = regexp.MustCompile(`^reviewed-v(\d+)\.json$`)
)

func readList(path string) (map[string]string, error) {
	out := map[string]string{}
	if path == "" {
		return out, nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	for _, line := range strings.Split(string(data), "\n") {
		if id, v, ok := strings.Cut(line, "\t"); ok {
			out[strings.TrimSpace(id)] = strings.TrimSpace(v)
		}
	}
	return out, nil
}

// latestReviewed returns the highest-numbered reviewed-v*.json in dir.
func latestReviewed(dir string) string {
	entries, _ := os.ReadDir(dir)
	best, bestN := "", -1
	for _, e := range entries {
		if m := reviewedName.FindStringSubmatch(e.Name()); m != nil {
			if n, _ := strconv.Atoi(m[1]); n > bestN {
				best, bestN = filepath.Join(dir, e.Name()), n
			}
		}
	}
	return best
}

func defects(c candidate) []string {
	var out []string
	var q, a string
	for _, m := range c.Messages {
		switch m.Role {
		case "user":
			q += m.Content + "\n"
		case "assistant":
			a += m.Content + "\n"
		}
	}
	if factory.MetadataQuestion(q, a) {
		out = append(out, "metadata_question")
	}
	if cantVerify.MatchString(a) {
		out = append(out, "cant_verify")
	}
	if sourceMention.MatchString(a) {
		out = append(out, "source_mention")
	}
	if contextLeaning.MatchString(q) {
		out = append(out, "context_question")
	}
	// No queued source is about the N64, so an N64 question is an off-source probe.
	if n64Probe.MatchString(q) {
		out = append(out, "n64_probe")
	}
	for _, m := range c.Messages {
		if m.Role == "assistant" {
			if bareNo.MatchString(m.Content) {
				out = append(out, "bare_no")
			}
			break
		}
	}
	return out
}

func main() {
	out := flag.String("out", "", "output directory (kept.tsv, dropped.tsv, summary.json)")
	skipPath := flag.String("skip", "", "Lead skip list (unit_id<TAB>reason)")
	supPath := flag.String("superseded", "", "superseded list (unit_id<TAB>replacement run root)")
	criticRoots := flag.String("critic-roots", "", "comma-separated run roots requiring the new critic pass")
	noShare := flag.Float64("bare-no-share", 0.05, "largest share of kept answers that may open with a bare No.")
	flag.Parse()
	if *out == "" || flag.NArg() == 0 {
		fmt.Fprintln(os.Stderr, "usage: qa-filter --out DIR [--skip TSV] [--superseded TSV] RUN_ROOT...")
		os.Exit(2)
	}
	skip, err := readList(*skipPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	sup, err := readList(*supPath)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	if err := os.MkdirAll(*out, 0o755); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	type row struct{ text, sha string }
	var kept, dropped []string
	var bareNoOnly []row
	counts := map[string]int{}
	accepted := 0
	required := map[string]bool{}
	for _, r := range strings.Split(*criticRoots, ",") {
		if r != "" {
			required[filepath.Clean(r)] = true
		}
	}
	for _, root := range flag.Args() {
		root = filepath.Clean(root)
		dirs, _ := filepath.Glob(filepath.Join(root, "units", "*", "*"))
		sort.Strings(dirs)
		for _, dir := range dirs {
			path, err := selectedReviewed(dir, required[root])
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
			if path == "" {
				continue
			}
			unit, label := filepath.Base(filepath.Dir(dir)), filepath.Base(dir)
			data, err := os.ReadFile(path)
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
			var b bundle
			if err := json.Unmarshal(data, &b); err != nil {
				fmt.Fprintf(os.Stderr, "%s: %v\n", path, err)
				os.Exit(1)
			}
			byID := map[string]candidate{}
			for _, c := range b.Drafts.Candidates {
				byID[c.ID] = c
			}
			for _, r := range b.Reviews {
				if r.Verdict != "accept" {
					continue
				}
				accepted++
				reasons := defects(byID[r.ID])
				if _, ok := skip[unit]; ok {
					reasons = append(reasons, "lead_skip")
				}
				if rep, ok := sup[unit]; ok && filepath.Clean(rep) != root {
					reasons = append(reasons, "superseded")
				}
				line := strings.Join([]string{root, unit, label, r.ID, r.SHA}, "\t")
				if len(reasons) == 0 {
					kept = append(kept, line)
					continue
				}
				// A bare "No." is a tic across the set, not a defect in one answer:
				// such answers are capped below, not dropped outright.
				if len(reasons) == 1 && reasons[0] == "bare_no" {
					bareNoOnly = append(bareNoOnly, row{line, r.SHA})
					continue
				}
				for _, why := range reasons {
					counts[why]++
				}
				dropped = append(dropped, line+"\t"+strings.Join(reasons, ","))
			}
		}
	}
	// Admit bare-No answers in candidate-SHA order up to the share cap.
	sort.Slice(bareNoOnly, func(i, j int) bool { return bareNoOnly[i].sha < bareNoOnly[j].sha })
	limit := int(*noShare * float64(len(kept)) / (1 - *noShare))
	for i, r := range bareNoOnly {
		if i < limit {
			kept = append(kept, r.text)
			continue
		}
		counts["bare_no_over_cap"]++
		dropped = append(dropped, r.text+"\tbare_no_over_cap")
	}
	write := func(name string, rows []string) {
		if err := os.WriteFile(filepath.Join(*out, name), []byte(strings.Join(rows, "\n")+"\n"), 0o644); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
	}
	write("kept.tsv", kept)
	write("dropped.tsv", dropped)
	summary, _ := json.MarshalIndent(map[string]any{"accepted": accepted, "kept": len(kept), "dropped": len(dropped), "reasons": counts}, "", "  ")
	write("summary.json", []string{string(summary)})
	fmt.Println(string(summary))
}

// Required roots never fall back to a prior review when a pass is held or incomplete.
func selectedReviewed(dir string, required bool) (string, error) {
	if !required {
		return latestReviewed(dir), nil
	}
	path := filepath.Join(dir, "qa-critic-reviewed.json")
	if _, err := os.Stat(path); os.IsNotExist(err) {
		return "", nil
	} else if err != nil {
		return "", err
	}
	return path, nil
}
