// qa-filter drops critic-accepted Q&A drafts that carry the defects found in
// the Lead audit (QA-AUDIT.md) and lists the clean ones. It reads the latest
// reviewed-v*.json of every unit bundle under each run root and never edits them.
// Requires python3 to verify canonical Python-JSON candidate and bundle seals.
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
	SHA      string    `json:"candidate_sha256"`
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
	digestFormat   = regexp.MustCompile(`^[0-9a-f]{64}$`)
	cantVerify     = regexp.MustCompile(`(?i)\b(?:can(?:no|')?t|cannot|unable to|not able to|won't)\s+(?:verify|confirm|tell|say|establish|invent)\b|\b(?:doesn't|does not|don't|do not|didn't|did not)\s+(?:say|mention|cover|state|provide|describe|identify|explain|name|specify)\b|\b(?:isn't|is not|aren't|are not|wasn't|not)\s+(?:covered|mentioned|stated|described|included|named|given)\s+(?:in|by|here)\b|\bends before\b`)
	sourceMention  = regexp.MustCompile(`(?i)\b(?:the|this|that)\s+(?:text|source|passage|material|article|excerpt|page|document|reading|snippet|fragment|write-up|guidance|description|author|writer|example)\b|\b(?:the|this) information (?:here|available|I have)\b|\bavailable information\b|\b(?:mentioned|named|described|given|listed|shown|stated|discussed|presented)\s+here\b|\b(?:evidence|information)\s+here\b`)
	contextLeaning = regexp.MustCompile(`(?i)\b(?:the|this|that)\s+(?:text|source|passage|material|article|excerpt|page|document|author|writer|reading|snippet|fragment|study|write-up|guidance|description|information|example)\b|\b(?:described|mentioned|shown|discussed|listed|given|above|available)\s+here\b|\bmentioned above\b|\baccording to\b|\bfrom the information\b`)
	// Unseen-document references the patterns above miss (Lead audit of shard 1 kept, 2026-11-10):
	// "the book/guide/checklist/lesson", "this final exam", "the card activity", "the notes say".
	docLeaning = regexp.MustCompile(`(?i)\b(?:the|this|that)\s+(?:book|guide|checklist|chart|report|lesson|handout|worksheet|manual|leaflet|brochure|pamphlet|chapter|notes)\b|\bthis\s+(?:final\s+)?(?:exam|quiz|course|unit|module)\b|\b(?:the|this)\s+[\w-]+\s+activity\b`)
	docCites   = regexp.MustCompile(`(?i)\b(?:the|this)\s+(?:book|guide|checklist|chart|report|lesson|account|notes|handout|worksheet|manual|leaflet|entry|dictionary)\s+(?:says|said|names|notes|describes|mentions|lists|recommends|explains|distinguishes|gives|states|suggests)\b`)
	// A persona tic: one adjective in about 1 of 20 persona answers teaches the student a verbal habit.
	tic          = regexp.MustCompile(`(?i)\btidy\b`)
	n64Probe     = regexp.MustCompile(`(?i)\b(?:N64|Nintendo 64)\b`)
	bareNo       = regexp.MustCompile(`^\s*No[.,!;:]`)
	reviewedName = regexp.MustCompile(`^reviewed-v(\d+)\.json$`)
)

// bindAccepted rejects ambiguous or stale review references before filtering.
// Seal verification must precede this recorded digest binding check.
func bindAccepted(b bundle) (map[string]candidate, error) {
	byID := make(map[string]candidate, len(b.Drafts.Candidates))
	for _, c := range b.Drafts.Candidates {
		if c.ID == "" {
			return nil, fmt.Errorf("candidate missing ID")
		}
		if _, exists := byID[c.ID]; exists {
			return nil, fmt.Errorf("duplicate candidate ID %q", c.ID)
		}
		byID[c.ID] = c
	}
	seen := map[string]bool{}
	for _, r := range b.Reviews {
		if seen[r.ID] {
			return nil, fmt.Errorf("duplicate review for candidate %q", r.ID)
		}
		seen[r.ID] = true
		if r.Verdict != "accept" {
			continue
		}
		c, ok := byID[r.ID]
		if !ok || !digestFormat.MatchString(r.SHA) || c.SHA != r.SHA {
			return nil, fmt.Errorf("accepted candidate %q has missing or mismatched digest", r.ID)
		}
		if strings.ContainsAny(c.ID, "\t\r\n") {
			return nil, fmt.Errorf("accepted candidate ID contains a TSV delimiter")
		}
		if len(c.Messages) != 2 || c.Messages[0].Role != "user" || c.Messages[1].Role != "assistant" ||
			strings.TrimSpace(c.Messages[0].Content) == "" || strings.TrimSpace(c.Messages[1].Content) == "" {
			return nil, fmt.Errorf("accepted candidate %q must contain a nonempty user/assistant pair", r.ID)
		}
	}
	return byID, nil
}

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
	if sourceMention.MatchString(a) || docCites.MatchString(a) {
		out = append(out, "source_mention")
	}
	if contextLeaning.MatchString(q) || docLeaning.MatchString(q) {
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
	if tic.MatchString(a) {
		out = append(out, "tic")
	}
	return out
}

func main() {
	out := flag.String("out", "", "output directory (kept.tsv, dropped.tsv, summary.json)")
	skipPath := flag.String("skip", "", "Lead skip list (unit_id<TAB>reason)")
	supPath := flag.String("superseded", "", "superseded list (unit_id<TAB>replacement run root)")
	criticRoots := flag.String("critic-roots", "", "comma-separated run roots requiring the new critic pass")
	noShare := flag.Float64("bare-no-share", 0.05, "largest share of kept answers that may open with a bare No.")
	ticShare := flag.Float64("tic-share", 0.01, "largest share of kept answers that may use the persona tic word")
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
	capped := map[string][]row{}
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
		if strings.ContainsAny(root, "\t\r\n") {
			fmt.Fprintln(os.Stderr, "run root contains a TSV delimiter")
			os.Exit(1)
		}
		dirs, _ := filepath.Glob(filepath.Join(root, "units", "*", "*"))
		sort.Strings(dirs)
		for _, dir := range dirs {
			// Unit folders also hold files (plan.sha256, source.jsonl); only persona folders carry reviews.
			if fi, err := os.Stat(dir); err != nil || !fi.IsDir() {
				continue
			}
			path, err := selectedReviewed(dir, required[root])
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
			if path == "" {
				continue
			}
			unit, label := filepath.Base(filepath.Dir(dir)), filepath.Base(dir)
			if strings.ContainsAny(unit+label, "\t\r\n") {
				fmt.Fprintln(os.Stderr, "unit or label contains a TSV delimiter")
				os.Exit(1)
			}
			data, err := os.ReadFile(path)
			if err != nil {
				fmt.Fprintln(os.Stderr, err)
				os.Exit(1)
			}
			var b bundle
			if b, err = verifiedBundle(data); err != nil {
				fmt.Fprintf(os.Stderr, "%s: %v\n", path, err)
				os.Exit(1)
			}
			byID, err := bindAccepted(b)
			if err != nil {
				fmt.Fprintf(os.Stderr, "%s: %v\n", path, err)
				os.Exit(1)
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
				// A bare "No." or the tic word is a habit across the set, not a defect in
				// one answer: such answers are capped below, not dropped outright.
				if len(reasons) == 1 && (reasons[0] == "bare_no" || reasons[0] == "tic") {
					capped[reasons[0]] = append(capped[reasons[0]], row{line, r.SHA})
					continue
				}
				for _, why := range reasons {
					counts[why]++
				}
				dropped = append(dropped, line+"\t"+strings.Join(reasons, ","))
			}
		}
	}
	// Admit capped answers in candidate-SHA order up to each share of the clean set.
	clean := len(kept)
	for _, c := range []struct {
		why   string
		share float64
	}{{"bare_no", *noShare}, {"tic", *ticShare}} {
		rows := capped[c.why]
		sort.Slice(rows, func(i, j int) bool { return rows[i].sha < rows[j].sha })
		limit := int(c.share * float64(clean) / (1 - c.share))
		for i, r := range rows {
			if i < limit {
				kept = append(kept, r.text)
				continue
			}
			counts[c.why+"_over_cap"]++
			dropped = append(dropped, r.text+"\t"+c.why+"_over_cap")
		}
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
