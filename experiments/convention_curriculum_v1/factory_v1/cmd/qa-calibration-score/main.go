package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"strings"
)

type Key struct {
	ID    string `json:"id"`
	Label string `json:"label"`
}
type Review struct {
	ID      string         `json:"id"`
	Verdict string         `json:"verdict"`
	Scores  map[string]int `json:"scores"`
	Defects []string       `json:"defects"`
	// CandidateID is the production critic schema's name for ID (prompts/06_critic.md).
	CandidateID string `json:"candidate_id"`
}
type count struct {
	Total    int `json:"total"`
	Accepted int `json:"accepted"`
	Rejected int `json:"rejected"`
}
type result struct {
	ByClass     map[string]count       `json:"by_class"`
	ScoreSpread map[string]map[int]int `json:"score_spread"`
	Pass        bool                   `json:"pass"`
}

func evaluate(key []Key, reviews []Review) (result, error) {
	out := result{ByClass: map[string]count{}, ScoreSpread: map[string]map[int]int{}}
	classes := map[string]string{}
	totals := map[string]int{}
	for _, k := range key {
		if k.ID == "" || classes[k.ID] != "" {
			return out, fmt.Errorf("duplicate/empty key %q", k.ID)
		}
		c := k.Label
		if strings.HasPrefix(c, "synthetic_") {
			c = "synthetic_bad"
		}
		if c != "synthetic_bad" && c != "real_bad" && c != "good" {
			return out, fmt.Errorf("unknown class %q", c)
		}
		classes[k.ID] = c
		totals[c]++
	}
	for _, c := range []string{"synthetic_bad", "real_bad", "good"} {
		if totals[c] != 30 {
			return out, fmt.Errorf("class %s has %d, want 30", c, totals[c])
		}
	}
	if len(reviews) != len(key) {
		return out, fmt.Errorf("received %d reviews for %d candidates", len(reviews), len(key))
	}
	seen := map[string]bool{}
	for _, r := range reviews {
		if r.ID == "" {
			r.ID = r.CandidateID
		} else if r.CandidateID != "" && r.CandidateID != r.ID {
			return out, fmt.Errorf("review id %q disagrees with candidate_id %q", r.ID, r.CandidateID)
		}
		c := classes[r.ID]
		if c == "" || seen[r.ID] {
			return out, fmt.Errorf("unknown or duplicate review %q", r.ID)
		}
		seen[r.ID] = true
		if r.Verdict != "accept" && r.Verdict != "repair" && r.Verdict != "reject" {
			return out, fmt.Errorf("invalid verdict for %s", r.ID)
		}
		if len(r.Scores) != 4 {
			return out, fmt.Errorf("invalid score fields for %s", r.ID)
		}
		for _, name := range []string{"correctness", "coherence", "usefulness", "voice"} {
			v, ok := r.Scores[name]
			if !ok || v < 0 || v > 4 {
				return out, fmt.Errorf("invalid %s score for %s", name, r.ID)
			}
			if r.Verdict == "accept" && v < 3 {
				return out, fmt.Errorf("contradictory acceptance for %s", r.ID)
			}
			if out.ScoreSpread[name] == nil {
				out.ScoreSpread[name] = map[int]int{}
			}
			out.ScoreSpread[name][v]++
		}
		if r.Verdict == "accept" && len(r.Defects) != 0 {
			return out, fmt.Errorf("acceptance with defects for %s", r.ID)
		}
		if r.Verdict != "accept" {
			valid := false
			for _, d := range r.Defects {
				if strings.TrimSpace(d) != "" {
					valid = true
				}
			}
			if !valid {
				return out, fmt.Errorf("missing reject reason for %s", r.ID)
			}
		}
		n := out.ByClass[c]
		n.Total++
		if r.Verdict == "accept" {
			n.Accepted++
		} else {
			n.Rejected++
		}
		out.ByClass[c] = n
	}
	out.Pass = out.ByClass["synthetic_bad"].Rejected >= 24 && out.ByClass["real_bad"].Rejected >= 15 && out.ByClass["good"].Accepted >= 21
	return out, nil
}
func main() {
	keyPath := flag.String("key", "", "key JSON")
	responsePath := flag.String("response", "", "response JSON")
	flag.Parse()
	if *keyPath == "" || *responsePath == "" || flag.NArg() != 0 {
		fmt.Fprintln(os.Stderr, "usage: qa-calibration-score --key KEY.json --response RESPONSE.json")
		os.Exit(2)
	}
	var keys []Key
	var resp struct {
		Reviews []Review `json:"reviews"`
	}
	data, err := os.ReadFile(*keyPath)
	if err == nil {
		err = json.Unmarshal(data, &keys)
	}
	if err == nil {
		data, err = os.ReadFile(*responsePath)
	}
	if err == nil {
		err = json.Unmarshal(data, &resp)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	res, err := evaluate(keys, resp.Reviews)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	data, _ = json.MarshalIndent(res, "", "  ")
	fmt.Println(string(data))
	if !res.Pass {
		os.Exit(3)
	}
}
