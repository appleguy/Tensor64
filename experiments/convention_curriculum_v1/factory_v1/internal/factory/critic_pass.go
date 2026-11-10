package factory

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
)

type CriticPassReport struct {
	Units    int `json:"units"`
	Accepted int `json:"accepted"`
	Rejected int `json:"rejected"`
	Timeouts int `json:"timeouts"`
	Errors   int `json:"errors"`
}

// RunCriticPass preserves earlier results, drafts, and cursors. Unknown effects are held.
func RunCriticPass(ctx context.Context, repo string, roots []string, inv ModelInvoker, timeout time.Duration, limit int, critic string) (CriticPassReport, error) {
	var report CriticPassReport
	for _, root := range roots {
		root, _ = filepath.Abs(root)
		if err := RequirePrivateOutput(root); err != nil {
			return report, err
		}
		var run struct {
			UnitResults []UnitResult `json:"unit_results"`
		}
		if err := readJSON(filepath.Join(root, "run-report.json"), &run); err != nil {
			return report, err
		}
		for _, u := range run.UnitResults {
			if !criticEligible(u.Outcome) {
				continue
			}
			skip, err := leadAuditSkip(u.UnitID)
			if err != nil {
				return report, err
			}
			if skip != "" {
				continue
			}
			skip, err = leadAuditSuperseded(u.UnitID, root)
			if err != nil {
				return report, err
			}
			if skip != "" {
				continue
			}
			if limit > 0 && report.Units >= limit {
				return report, nil
			}
			report.Units++
			for _, b := range u.Bundles {
				if b.Stage != "qa" && b.Stage != "persona" {
					return report, fmt.Errorf("unexpected stage %q", b.Stage)
				}
				dir := filepath.Dir(b.DraftsPath)
				if filepath.Dir(dir) != filepath.Join(root, "units", u.UnitID) {
					return report, fmt.Errorf("draft path outside unit: %s", b.DraftsPath)
				}
				author, err := criticDraftAuthor(b.DraftsPath, u.AuthorFamily)
				if err != nil {
					return report, err
				}
				route, err := criticPassRoute(author, critic)
				if err != nil {
					return report, err
				}
				final := filepath.Join(dir, "qa-critic-reviewed.json")
				held := filepath.Join(dir, "qa-critic-held-v4.json")
				if _, err := os.Stat(final); errors.Is(err, os.ErrNotExist) {
					if data, err := os.ReadFile(held); err == nil {
						var h struct {
							Outcome string `json:"outcome"`
						}
						if json.Unmarshal(data, &h) != nil {
							return report, fmt.Errorf("bad hold %s", held)
						}
						var detail map[string]json.RawMessage
						if err := json.Unmarshal(data, &detail); err != nil {
							return report, err
						}
						if _, ok := detail["drafts"]; !ok {
							sidecar := filepath.Join(dir, "qa-critic-held-drafts.json")
							if _, err := os.Stat(sidecar); errors.Is(err, os.ErrNotExist) {
								var h2 struct {
									Error string `json:"error"`
								}
								if err := json.Unmarshal(data, &h2); err != nil {
									return report, err
								}
								if err := writeCriticHold(sidecar, b.DraftsPath, h.Outcome, h2.Error); err != nil {
									return report, err
								}
							} else if err != nil {
								return report, err
							}
						}
						if h.Outcome == "critic_timeout" {
							report.Timeouts += b.DraftCount
						} else {
							report.Errors += b.DraftCount
						}
						continue
					} else if !errors.Is(err, os.ErrNotExist) {
						return report, err
					}
					promptPath := filepath.Join(dir, "qa-critic-prompt-v4.txt")
					if _, err := runForgeFile(ctx, repo, promptPath, "critic", "--drafts", b.DraftsPath); err != nil {
						return report, err
					}
					prompt, err := os.ReadFile(promptPath)
					if err != nil {
						return report, err
					}
					prompt = append(prompt, []byte("\nPILOT LENGTH GATE: accept only ordinary assistant answers within 24–64 tokens under the selected student tokenizer; stories may use up to 96. Do not accept padded or EOS-marked text.\n")...)
					n, err := countCallIntents(root)
					if err != nil {
						return report, err
					}
					opts := PipelineOptions{RepoRoot: repo, OutputRoot: root, RouteBinding: route, Invoker: inv, Timeout: timeout, MaxCalls: 400, RenewableBudget: true, sessionStartCalls: n, criticPass: true}
					response, _, err := invokeRecorded(ctx, opts, route.Critic.Family, "critic", string(prompt), outputSchema("critic"), filepath.Join(dir, "calls", "qa-critic-pass-v4-"+critic))
					if err != nil {
						outcome := "critic_error"
						if errors.Is(err, context.DeadlineExceeded) || strings.Contains(strings.ToLower(err.Error()), "timeout") {
							outcome = "critic_timeout"
							report.Timeouts += b.DraftCount
						} else {
							report.Errors += b.DraftCount
						}
						if err := writeCriticHold(held, b.DraftsPath, outcome, err.Error()); err != nil {
							return report, err
						}
						fmt.Fprintf(os.Stderr, "%s %s: %s\n", u.UnitID, b.Stage, outcome)
						continue
					}
					err = criticRejectionReasons(response)
					if err == nil {
						_, err = RunForge(ctx, repo, "bind-review", "--drafts", b.DraftsPath, "--reviews", response, "--reviewer", route.Critic.Model, "--out", final)
					}
					if err != nil {
						report.Errors += b.DraftCount
						if e := writeCriticHold(held, b.DraftsPath, "critic_invalid", err.Error()); e != nil {
							return report, e
						}
						continue
					}
				} else if err != nil {
					return report, err
				}
				bundle, err := readReviewBundle(final)
				if err != nil {
					return report, err
				}
				for _, r := range bundle.Reviews {
					if criticAccepted(r.Verdict) {
						report.Accepted++
					} else {
						report.Rejected++
					}
				}
			}
		}
	}
	return report, nil
}

func criticEligible(outcome string) bool {
	return outcome == "drafted_critic_deferred" || outcome == "critic_accepted_unclean"
}
func criticAccepted(verdict string) bool { return verdict == "accept" }

// Each candidate is accounted for even when no review could be bound.
func writeCriticHold(path, drafts, outcome, reason string) error {
	var batch struct {
		Candidates []struct {
			ID  string `json:"candidate_id"`
			SHA string `json:"candidate_sha256"`
		} `json:"candidates"`
	}
	if err := readJSON(drafts, &batch); err != nil {
		return err
	}
	if len(batch.Candidates) == 0 {
		return errors.New("empty held draft batch")
	}
	records := make([]map[string]string, 0, len(batch.Candidates))
	for _, c := range batch.Candidates {
		records = append(records, map[string]string{"candidate_id": c.ID, "candidate_sha256": c.SHA, "outcome": outcome, "reason": reason})
	}
	data, err := json.MarshalIndent(map[string]any{"outcome": outcome, "error": reason, "drafts": records}, "", "  ")
	if err != nil {
		return err
	}
	return writeNew(path, append(data, '\n'))
}

func criticRejectionReasons(path string) error {
	var payload struct {
		Reviews []struct {
			Verdict string   `json:"verdict"`
			Defects []string `json:"defects"`
		} `json:"reviews"`
	}
	if err := readJSON(path, &payload); err != nil {
		return err
	}
	for _, review := range payload.Reviews {
		if review.Verdict != "accept" {
			found := false
			for _, reason := range review.Defects {
				if strings.TrimSpace(reason) != "" {
					found = true
					break
				}
			}
			if !found {
				return errors.New("rejected draft has no reason")
			}
		}
	}
	return nil
}

// Critic-only historical gpt drafts use the catalog identity and a cross-family local reviewer.
func criticPassRoute(author, selection string) (RouteBinding, error) {
	model := "local/glm-5.3-flash"
	switch selection {
	case "glm":
	case "sabi":
		model = "local/w680-sabi-noema"
	case "deepseek-4090":
		if author != "local/deepseek-v4.1-flash" {
			model = "local/deepseek-v4.1-flash-maya-s-4090"
		}
	default:
		return RouteBinding{}, fmt.Errorf("unknown critic %q", selection)
	}
	if author == "codex/gpt-6-luna" {
		a, err := knownModel(author)
		if err != nil {
			return RouteBinding{}, err
		}
		c, err := knownModel(model)
		if err != nil {
			return RouteBinding{}, err
		}
		return RouteBinding{Author: a, Critic: c}, nil
	}
	return NewRouteBinding(author, model)
}

// Read the generator bound to the actual normalized drafts; never infer Sabi
// from a shard name or silently relabel historic Luna-authored examples.
func criticDraftAuthor(path, reportedFamily string) (string, error) {
	var drafts struct {
		Candidates []struct {
			Generator string `json:"generator"`
		} `json:"candidates"`
	}
	if err := readJSON(path, &drafts); err != nil {
		return "", err
	}
	if len(drafts.Candidates) == 0 {
		return "", errors.New("drafts have no candidates")
	}
	author := drafts.Candidates[0].Generator
	for _, c := range drafts.Candidates {
		if c.Generator != author {
			return "", errors.New("mixed generators in critic batch")
		}
	}
	binding, err := knownModel(author)
	if err != nil {
		return "", err
	}
	if binding.Family != reportedFamily {
		return "", fmt.Errorf("draft generator %s family %s differs from run report %s", author, binding.Family, reportedFamily)
	}
	return author, nil
}
