package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

func report(out string, ss []Source) error {
	paths, err := filepath.Glob(filepath.Join(out, "raw/*/receipt.json"))
	if err != nil {
		return err
	}
	var runs []Run
	byID := map[string]Source{}
	for _, s := range ss {
		byID[s.ID] = s
	}
	type ReviewItem struct {
		ID                 string `json:"id"`
		Author             string `json:"author"`
		Question           string `json:"question"`
		Source             Source `json:"source"`
		Pair               Pair   `json:"pair"`
		AnswerSHA          string `json:"answer_sha256"`
		AuthorFamily       string `json:"author_family"`
		PlannedJudgeFamily string `json:"planned_judge_family"`
	}
	var pending []ReviewItem
	for _, path := range paths {
		b, e := os.ReadFile(path)
		if e != nil {
			return e
		}
		var r Run
		if e = json.Unmarshal(b, &r); e != nil {
			return e
		}
		runs = append(runs, r)
		if r.State != "raw_unreviewed" {
			continue
		}
		b, e = os.ReadFile(filepath.Join(filepath.Dir(path), "response.json"))
		if e != nil {
			return e
		}
		batch, e := validate(b, ss)
		if e != nil {
			return e
		}
		for _, p := range batch.Pairs {
			pb, e := json.Marshal(p)
			if e != nil {
				return e
			}
			pending = append(pending, ReviewItem{fmt.Sprintf("review-%03d", len(pending)+1), r.Author, questions[p.ID], byID[p.ID], p, digest(pb), r.Family, "qwen"})
		}
	}
	if err := writeJSON(filepath.Join(out, "pending-cross-family-review.json"), pending); err != nil {
		return err
	}
	if err := writeJSON(filepath.Join(out, "summary.json"), runs); err != nil {
		return err
	}
	var b strings.Builder
	b.WriteString("# T-39 author matrix — partial text calibration\n\nHOST / UNCLEAN. Six Codex cells produced 36 pairs (72 answers); **zero pairs admitted**. This is a timing/usage baseline, not a quality ranking or a completed corpus.\n\n")
	b.WriteString("| Evidence row / author | Effort | Pairs | Batch seconds | Seconds/raw pair | Model input/output tokens | Mean words/answer (proxy) | Text marker | Acceptance | Mean student tokens | Native EOS | Factual errors | Persona | Cost/accepted |\n|---|---|---:|---:|---:|---|---:|---|---|---|---|---|---|---|\n")
	var seconds float64
	totalPairs := 0
	var inTokens, outTokens int
	for i, r := range runs {
		var usage struct {
			Input  int `json:"input_tokens"`
			Output int `json:"output_tokens"`
		}
		_ = json.Unmarshal(r.Usage, &usage)
		seconds += r.Wall
		totalPairs += r.Pairs
		inTokens += usage.Input
		outTokens += usage.Output
		denom := max(1, r.Pairs)
		fmt.Fprintf(&b, "| C%d / `%s` | %s | %d | %.2f | %.2f | %d / %d | %.2f | %d/%d | unmeasured | unknown | unknown | unmeasured | unmeasured | undefined |\n", i+1, r.Author, r.Effort, r.Pairs, r.Wall, r.Wall/float64(denom), usage.Input, usage.Output, float64(r.Words)/float64(2*denom), r.EndMarkers, r.Pairs*2)
	}
	locals := []struct{ ID, Route, Reason string }{
		{"L1", "fleet:qwen3.8-27b-3090", "Advertised loaded; fresh exact GPU mapping/queue admission not established through the checked read-only model surface. No inference submitted."},
		{"L2", "fleet:deepseek-v4.1-flash-maya-s-4090", "Documented Maya route uses GPU0; no fresh non-GPU0 attestation. Excluded by this issue's GPU0 prohibition."},
		{"L3", "maya:glm-5.3-flash", "Loaded on Mac, but both live observations showed active=1 and queued=4. Deferred without adding load or changing residency."},
		{"F1", "factory:sonnet", "T-25 remains in progress; its landed CLI is inspect/plan only. Reuse the end-to-end route after it lands; no fork or independent Sonnet runner created."},
	}
	for _, local := range locals {
		for _, effort := range []string{"low/off", "high/on"} {
			fmt.Fprintf(&b, "| %s / `%s` | %s | 0 | — | — | — | — | — | unmeasured | unknown | unknown | unmeasured | unmeasured | undefined |\n", local.ID, local.Route, effort)
		}
	}
	b.WriteString("\nDeferred cells:\n\n")
	for _, local := range locals {
		fmt.Fprintf(&b, "- %s: %s\n", local.ID, local.Reason)
	}
	fmt.Fprintf(&b, "\nMeasured Codex generation total: %.2f seconds, %d raw pairs, %d model input tokens and %d output tokens. Each receipt preserves cached/reasoning usage separately. Usage is model telemetry, not student length or quota points. Cost per accepted pair and accepted pairs/hour are undefined until review and admission.\n", seconds, totalPairs, inTokens, outTokens)
	b.WriteString("\n## Missing coverage and qualification\n\n- Every Codex cell covers 6/40 requested source families; the remaining 34 lack the requested ready pilot input. T-25's existing planner reports only four pairable credited clusters. This independent text calibration uses six approved TRAIN starter packets (including fiction and persona), with source hashes checked against the frozen credited registry; it does not represent the T-25 pilot. No held-overlap, dev, selection, confirmation or lockbox content was opened for authoring.\n- Observed topic counts are retro 2, science 1, English/story 1, conversation 1, persona 1. These are not the target 35/25/20/15/5 shares. No 40-family or population-quality claim follows.\n- The tokenizer-of-record artifact/path/SHA/EOS is not supplied by T-25's current adapter. The old b6f63c50 control is deliberately not substituted. Student length, expressive-vocabulary filtering and native EOS remain unmeasured. A literal `<EOS>` is only a text boundary; 72/72 markers do not prove native EOS compliance.\n- T-34 is in review, but its assigned canonical directory contains only README.md at this run's check. Its `score_panel.go` and rubric were not available for reuse. No held-out question panel was read.\n- All Codex variants are conservatively classified as the OpenAI family. No same-family semantic scoring was performed. `pending-cross-family-review.json` binds 36 review items to exact answer hashes and embedded sources, planned judge family Qwen. It is a durable pending packet, not a running inference job, admission receipt or scheduled retry.\n- Raw drafts, prompts, CLI argv, events, stderr and receipts are private and write-once in `raw/`. The author command refuses an existing run directory. This run never modifies the accepted ledger.\n- No paid API, Runpod, GPU0 request, model load/unload, admission change, WRX shell command or console action occurred.\n\n## Spot sample\n\nTwo of 36 pairs (5.56%) were manually inspected by the S3 Sol agent: Luna-high/controller-versions and Terra-low/ultra-identity. The controller pair preserves the original-versus-Switch distinction and optional Rumble Pak; the identity pair states no vision or past-session memory. No issue was observed in those narrow checks. This is an agent spot check, not independent human review or cross-family scoring; it does not establish an error rate or qualify any answer.\n\n## T-26 recommendation\n\nKeep the production author mix unchanged until native-token and independent review evidence exists. For the next *calibration*, prioritize Luna-low C2, with matched controls Terra-high C5 and Sol-low C4; these rows expose different timing/output budgets, not demonstrated quality differences. Complete Qwen L1 and GLM L3 as both authors and cross-family judges once serving capacity is available; keep DeepSeek L2 excluded until a permitted non-GPU0 route is attested. Reuse T-25 F1 when its full author/critic route lands. Randomize order, repeat batches, and rank by accepted pairs/hour and usage/accepted pair after qualification. Do not choose a production mix from this single, serial, unrandomized batch.\n\n## Evidence and continuation\n\nPrivate root: `/Volumes/NVM/Tensor64-Private/working/author_matrix_v1/t39-s3/`. `summary.json` contains machine-readable metrics; `sources.json` freezes source packets; `pending-cross-family-review.json` holds the 36 pending reviews; local models/status snapshots and T-25/T-34 issue snapshots record the limits. `evidence-manifest.json` binds file sizes and digests. Raw responses must be reused, never regenerated over their paths. The accepted directory intentionally contains no admitted JSONL yet.\n")
	if err := writeNew(filepath.Join(out, "MATRIX.md"), []byte(b.String())); err != nil {
		return err
	}
	type Entry struct {
		Path  string `json:"path"`
		Bytes int64  `json:"bytes"`
		SHA   string `json:"sha256"`
	}
	var manifest []Entry
	err = filepath.WalkDir(out, func(path string, d os.DirEntry, e error) error {
		if e != nil {
			return e
		}
		if d.IsDir() {
			return nil
		}
		data, e := os.ReadFile(path)
		if e != nil {
			return e
		}
		rel, e := filepath.Rel(out, path)
		if e != nil {
			return e
		}
		manifest = append(manifest, Entry{rel, int64(len(data)), digest(data)})
		return nil
	})
	if err != nil {
		return err
	}
	return writeJSON(filepath.Join(out, "evidence-manifest.json"), manifest)
}
