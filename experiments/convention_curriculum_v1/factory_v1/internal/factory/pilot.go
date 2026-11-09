package factory

import (
	"bufio"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/appleguy/zkit/go/atomicfile"
)

const ProvisionalTokenizerLabel = "PROVISIONAL-TOKENIZER"

type TokenizerProfile struct {
	Path                   string `json:"path"`
	SHA256                 string `json:"sha256"`
	VocabularySize         int    `json:"vocabulary_size"`
	EOSID                  int    `json:"eos_id"`
	EncodeSpecialTokens    bool   `json:"encode_special_tokens"`
	SpecialTokenPolicy     string `json:"special_token_policy"`
	ExpressiveByteCoverage bool   `json:"expressive_byte_coverage"`
}

type SmokeOptions struct {
	PlanPath            string
	TokenizerPath       string
	TokenizerSHA256     string
	EOSID               int
	EncodeSpecialTokens bool
	Label               string
	AllowPartial        bool
}

type SmokeRouteReport struct {
	ConceptUnits            int      `json:"concept_units"`
	Drafts                  int      `json:"drafts"`
	CriticAccepts           int      `json:"critic_accepts"`
	ProvisionalAdmittedRows int      `json:"provisional_admitted_rows"`
	ProvisionalPositions    int64    `json:"provisional_text_positions"`
	Yield                   float64  `json:"yield"`
	ModelWallNanos          int64    `json:"model_wall_nanos"`
	Usage                   Usage    `json:"model_usage_tokens"`
	UsagePer1KPositions     *float64 `json:"model_tokens_per_1k_provisional_positions,omitempty"`
	DisagreementSamples     []string `json:"critic_disagreement_samples,omitempty"`
}

type SmokeReport struct {
	Schema                  string                      `json:"schema"`
	Label                   string                      `json:"label"`
	Tokenizer               TokenizerProfile            `json:"tokenizer"`
	PlanSHA256              string                      `json:"plan_sha256"`
	RunStatus               string                      `json:"run_status"`
	RunnerStatus            string                      `json:"runner_status"`
	PacerStopReason         string                      `json:"pacer_stop_reason,omitempty"`
	OverallWallNanos        int64                       `json:"overall_wall_nanos"`
	Routes                  map[string]SmokeRouteReport `json:"routes"`
	TextOutput              bool                        `json:"text_output"`
	NativeCompileStatus     string                      `json:"native_compile_status"`
	LedgerAdmissionStatus   string                      `json:"ledger_admission_status"`
	FrozenCheckerStatus     string                      `json:"frozen_checker_status"`
	FrozenCheckerOutput     json.RawMessage             `json:"frozen_checker_output,omitempty"`
	AuditBatchStatus        string                      `json:"audit_batch_status"`
	SubscriptionUsageStatus string                      `json:"subscription_usage_status"`
	DedupStatus             string                      `json:"dedup_status"`
	RoleContaminationStatus string                      `json:"role_contamination_status"`
	DevSuiteStatus          string                      `json:"sco524_r1_dev_suite_status"`
	QualifiedExamplesPath   string                      `json:"qualified_examples_path,omitempty"`
	DroppedExamples         int                         `json:"dropped_examples"`
	DropReasons             map[string]int              `json:"drop_reasons"`
	PacerLane               string                      `json:"pacer_lane"`
	ModelCallsExecuted      bool                        `json:"model_calls_executed"`
}

type tokenizerJSON struct {
	Model struct {
		Type         string         `json:"type"`
		Vocab        map[string]int `json:"vocab"`
		ByteFallback bool           `json:"byte_fallback"`
	} `json:"model"`
	PreTokenizer struct {
		Type string `json:"type"`
	} `json:"pre_tokenizer"`
	AddedTokens []struct {
		Content string `json:"content"`
		ID      int    `json:"id"`
		Special bool   `json:"special"`
	} `json:"added_tokens"`
}

type exportedExample struct {
	ID              string `json:"id"`
	Format          string `json:"format"`
	Generator       string `json:"generator"`
	Reviewer        string `json:"reviewer"`
	AssistantTokens []int  `json:"assistant_tokens"`
	Messages        []struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	} `json:"messages"`
}

func ValidateTokenizerProfile(path, expectedSHA string, eosID int, encodeSpecialTokens bool) (TokenizerProfile, error) {
	profile := TokenizerProfile{Path: path, SHA256: expectedSHA, VocabularySize: 16_384, EOSID: eosID,
		EncodeSpecialTokens:    encodeSpecialTokens,
		SpecialTokenPolicy:     "encode_special_tokens was requested; Forge counts text with add_special_tokens=false, and native EOS serialization is not implemented here",
		ExpressiveByteCoverage: false}
	if path == "" || len(expectedSHA) != 64 || eosID != 1 || !encodeSpecialTokens {
		return profile, errors.New("tokenizer requires an explicit SHA, EOS=1, and encode_special_tokens=true")
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return profile, err
	}
	sum := sha256.Sum256(data)
	if got := hex.EncodeToString(sum[:]); got != expectedSHA {
		return profile, fmt.Errorf("tokenizer SHA mismatch: got %s", got)
	}
	var tok tokenizerJSON
	if err := json.Unmarshal(data, &tok); err != nil {
		return profile, fmt.Errorf("parse tokenizer JSON: %w", err)
	}
	if tok.Model.Type != "BPE" || tok.PreTokenizer.Type != "ByteLevel" || len(tok.Model.Vocab) != profile.VocabularySize {
		return profile, fmt.Errorf("expected a 16,384-entry ByteLevel BPE tokenizer, got model=%q pretokenizer=%q vocab=%d", tok.Model.Type, tok.PreTokenizer.Type, len(tok.Model.Vocab))
	}
	ids := make(map[int]string, len(tok.Model.Vocab))
	for token, id := range tok.Model.Vocab {
		if id < 0 || id >= profile.VocabularySize {
			return profile, fmt.Errorf("token %q has id outside 0..16383", token)
		}
		if previous, ok := ids[id]; ok {
			return profile, fmt.Errorf("token id %d is shared by %q and %q", id, previous, token)
		}
		ids[id] = token
	}
	eosFound := false
	for _, token := range tok.AddedTokens {
		if token.Content == "<|t64_eos|>" && token.ID == eosID && token.Special {
			eosFound = true
		}
	}
	if !eosFound {
		return profile, errors.New("tokenizer does not declare <|t64_eos|> as special token id 1")
	}
	for _, token := range byteLevelAlphabet() {
		if _, ok := tok.Model.Vocab[token]; !ok {
			return profile, fmt.Errorf("ByteLevel base symbol %q is absent; expressive-vocabulary filter cannot be proven", token)
		}
	}
	profile.ExpressiveByteCoverage = true
	return profile, nil
}

func byteLevelAlphabet() []string {
	var retained []int
	for b := 33; b <= 126; b++ {
		retained = append(retained, b)
	}
	for b := 161; b <= 172; b++ {
		retained = append(retained, b)
	}
	for b := 174; b <= 255; b++ {
		retained = append(retained, b)
	}
	used := map[int]bool{}
	for _, b := range retained {
		used[b] = true
	}
	result := make([]string, 256)
	for _, b := range retained {
		result[b] = string(rune(b))
	}
	for b, extra := 0, 0; b < 256; b++ {
		if used[b] {
			continue
		}
		result[b] = string(rune(256 + extra))
		extra++
	}
	return result
}

// RunSmoke preserves text records, qualifies against the provisional tokenizer,
// and never appends provisional rows to the frozen ledger.
func RunSmoke(ctx context.Context, opts PipelineOptions, smoke SmokeOptions) (SmokeReport, error) {
	if smoke.Label != ProvisionalTokenizerLabel {
		return SmokeReport{}, fmt.Errorf("smoke output label must be %s", ProvisionalTokenizerLabel)
	}
	profile, err := ValidateTokenizerProfile(smoke.TokenizerPath, smoke.TokenizerSHA256, smoke.EOSID, smoke.EncodeSpecialTokens)
	if err != nil {
		return SmokeReport{}, err
	}
	if err := RequirePrivateOutput(opts.OutputRoot); err != nil {
		return SmokeReport{}, err
	}
	report := SmokeReport{Schema: "t64-factory-smoke-v1", Label: smoke.Label, Tokenizer: profile,
		RunStatus: "not_started", Routes: map[string]SmokeRouteReport{}, TextOutput: false,
		NativeCompileStatus:     "not_run: native tokenizer serialization is not implemented; only Forge text-token counts are available",
		LedgerAdmissionStatus:   "not_admitted: provisional tokenizer and frozen ledger pin differ",
		AuditBatchStatus:        "not_run: audit-batch requires a native export bound to the frozen checker pin",
		DedupStatus:             "not_run: blocked before Forge by missing NAR invoker",
		SubscriptionUsageStatus: "unavailable: factory records NAR token counts, not subscription quota consumption",
		RoleContaminationStatus: "not_run: no role index was consulted; lockbox content remains unopened",
		DevSuiteStatus:          "not_run: SCO-524 R1 dev suite was not supplied to this factory run",
		DropReasons:             map[string]int{}, PacerLane: opts.PacerLane}
	checkerOutput, checkerErr := RunContractCheck(ctx, opts.RepoRoot, "verify")
	if checkerErr != nil {
		report.FrozenCheckerStatus = "failed"
	} else {
		report.FrozenCheckerStatus = "passed"
	}
	if json.Valid(checkerOutput) {
		report.FrozenCheckerOutput = append(json.RawMessage(nil), checkerOutput...)
	}
	if checkerErr != nil {
		return report, fmt.Errorf("frozen contract verify failed: %w", checkerErr)
	}
	planData, err := os.ReadFile(smoke.PlanPath)
	if err != nil {
		return report, fmt.Errorf("read smoke plan: %w", err)
	}
	var plan Plan
	if err := json.Unmarshal(planData, &plan); err != nil {
		return report, fmt.Errorf("parse smoke plan: %w", err)
	}
	if err := ValidatePlan(plan); err != nil {
		return report, err
	}
	if opts.Invoker == nil {
		planData, err := os.ReadFile(smoke.PlanPath)
		if err != nil {
			return report, fmt.Errorf("read smoke plan: %w", err)
		}
		report.PlanSHA256 = shaText(string(planData))
		report.RunStatus = "blocked_no_nar_invoker"
		report.RunnerStatus = "unavailable: authorized Paperclip NAR ModelInvoker was not supplied"
		if err := saveSmokeReport(opts.OutputRoot, report); err != nil {
			return report, err
		}
		return report, errors.New("pilot not started: authorized Paperclip NAR ModelInvoker was not supplied; direct model CLI execution is disabled")
	}
	report.RunnerStatus = "Paperclip NAR ModelInvoker supplied; provider execution not independently verified"
	started := time.Now()
	run, runErr := RunPlan(ctx, opts, smoke.PlanPath, smoke.AllowPartial)
	report.PlanSHA256 = run.PlanSHA256
	report.OverallWallNanos = run.WallNanos
	for _, unit := range run.UnitResults {
		report.ModelCallsExecuted = report.ModelCallsExecuted || len(unit.CallReceipts) > 0
	}
	if run.StoppedByPacer {
		report.RunStatus = "blocked_by_pacer"
		report.PacerStopReason = run.PacerStopReason
	} else if runErr != nil {
		report.RunStatus = "failed"
	} else {
		report.RunStatus = "author_critic_complete"
	}
	if runErr != nil {
		_ = saveSmokeReport(opts.OutputRoot, report)
		return report, runErr
	}
	if report.OverallWallNanos == 0 {
		report.OverallWallNanos = time.Since(started).Nanoseconds()
	}
	if run.StoppedByPacer {
		if err := saveSmokeReport(opts.OutputRoot, report); err != nil {
			return report, err
		}
		return report, fmt.Errorf("pilot stopped before model calls: %s", run.PacerStopReason)
	}

	reviewed := make([]string, 0)
	for _, unit := range run.UnitResults {
		superseded, err := leadAuditSuperseded(unit.UnitID, opts.OutputRoot)
		if err != nil {
			return report, err
		}
		if superseded != "" {
			continue
		}
		for _, bundle := range unit.Bundles {
			if bundle.ReviewedPath != "" && bundle.Accepted > 0 {
				reviewed = append(reviewed, bundle.ReviewedPath)
			}
		}
	}
	if len(reviewed) == 0 {
		report.RunStatus = "no_critic_accepted_bundles"
		if err := saveSmokeReport(opts.OutputRoot, report); err != nil {
			return report, err
		}
		return report, errors.New("no reviewed bundles are eligible for provisional export")
	}
	exportDir := filepath.Join(filepath.Clean(opts.OutputRoot), "provisional-export")
	if _, err := os.Stat(exportDir); errors.Is(err, os.ErrNotExist) {
		args, err := BuildForgeExportArgs(reviewed, smoke.TokenizerPath, smoke.TokenizerSHA256, exportDir)
		if err != nil {
			return report, err
		}
		if _, err := RunForge(ctx, opts.RepoRoot, args...); err != nil {
			return report, err
		}
	} else if err != nil {
		return report, err
	}
	if err := requireFiles(filepath.Join(exportDir, "examples.jsonl"), filepath.Join(exportDir, "report.json")); err != nil {
		return report, fmt.Errorf("incomplete existing provisional export: %w", err)
	}
	qualified, drops, err := qualifyExamples(ctx, opts.RepoRoot, filepath.Join(exportDir, "examples.jsonl"), smoke, profile, plan, run)
	if err != nil {
		return report, err
	}
	qualifiedPath := filepath.Join(filepath.Clean(opts.OutputRoot), "provisional-qualified.jsonl")
	if err := atomicfile.Write(qualifiedPath, qualified, 0o600); err != nil {
		return report, err
	}
	report.QualifiedExamplesPath = qualifiedPath
	report.TextOutput = true
	report.DedupStatus = "Forge candidate/question dedup ran within the generated pilot bundles only"
	report.DroppedExamples = drops.Total
	report.DropReasons = drops.ByReason
	report.Routes = summarizeSmokeRoutes(run, drops.Admitted)
	if err := saveSmokeReport(opts.OutputRoot, report); err != nil {
		return report, err
	}
	return report, nil
}

type dropSummary struct {
	Total    int
	Admitted []exportedExample
	ByReason map[string]int
}

func qualifyExamples(ctx context.Context, repoRoot, path string, smoke SmokeOptions, profile TokenizerProfile, plan Plan, run PlanRunReport) ([]byte, dropSummary, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, dropSummary{}, err
	}
	defer f.Close()
	var output strings.Builder
	summary := dropSummary{ByReason: map[string]int{}}
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		var example exportedExample
		if err := json.Unmarshal(scanner.Bytes(), &example); err != nil {
			return nil, summary, fmt.Errorf("parse Forge export row: %w", err)
		}
		reason := ""
		if len(example.AssistantTokens) == 0 {
			reason = "missing_token_counts"
		} else {
			assistantIndex := 0
			for _, msg := range example.Messages {
				if msg.Role != "assistant" {
					continue
				}
				if assistantIndex >= len(example.AssistantTokens) {
					reason = "assistant_token_shape_mismatch"
					break
				}
				count := example.AssistantTokens[assistantIndex]
				assistantIndex++
				if example.Format == "prose" {
					if count > 96 {
						reason = "story_over_96_tokens"
						break
					}
				} else if count < 24 || count > 64 {
					reason = "answer_outside_24_64_tokens"
					break
				}
				lint, err := RunContractCheck(ctx, repoRoot, "persona-lint", "--text", msg.Content, "--tokens", fmt.Sprint(count))
				if err != nil {
					reason = "persona_lint_hard_hit"
					break
				}
				var hits []map[string]any
				if err := json.Unmarshal(lint, &hits); err != nil {
					return nil, summary, fmt.Errorf("parse persona-lint output: %w", err)
				}
				if len(hits) != 0 {
					reason = "persona_lint_hit"
					break
				}
			}
			if reason == "" && assistantIndex != len(example.AssistantTokens) {
				reason = "assistant_token_shape_mismatch"
			}
		}
		if reason != "" {
			summary.Total++
			summary.ByReason[reason]++
			continue
		}
		// Marshal only the individual example to preserve its original contract fields.
		var row map[string]any
		if err := json.Unmarshal(scanner.Bytes(), &row); err != nil {
			return nil, summary, err
		}
		if err := annotatePilotRecord(row, plan, run); err != nil {
			return nil, summary, err
		}
		row["pilot_label"] = smoke.Label
		row["provisional_eos_token_id"] = smoke.EOSID
		row["encode_special_tokens_requested"] = smoke.EncodeSpecialTokens
		row["expressive_byte_coverage"] = profile.ExpressiveByteCoverage
		var positions int64 = 1 // provisional text-token counts plus one configured EOS position.
		for _, count := range example.AssistantTokens {
			positions += int64(count)
		}
		row["provisional_text_assistant_positions"] = positions
		encoded, err := json.Marshal(row)
		if err != nil {
			return nil, summary, err
		}
		output.Write(encoded)
		output.WriteByte('\n')
		summary.Admitted = append(summary.Admitted, example)
	}
	if err := scanner.Err(); err != nil {
		return nil, summary, err
	}
	return []byte(output.String()), summary, nil
}

func summarizeSmokeRoutes(run PlanRunReport, admitted []exportedExample) map[string]SmokeRouteReport {
	result := map[string]SmokeRouteReport{}
	for route, stats := range run.Routes {
		result[route] = SmokeRouteReport{ConceptUnits: stats.ConceptUnits, Drafts: stats.Drafts,
			CriticAccepts: stats.CriticAccepts, ModelWallNanos: stats.CallWallNanos, Usage: stats.Usage,
			DisagreementSamples: []string{}}
	}
	for _, example := range admitted {
		route := ""
		switch {
		case example.Generator == "codex/gpt-6-luna" && example.Reviewer == "native-fleet/qwen@qwen3.8-27b-3090":
			route = "gpt-qwen"
		case example.Generator == "codex/gpt-6-luna" && example.Reviewer == "codex/gpt-6.1-terra":
			route = "luna-terra"
		case example.Generator == "native-fleet/qwen@qwen3.8-27b-3090" && example.Reviewer == "codex/gpt-6-luna":
			route = "qwen-gpt"
		default:
			continue
		}
		stats := result[route]
		stats.ProvisionalAdmittedRows++
		for _, count := range example.AssistantTokens {
			stats.ProvisionalPositions += int64(count)
		}
		stats.ProvisionalPositions++ // one terminal EOS per record
		result[route] = stats
	}
	for _, unit := range run.UnitResults {
		stats := result[unit.Route]
		for _, sample := range unit.Disagreements {
			if len(stats.DisagreementSamples) == 8 {
				break
			}
			stats.DisagreementSamples = append(stats.DisagreementSamples, sample)
		}
		result[unit.Route] = stats
	}
	for route, stats := range result {
		if stats.Drafts > 0 {
			stats.Yield = float64(stats.ProvisionalAdmittedRows) / float64(stats.Drafts)
		}
		if stats.Usage.Known && stats.ProvisionalPositions > 0 {
			value := float64(stats.Usage.TotalTokens) * 1000 / float64(stats.ProvisionalPositions)
			stats.UsagePer1KPositions = &value
		}
		result[route] = stats
	}
	return result
}

func saveSmokeReport(root string, report SmokeReport) error {
	data, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	reportPath := filepath.Join(filepath.Clean(root), "pilot-report.json")
	if err := RequirePrivateOutput(reportPath); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(reportPath), 0o700); err != nil {
		return err
	}
	return atomicfile.Write(reportPath, append(data, '\n'), 0o600)
}

// Annotate only from saved, plan-bound call receipts, never inferred controls.
func annotatePilotRecord(row map[string]any, plan Plan, run PlanRunReport) error {
	raw, ok := row["source_ids"].([]any)
	if !ok || len(raw) != 1 {
		return errors.New("pilot row must cite exactly one P2 source")
	}
	id, ok := raw[0].(string)
	if !ok {
		return errors.New("invalid source id")
	}
	var unit *Unit
	for i := range plan.Units {
		if plan.Units[i].Source.SourceID == id {
			unit = &plan.Units[i]
			break
		}
	}
	if unit == nil || unit.Source.P2 == nil {
		return errors.New("pilot row source not bound to P2 plan")
	}
	var result *UnitResult
	for i := range run.UnitResults {
		if run.UnitResults[i].UnitID == unit.UnitID {
			result = &run.UnitResults[i]
			break
		}
	}
	if result == nil {
		return errors.New("pilot row has no matching unit receipts")
	}
	var author, critic *CallReceipt
	for i := range result.CallReceipts {
		r := &result.CallReceipts[i]
		if r.Role == "author" {
			author = r
		}
		if r.Role == "critic" {
			critic = r
		}
	}
	if author == nil || critic == nil || author.Isolation == nil || critic.Isolation == nil || author.Model != plan.RouteBinding.Author.Model || critic.Model != plan.RouteBinding.Critic.Model || author.CriticFamilyClass != plan.RouteBinding.ReviewClass() || critic.CriticFamilyClass != plan.RouteBinding.ReviewClass() {
		return errors.New("pilot row lacks matching model and isolation receipts")
	}
	row["p2_doc_ids"] = []string{id}
	row["p2_source_family"] = unit.Source.P2.SourceFamily
	row["critic_family"] = plan.RouteBinding.ReviewClass()
	row["author_model"] = author.Model
	row["critic_model"] = critic.Model
	row["author_route"] = author.Route
	row["critic_route"] = critic.Route
	row["author_isolation"] = author.Isolation
	row["critic_isolation"] = critic.Isolation
	row["accepted_for_training"] = false
	row["admission_status"] = "unreviewed_requires_independent_family_and_screening"
	return nil
}
