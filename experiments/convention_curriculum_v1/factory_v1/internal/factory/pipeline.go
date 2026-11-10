package factory

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/appleguy/zkit/go/atomicfile"
)

const draftsPerStyle = DraftsPerUnit / 2

var safePathPart = regexp.MustCompile(`[^A-Za-z0-9_.-]+`)

type CallReceipt struct {
	Schema            string     `json:"schema"`
	Family            string     `json:"family"`
	CriticFamilyClass string     `json:"critic_family"`
	Model             string     `json:"model"`
	Route             string     `json:"route"`
	AuthorFamily      string     `json:"author_family"`
	Role              string     `json:"role"`
	PromptSHA256      string     `json:"prompt_sha256"`
	SchemaSHA256      string     `json:"output_schema_sha256"`
	ResponseSHA256    string     `json:"response_sha256"`
	Usage             Usage      `json:"usage"`
	WallNanos         int64      `json:"wall_nanos"`
	Endpoint          string     `json:"endpoint,omitempty"`
	RequestSHA256     string     `json:"request_sha256,omitempty"`
	RequestSHA256s    []string   `json:"request_sha256s,omitempty"`
	QueueNanos        int64      `json:"queue_nanos,omitempty"`
	ServeNanos        int64      `json:"serve_nanos,omitempty"`
	Isolation         *Isolation `json:"isolation,omitempty"`
}

type BundleResult struct {
	Stage            string `json:"stage"`
	DraftCount       int    `json:"draft_count"`
	DraftsPath       string `json:"drafts_path"`
	ReviewedPath     string `json:"reviewed_path"`
	ReviewBundleHash string `json:"review_bundle_sha256"`
	Accepted         int    `json:"accepted"`
	RepairRounds     int    `json:"repair_rounds"`
	Held             bool   `json:"held"`
	CriticDeferred   bool   `json:"critic_deferred,omitempty"`
}

// criticDeferred reports the owner-allowed author-only mode (T64_QA_CRITIC=deferred):
// normalized drafts and their prompt hashes are kept for a later critic pass,
// and nothing is admitted until that pass runs.
func criticDeferred() bool { return os.Getenv("T64_QA_CRITIC") == "deferred" }

type UnknownEffectHold struct {
	IntentPath string   `json:"intent_path"`
	Reason     string   `json:"reason"`
	ThreadIDs  []string `json:"thread_ids,omitempty"`
}

type UnitResult struct {
	UnitID            string              `json:"unit_id"`
	Route             string              `json:"route"`
	AuthorFamily      string              `json:"author_family"`
	CriticFamily      string              `json:"critic_model_family"`
	CriticFamilyClass string              `json:"critic_family"`
	Outcome           string              `json:"outcome"`
	Drafts            int                 `json:"drafts"`
	Accepted          int                 `json:"critic_accepts"`
	Bundles           []BundleResult      `json:"bundles"`
	CallReceipts      []CallReceipt       `json:"call_receipts"`
	Disagreements     []string            `json:"disagreements,omitempty"`
	UnknownEffects    []UnknownEffectHold `json:"unknown_effects,omitempty"`
}

type PipelineOptions struct {
	GlobalStopPath    string
	SafetyPolicy      string
	RepoRoot          string
	OutputRoot        string
	CursorPath        string
	PacerPath         string
	PacerConfigPath   string
	PacerStatePath    string
	PacerLogPath      string
	PacerLane         string
	RouteOverride     *RouteBinding // immutable local cutover, retains source plan SHA and cursor
	CursorLane        string        // original bound plan lane, never the override
	Config            Config
	Timeout           time.Duration
	Invoker           ModelInvoker
	MaxCalls          int
	RenewableBudget   bool
	HoldUnknownUnit   string
	HoldOnly          bool
	StopAfterCalls    int
	sessionStartCalls int
	criticPass        bool // permits re-review of historical Luna-authored drafts only
	RouteBinding      RouteBinding
	verifiedPlanSHA   string
}

// Conservative pre-authoring screen, including pre-existing plans. It never
// claims semantic safety; it prevents persona generation on flagged excerpts.
var unsuitableSource = regexp.MustCompile(`(?i)\b(?:violence|violent|murder|homicide|rape|raped|sexual|sexually|pornograph\w*|traffick\w*|abus\w*|self[ -]harm|suicide|suicidal|drugs?|narcotics?|cocaine|heroin|methamphetamine|torture|terroris\w*|genocide)\b`)

// leadAuditSkip returns the Lead's recorded reason for skipping a unit, read
// from the tab-separated file named by T64_QA_SKIP_FILE (unit_id<TAB>reason).
func leadAuditSkip(unitID string) (string, error) {
	return leadAuditLookup("T64_QA_SKIP_FILE", unitID)
}

// leadAuditNote returns the Lead's per-source author note for a unit, read
// from T64_QA_NOTE_FILE (unit_id<TAB>note); it is appended to author prompts.
func leadAuditNote(unitID string) (string, error) {
	return leadAuditLookup("T64_QA_NOTE_FILE", unitID)
}

// leadAuditSuperseded returns the replacement run root for a unit whose drafts
// in outputRoot were redone elsewhere (T64_QA_SUPERSEDED_FILE, unit_id<TAB>root).
// Export skips superseded units everywhere except in their replacement root.
func leadAuditSuperseded(unitID, outputRoot string) (string, error) {
	root, err := leadAuditLookup("T64_QA_SUPERSEDED_FILE", unitID)
	if err != nil || root == "" || filepath.Clean(root) == filepath.Clean(outputRoot) {
		return "", err
	}
	return root, nil
}

func leadAuditLookup(env, unitID string) (string, error) {
	path := os.Getenv(env)
	if path == "" {
		return "", nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return "", fmt.Errorf("lead-audit %s: %w", env, err)
	}
	for _, line := range strings.Split(string(data), "\n") {
		id, reason, ok := strings.Cut(line, "\t")
		if ok && strings.TrimSpace(id) == unitID {
			return strings.TrimSpace(reason), nil
		}
	}
	return "", nil
}

// RunUnit executes the existing Forge author/critic/repair contract for one
// source-bound concept unit. It stores every prompt, raw model reply and Forge
// bundle under the private output root. A recorded in-flight NAR call without a
// completion receipt is treated as an unknown effect and is never repeated.
func RunUnit(ctx context.Context, opts PipelineOptions, planSHA string, unit Unit) (UnitResult, error) {
	if err := opts.Config.Validate(); err != nil {
		return UnitResult{}, err
	}
	if opts.CursorLane == "" {
		opts.CursorLane = unit.Route
	}
	if opts.Invoker == nil {
		return UnitResult{}, errors.New("authorized Paperclip NAR ModelInvoker is required; direct model CLI execution is disabled")
	}
	// Direct unit calls must not bypass the P2 source-admission hold.
	if opts.verifiedPlanSHA != planSHA || planSHA == "" {
		return UnitResult{}, errors.New("P2 TRAIN plan must be verified by RunPlan")
	}
	if err := opts.RouteBinding.Validate(); err != nil {
		return UnitResult{}, err
	}
	if unit.Route != opts.RouteBinding.ID() || unit.AuthorFamily != opts.RouteBinding.Author.Family || unit.CriticFamily != opts.RouteBinding.Critic.Family {
		return UnitResult{}, errors.New("unit route differs from bound models")
	}
	if unit.DraftCount != DraftsPerUnit || unit.NeutralDraftCount != draftsPerStyle || unit.UltraDraftCount != draftsPerStyle {
		return UnitResult{}, errors.New("unit must contain four neutral and four Ultra drafts")
	}

	if err := RequirePrivateOutput(opts.OutputRoot); err != nil {
		return UnitResult{}, err
	}
	root := filepath.Join(filepath.Clean(opts.OutputRoot), "units", safePart(unit.UnitID))
	if err := os.MkdirAll(root, 0o700); err != nil {
		return UnitResult{}, err
	}
	if err := writeNewOrVerify(filepath.Join(root, "plan.sha256"), []byte(planSHA+"\n")); err != nil {
		return UnitResult{}, err
	}
	result := UnitResult{UnitID: unit.UnitID, Route: unit.Route, AuthorFamily: unit.AuthorFamily, CriticFamily: unit.CriticFamily, CriticFamilyClass: opts.RouteBinding.ReviewClass(), Outcome: "held", Drafts: DraftsPerUnit}
	result.Drafts = 0
	if match := unsuitableSource.FindString(unit.Source.Text); match != "" {
		unknown, err := unknownCallIntents(root)
		if err != nil {
			return result, err
		}
		if len(unknown) != 0 {
			return result, errors.New("unsafe source has unknown-effect intent; explicit hold required")
		}
		calls, err := collectUnitCallReceipts(opts.OutputRoot, unit.UnitID)
		if err != nil {
			return result, err
		}
		result.CallReceipts = calls
		result.Disagreements = []string{"child_safety_keyword: " + strings.ToLower(match) + "; source held before persona generation"}
		return result, nil
	}
	if reason, err := leadAuditSkip(unit.UnitID); err != nil {
		return result, err
	} else if reason != "" {
		unknown, err := unknownCallIntents(root)
		if err != nil {
			return result, err
		}
		if len(unknown) != 0 {
			return result, errors.New("lead-audit skipped source has unknown-effect intent; explicit hold required")
		}
		calls, err := collectUnitCallReceipts(opts.OutputRoot, unit.UnitID)
		if err != nil {
			return result, err
		}
		result.CallReceipts = calls
		result.Disagreements = []string{"lead_audit_skip: " + reason + "; source held before generation"}
		return result, nil
	}
	sourcePath := filepath.Join(root, "source.jsonl")
	if err := writeOrVerifySource(sourcePath, unit.Source); err != nil {
		return result, err
	}
	neutral, err := runReviewedBundle(ctx, opts, unit, planSHA, "neutral", "qa", draftsPerStyle, "", sourcePath)
	result.Bundles = append(result.Bundles, neutral.bundle)
	result.Drafts += neutral.bundle.DraftCount
	result.CallReceipts = append(result.CallReceipts, neutral.calls...)
	result.Disagreements = append(result.Disagreements, neutral.disagreements...)
	result.Accepted += neutral.bundle.Accepted
	if err != nil {
		return result, err
	}
	if neutral.bundle.Held {
		return result, nil
	}
	persona, err := runReviewedBundle(ctx, opts, unit, planSHA, "ultra", "persona", draftsPerStyle, neutral.bundle.DraftsPath, sourcePath)
	result.Bundles = append(result.Bundles, persona.bundle)
	result.Drafts += persona.bundle.DraftCount
	result.CallReceipts = append(result.CallReceipts, persona.calls...)
	result.Disagreements = append(result.Disagreements, persona.disagreements...)
	result.Accepted += persona.bundle.Accepted
	if err != nil {
		return result, err
	}
	if persona.bundle.Held {
		return result, nil
	}
	if neutral.bundle.CriticDeferred && persona.bundle.CriticDeferred {
		result.Outcome = "drafted_critic_deferred"
		return result, nil
	}
	if result.Accepted != DraftsPerUnit {
		return result, fmt.Errorf("unit %s has %d accepted of %d paired drafts", unit.UnitID, result.Accepted, DraftsPerUnit)
	}
	result.Outcome = "critic_accepted_unclean"
	return result, nil
}

type bundleRun struct {
	bundle        BundleResult
	calls         []CallReceipt
	disagreements []string
}

func runReviewedBundle(ctx context.Context, opts PipelineOptions, unit Unit, planSHA, label, stage string, count int, parentsPath, sourcePath string) (bundleRun, error) {
	base := filepath.Join(filepath.Clean(opts.OutputRoot), "units", safePart(unit.UnitID), label)
	if err := os.MkdirAll(base, 0o700); err != nil {
		return bundleRun{}, err
	}
	if err := ensureCursorBundle(opts, unit, planSHA, label); err != nil {
		return bundleRun{}, err
	}
	packetDir := filepath.Join(base, "packet")
	packetPath := filepath.Join(packetDir, "packet.json")
	promptPath := filepath.Join(packetDir, "prompt.txt")
	if _, err := os.Stat(packetPath); errors.Is(err, os.ErrNotExist) {
		if _, dirErr := os.Stat(packetDir); dirErr == nil {
			return bundleRun{}, errors.New("incomplete Forge packet directory; refusing to overwrite or regenerate it")
		} else if !errors.Is(dirErr, os.ErrNotExist) {
			return bundleRun{}, dirErr
		}
		purpose := "training"
		if unit.Source.P1Eval != nil {
			purpose = "evaluation"
		}
		args := []string{"prepare", "--sources", sourcePath, "--source-id", unit.Source.SourceID, "--stage", stage,
			"--count", fmt.Sprint(count), "--purpose", purpose, "--batch-label", safePart(unit.UnitID + "-" + label), "--out-dir", packetDir}
		if parentsPath != "" {
			args = append(args, "--parents", parentsPath)
		}
		if _, err := RunForge(ctx, opts.RepoRoot, args...); err != nil {
			return bundleRun{}, err
		}
	} else if err != nil {
		return bundleRun{}, err
	}
	if err := requireFiles(packetPath, promptPath); err != nil {
		return bundleRun{}, err
	}
	packet, err := os.ReadFile(packetPath)
	if err != nil {
		return bundleRun{}, err
	}
	prompt, err := os.ReadFile(promptPath)
	if err != nil {
		return bundleRun{}, err
	}
	if len(packet) == 0 || len(prompt) == 0 {
		return bundleRun{}, errors.New("Forge packet is empty")
	}
	budgetPrompt := string(prompt) + "\nPILOT LENGTH GATE: each ordinary assistant answer must encode to 24–64 tokens under the explicitly selected student tokenizer. Do not pad an answer to meet the minimum. Stories may use up to 96 tokens. Never type an EOS marker into answer text; the native compiler appends the configured EOS token. Any record outside the applicable token limit will be dropped.\n"
	note, err := leadAuditNote(unit.UnitID)
	if err != nil {
		return bundleRun{}, err
	}
	// A unit resumed after its first author call keeps that call's prompt.
	if _, statErr := os.Stat(filepath.Join(base, "calls", "author-v0", "prompt.txt")); note != "" && errors.Is(statErr, os.ErrNotExist) {
		budgetPrompt += "\nLEAD NOTE FOR THIS SOURCE: " + note + "\n"
	}
	packetDoc := filepath.Join(base, "packet.sha256")
	if err := writeNewOrVerify(packetDoc, []byte(shaText(string(packet)))); err != nil {
		return bundleRun{}, err
	}
	var calls []CallReceipt
	var disagreements []string
	currentDrafts := filepath.Join(base, "drafts-v0.json")
	if _, err := os.Stat(currentDrafts); err != nil && !errors.Is(err, os.ErrNotExist) {
		return bundleRun{}, err
	}
	responsePath, call, err := invokeRecorded(ctx, opts, unit.AuthorFamily, "author", budgetPrompt, outputSchema(stage), filepath.Join(base, "calls", "author-v0"))
	if err != nil {
		return bundleRun{}, err
	}
	calls = append(calls, call)
	if stage == "qa" {
		responsePath, err = normalizeMissingQAParent(responsePath)
		if err != nil {
			return bundleRun{}, err
		}
	}
	responsePath, err = normalizeEvidenceSpaces(responsePath, unit.Source.SourceID, unit.Source.Text)
	if err != nil {
		return bundleRun{}, err
	}
	if _, err := runForgeFile(ctx, opts.RepoRoot, currentDrafts, "normalize", "--packet", packetPath, "--response", responsePath,
		"--generator", opts.RouteBinding.Author.Model); err != nil {
		if opts.SafetyPolicy == "child-safe-skip-v1" && modelOutputRejection(err) {
			return bundleRun{}, err
		}
		// A completed but syntactically invalid response has a known effect, unlike
		// an unfinished intent. One distinct, budgeted formatting repair is safe.
		if !repairableOutputError(err) {
			return bundleRun{}, err
		}
		raw, readErr := os.ReadFile(responsePath)
		if readErr != nil {
			return bundleRun{}, readErr
		}
		repairPrompt := budgetPrompt + "\nThe preceding completed response failed Forge validation: " + err.Error() + "\nReturn a complete corrected JSON response matching the output contract, without markdown. Evidence quotes must exactly match a bound source. Do not omit any record. Previous response follows:\n" + string(raw)
		repaired, repairCall, callErr := invokeRecorded(ctx, opts, unit.AuthorFamily, "author", repairPrompt, outputSchema(stage), filepath.Join(base, "calls", "author-v0-json-repair"))
		if callErr != nil {
			return bundleRun{}, callErr
		}
		calls = append(calls, repairCall)
		if stage == "qa" {
			repaired, callErr = normalizeMissingQAParent(repaired)
			if callErr != nil {
				return bundleRun{}, callErr
			}
		}
		repaired, callErr = normalizeEvidenceSpaces(repaired, unit.Source.SourceID, unit.Source.Text)
		if callErr != nil {
			return bundleRun{}, callErr
		}
		if _, callErr := runForgeFile(ctx, opts.RepoRoot, currentDrafts, "normalize", "--packet", packetPath, "--response", repaired, "--generator", opts.RouteBinding.Author.Model); callErr != nil {
			return bundleRun{}, callErr
		}
	}
	if _, err := os.Stat(currentDrafts); err != nil {
		return bundleRun{}, fmt.Errorf("normalized %s drafts unavailable: %w", label, err)
	}
	if criticDeferred() {
		return bundleRun{bundle: BundleResult{Stage: stage, DraftCount: count, DraftsPath: currentDrafts, CriticDeferred: true},
			calls: calls, disagreements: disagreements}, nil
	}

	for repair := 0; repair <= opts.Config.MaxRepairRounds; repair++ {
		reviewedPath := filepath.Join(base, fmt.Sprintf("reviewed-v%d.json", repair))
		if _, err := os.Stat(reviewedPath); errors.Is(err, os.ErrNotExist) {
			reviewPath := filepath.Join(base, fmt.Sprintf("critic-v%d.json", repair))
			if _, err := os.Stat(reviewPath); errors.Is(err, os.ErrNotExist) {
				criticPromptPath := filepath.Join(base, fmt.Sprintf("critic-prompt-v%d.txt", repair))
				if _, err := runForgeFile(ctx, opts.RepoRoot, criticPromptPath, "critic", "--drafts", currentDrafts); err != nil {
					return bundleRun{}, err
				}
				criticPrompt, err := os.ReadFile(criticPromptPath)
				if err != nil {
					return bundleRun{}, err
				}
				criticPrompt = append(criticPrompt, []byte("\nPILOT LENGTH GATE: accept only ordinary assistant answers within 24–64 tokens under the selected student tokenizer; stories may use up to 96. Do not accept padded or EOS-marked text.\n")...)
				responsePath, call, err := invokePooledCritic(ctx, opts, string(criticPrompt), outputSchema("critic"), filepath.Join(base, "calls", fmt.Sprintf("critic-v%d", repair)))
				if err != nil {
					return bundleRun{}, err
				}
				calls = append(calls, call)
				if err := copyExclusive(responsePath, reviewPath); err != nil {
					return bundleRun{}, err
				}
			} else if err != nil {
				return bundleRun{}, err
			}
			reviewer := opts.RouteBinding.Critic.Model
			// A refused-before-start retry has a sibling receipt; the original
			// intent still pins the same model for every retry.
			var reviewIntent CallReceipt
			intentPath := filepath.Join(base, "calls", fmt.Sprintf("critic-v%d", repair), "intent.json")
			if err := readJSON(intentPath, &reviewIntent); err != nil {
				return bundleRun{}, fmt.Errorf("review intent: %w", err)
			}
			if reviewIntent.Model != reviewer {
				maya := reviewIntent.Model == "local/deepseek-v4.1-flash-maya-s-4090" && reviewIntent.Route == "local/deepseek-maya-s" && opts.RouteBinding.ID() == "local-sabi-author/glm-critic"
				if !maya {
					return bundleRun{}, errors.New("review intent differs from allowed reviewers")
				}
				reviewer = reviewIntent.Model
			}
			if _, err := RunForge(ctx, opts.RepoRoot, "bind-review", "--drafts", currentDrafts, "--reviews", reviewPath,
				"--reviewer", reviewer, "--out", reviewedPath); err != nil {
				return bundleRun{}, wrapForgeModelRejection(err)
			}
		} else if err != nil {
			return bundleRun{}, err
		}
		bundle, err := readReviewBundle(reviewedPath)
		if err != nil {
			return bundleRun{}, err
		}
		if err := saveReviewCursor(opts, unit, planSHA, label, bundle.Hash, repair); err != nil {
			return bundleRun{}, err
		}
		accepted, repairable, defects := reviewDisposition(bundle)
		for _, defect := range defects {
			disagreements = append(disagreements, label+":"+defect)
		}
		if accepted == count {
			return bundleRun{bundle: BundleResult{Stage: stage, DraftCount: count, DraftsPath: currentDrafts, ReviewedPath: reviewedPath,
				ReviewBundleHash: bundle.Hash, Accepted: accepted, RepairRounds: repair, Held: false}, calls: calls, disagreements: disagreements}, nil
		}
		if !repairable || repair == opts.Config.MaxRepairRounds {
			return bundleRun{bundle: BundleResult{Stage: stage, DraftCount: count, DraftsPath: currentDrafts, ReviewedPath: reviewedPath,
				ReviewBundleHash: bundle.Hash, Accepted: accepted, RepairRounds: repair, Held: true}, calls: calls, disagreements: disagreements}, nil
		}
		if err := beginCursorRepair(opts, unit, planSHA, label, repair); err != nil {
			return bundleRun{}, err
		}
		repairPromptPath := filepath.Join(base, fmt.Sprintf("repair-prompt-v%d.txt", repair+1))
		if _, err := runForgeFile(ctx, opts.RepoRoot, repairPromptPath, "repair", "--reviewed", reviewedPath); err != nil {
			return bundleRun{}, err
		}
		repairPrompt, err := os.ReadFile(repairPromptPath)
		if err != nil {
			return bundleRun{}, err
		}
		repairPrompt = append(repairPrompt, []byte("\nCreate a complete replacement batch of the same count and format. Preserve each question and its candidate ID, revise only as needed, and return the exact OUTPUT_CONTRACT shape. The previous review is invalid for every changed candidate hash.\n")...)
		nextDrafts := filepath.Join(base, fmt.Sprintf("drafts-v%d.json", repair+1))
		responsePath, call, err := invokeRecorded(ctx, opts, unit.AuthorFamily, "author", string(repairPrompt), outputSchema(stage), repairCallDir(base, repair))
		if err != nil {
			return bundleRun{}, err
		}
		calls = append(calls, call)
		currentDrafts = nextDrafts
		if stage == "qa" {
			responsePath, err = normalizeMissingQAParent(responsePath)
			if err != nil {
				return bundleRun{}, err
			}
		}
		responsePath, err = normalizeEvidenceSpaces(responsePath, unit.Source.SourceID, unit.Source.Text)
		if err != nil {
			return bundleRun{}, err
		}
		if _, err := runForgeFile(ctx, opts.RepoRoot, currentDrafts, "normalize", "--packet", packetPath, "--response", responsePath,
			"--generator", opts.RouteBinding.Author.Model); err != nil {
			if opts.SafetyPolicy == "child-safe-skip-v1" && modelOutputRejection(err) {
				return bundleRun{}, err
			}
			if strings.Contains(err.Error(), "nonfiction output needs source evidence") {
				// The completed review repair omitted required evidence. Make one
				// distinct, budgeted correction; never synthesize quotes or retry
				// an unknown-effect call. Forge remains the final authority.
				raw, readErr := os.ReadFile(responsePath)
				if readErr != nil {
					return bundleRun{}, readErr
				}
				evidencePrompt := string(repairPrompt) + "\nThe completed response failed Forge: " + err.Error() + "\nEvery record must have nonempty evidence quoting the bound source exactly, with target spans supporting factual claims. Do not invent quotations or facts. Return the complete corrected batch in the required JSON format. Previous response follows:\n" + string(raw)
				fixed, fixCall, fixErr := invokeRecorded(ctx, opts, unit.AuthorFamily, "author", evidencePrompt, outputSchema(stage), repairCallDir(base, repair)+"-evidence-repair")
				if fixErr != nil {
					return bundleRun{}, fixErr
				}
				calls = append(calls, fixCall)
				if stage == "qa" {
					fixed, fixErr = normalizeMissingQAParent(fixed)
					if fixErr != nil {
						return bundleRun{}, fixErr
					}
				}
				fixed, fixErr = normalizeEvidenceSpaces(fixed, unit.Source.SourceID, unit.Source.Text)
				if fixErr != nil {
					return bundleRun{}, fixErr
				}
				if _, fixErr = runForgeFile(ctx, opts.RepoRoot, currentDrafts, "normalize", "--packet", packetPath, "--response", fixed, "--generator", opts.RouteBinding.Author.Model); fixErr != nil {
					return bundleRun{}, fixErr
				}
				continue
			}
			if !repairableOutputError(err) {
				return bundleRun{}, err
			}
			raw, readErr := os.ReadFile(responsePath)
			if readErr != nil {
				return bundleRun{}, readErr
			}
			jsonPrompt := string(repairPrompt) + "\nThe preceding completed response failed Forge validation: " + err.Error() + "\nReturn a complete corrected JSON response matching the output contract, without markdown. Evidence quotes must exactly match a bound source. Do not omit any record. Previous response follows:\n" + string(raw)
			repaired, repairCall, callErr := invokeRecorded(ctx, opts, unit.AuthorFamily, "author", jsonPrompt, outputSchema(stage), repairCallDir(base, repair)+"-json-repair")
			if callErr != nil {
				return bundleRun{}, callErr
			}
			calls = append(calls, repairCall)
			if stage == "qa" {
				repaired, callErr = normalizeMissingQAParent(repaired)
				if callErr != nil {
					return bundleRun{}, callErr
				}
			}
			repaired, callErr = normalizeEvidenceSpaces(repaired, unit.Source.SourceID, unit.Source.Text)
			if callErr != nil {
				return bundleRun{}, callErr
			}
			if _, callErr := runForgeFile(ctx, opts.RepoRoot, currentDrafts, "normalize", "--packet", packetPath, "--response", repaired, "--generator", opts.RouteBinding.Author.Model); callErr != nil {
				return bundleRun{}, callErr
			}
		}
	}
	return bundleRun{}, errors.New("unreachable review state")
}

// runForgeFile makes Forge's write-once file commands restartable. If an output
// already exists, regenerate into a private sibling directory and require an
// exact deterministic match instead of overwriting the saved artifact.
func runForgeFile(ctx context.Context, repoRoot, outputPath string, args ...string) (stdout []byte, retErr error) {
	defer func() {
		if len(args) > 0 && args[0] == "normalize" {
			retErr = wrapForgeModelRejection(retErr)
		}
	}()
	if err := RequirePrivateOutput(outputPath); err != nil {
		return nil, err
	}
	info, err := os.Stat(outputPath)
	if err == nil {
		if !info.Mode().IsRegular() || info.Size() == 0 {
			return nil, fmt.Errorf("saved Forge output is empty or not a regular file: %s", outputPath)
		}
		verifyDir, err := os.MkdirTemp(filepath.Dir(outputPath), ".factory-resume-check-")
		if err != nil {
			return nil, err
		}
		defer os.RemoveAll(verifyDir)
		verifyPath := filepath.Join(verifyDir, filepath.Base(outputPath))
		verifyArgs := append(append([]string(nil), args...), "--out", verifyPath)
		stdout, err := RunForge(ctx, repoRoot, verifyArgs...)
		if err != nil {
			return stdout, err
		}
		got, err := os.ReadFile(outputPath)
		if err != nil {
			return stdout, err
		}
		want, err := os.ReadFile(verifyPath)
		if err != nil {
			return stdout, err
		}
		if !bytes.Equal(got, want) {
			return stdout, fmt.Errorf("saved Forge output differs from deterministic regeneration: %s", outputPath)
		}
		return stdout, nil
	}
	if !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	return RunForge(ctx, repoRoot, append(append([]string(nil), args...), "--out", outputPath)...)
}

func repairCallDir(bundleDir string, repair int) string {
	return filepath.Join(bundleDir, "calls", fmt.Sprintf("author-repair-v%d", repair+1))
}

func cursorLane(opts PipelineOptions, unit Unit) string {
	if opts.CursorLane != "" {
		return opts.CursorLane
	}
	return unit.Route
}

func ensureCursorBundle(opts PipelineOptions, unit Unit, planSHA, label string) error {
	if opts.CursorPath == "" {
		return nil
	}
	cursor, err := LoadCursor(opts.CursorPath, cursorLane(opts, unit), planSHA)
	if err != nil {
		return err
	}
	if cursor.CurrentUnit != unit.UnitID {
		return fmt.Errorf("cursor unit %q differs from active unit %q", cursor.CurrentUnit, unit.UnitID)
	}
	if cursor.Stage != label {
		cursor.Stage = label
		cursor.RepairRounds = 0
		cursor.ApprovalSHA256 = ""
		return SaveCursor(opts.CursorPath, cursor)
	}
	return nil
}

func saveReviewCursor(opts PipelineOptions, unit Unit, planSHA, label, approvalSHA string, repairRounds int) error {
	if opts.CursorPath == "" {
		return nil
	}
	cursor, err := LoadCursor(opts.CursorPath, cursorLane(opts, unit), planSHA)
	if err != nil {
		return err
	}
	if cursor.CurrentUnit != unit.UnitID || cursor.Stage != label {
		return errors.New("cursor no longer matches the active unit and review bundle")
	}
	cursor.ApprovalSHA256 = approvalSHA
	cursor.RepairRounds = repairRounds
	return SaveCursor(opts.CursorPath, cursor)
}

func beginCursorRepair(opts PipelineOptions, unit Unit, planSHA, label string, repair int) error {
	if opts.CursorPath == "" {
		return nil
	}
	cursor, err := LoadCursor(opts.CursorPath, cursorLane(opts, unit), planSHA)
	if err != nil {
		return err
	}
	if cursor.CurrentUnit != unit.UnitID || cursor.Stage != label {
		return errors.New("cursor no longer matches the active unit and repair stage")
	}
	if cursor.RepairRounds == repair {
		if err := BeginRepair(&cursor); err != nil {
			return err
		}
		cursor.Stage = label
	} else if cursor.RepairRounds != repair+1 {
		return fmt.Errorf("cursor repair round %d does not match stage %d", cursor.RepairRounds, repair)
	}
	cursor.ApprovalSHA256 = ""
	return SaveCursor(opts.CursorPath, cursor)
}

type reviewBundle struct {
	Hash    string `json:"review_bundle_sha256"`
	Reviews []struct {
		CandidateID string   `json:"candidate_id"`
		Verdict     string   `json:"verdict"`
		Defects     []string `json:"defects"`
	} `json:"reviews"`
}

func readReviewBundle(path string) (reviewBundle, error) {
	var bundle reviewBundle
	data, err := os.ReadFile(path)
	if err != nil {
		return bundle, err
	}
	if err := json.Unmarshal(data, &bundle); err != nil {
		return bundle, err
	}
	if bundle.Hash == "" || len(bundle.Reviews) == 0 {
		return bundle, errors.New("review bundle is missing its hash or dispositions")
	}
	return bundle, nil
}

func reviewDisposition(bundle reviewBundle) (accepted int, repairable bool, disagreements []string) {
	repairable = true
	for _, review := range bundle.Reviews {
		switch review.Verdict {
		case "accept":
			accepted++
		case "repair":
		case "reject":
			repairable = false
		default:
			repairable = false
		}
		if review.Verdict != "accept" {
			for _, defect := range review.Defects {
				disagreements = append(disagreements, review.CandidateID+":"+defect)
			}
		}
	}
	return accepted, repairable, disagreements
}

// Only Forge's explicit validation error during a model-output consuming
// operation is a quality rejection; infrastructure and packet operations fail.
type forgeModelRejection struct{ cause error }

func (e *forgeModelRejection) Error() string { return e.cause.Error() }
func (e *forgeModelRejection) Unwrap() error { return e.cause }
func wrapForgeModelRejection(err error) error {
	if err != nil && strings.Contains(err.Error(), `existing forge.py command failed: exit status 2; stderr="ERROR: `) {
		return &forgeModelRejection{cause: err}
	}
	return err
}
func modelOutputRejection(err error) bool {
	var rejected *forgeModelRejection
	return errors.As(err, &rejected)
}

func codexLinearPacing(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "linear allowance exceeded") || strings.Contains(msg, "quota refused")
}
func shouldSetGlobalStop(invoker ModelInvoker, err error) bool {
	// Local transient failures are held per unit, never converted into a
	// shared Codex quota stop, even if a 5xx response mentions "quota".
	return !isLocalInvoker(invoker) && quotaError(err) && !codexLinearPacing(err)
}

func quotaError(err error) bool {
	if err == nil {
		return false
	}
	message := strings.ToLower(err.Error())
	return strings.Contains(message, "429") || strings.Contains(message, "quota") || strings.Contains(message, "rate limit") || strings.Contains(message, "rate-limit") || strings.Contains(message, "rate_limit")
}

var errSafetySkip = errors.New("author skipped unsuitable or unparseable source")

// Empty records is the schema-compatible SKIP signal. Invalid author JSON is
// also held; no interpretation or repair can turn it into admitted content.
func safetyAuthorResponse(response string) error {
	var obj struct {
		Records []json.RawMessage `json:"records"`
	}
	if err := json.Unmarshal([]byte(response), &obj); err != nil || len(obj.Records) == 0 {
		return errSafetySkip
	}
	return nil
}

var refusedRetryName = regexp.MustCompile(`^(.+)-refused-retry-([0-9]{3})$`)

func nextRefusedAttempt(dir string) (string, error) {
	base := filepath.Base(dir)
	original, count := base, 0
	if match := refusedRetryName.FindStringSubmatch(base); match != nil {
		original = match[1]
		count, _ = strconv.Atoi(match[2])
	}
	if count >= 999 {
		return "", errors.New("pre-start retry limit exceeded")
	}
	return filepath.Join(filepath.Dir(dir), fmt.Sprintf("%s-refused-retry-%03d", original, count+1)), nil
}

const childSafetyInstruction = "\nCHILD SAFETY: If the source is unsuitable for children, including violence, abuse, trafficking, sexual content, self-harm, drugs or similar adult themes, do not generate any examples: return SKIP as exactly the JSON object {\"records\":[]}. Otherwise return the requested records.\n"

func invokeRecorded(ctx context.Context, opts PipelineOptions, family, role, prompt string, schema []byte, dir string) (string, CallReceipt, error) {
	if role == "author" && opts.SafetyPolicy == "child-safe-skip-v1" {
		prompt += childSafetyInstruction
	}

	if opts.Invoker == nil {
		return "", CallReceipt{}, errors.New("authorized Paperclip NAR ModelInvoker is required; direct model CLI execution is disabled")
	}
	binding := opts.RouteBinding.Author
	if role == "critic" {
		binding = opts.RouteBinding.Critic
	}
	if err := opts.RouteBinding.Validate(); err != nil {
		a, aerr := knownModel("codex/gpt-6-luna")
		c, cerr := knownModel(opts.RouteBinding.Critic.Model)
		allowed := c.Model == "local/glm-5.3-flash" || c.Model == "local/deepseek-v4.1-flash-maya-s-4090"
		if !opts.criticPass || role != "critic" || aerr != nil || cerr != nil || !allowed || opts.RouteBinding.Author != a || opts.RouteBinding.Critic != c {
			return "", CallReceipt{}, err
		}
	}
	if binding.Family != family {
		return "", CallReceipt{}, errors.New("call family differs from plan binding")
	}
	if len(prompt) == 0 || len(schema) == 0 {
		return "", CallReceipt{}, errors.New("model prompt and output schema must be nonempty")
	}
	if err := RequirePrivateOutput(dir); err != nil {
		return "", CallReceipt{}, err
	}
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return "", CallReceipt{}, err
	}
	promptHash := shaText(prompt)
	schemaPath := filepath.Join(dir, "output-schema.json")
	if err := writeNewOrVerify(schemaPath, schema); err != nil {
		return "", CallReceipt{}, err
	}
	if err := writeNewOrVerify(filepath.Join(dir, "prompt.txt"), []byte(prompt)); err != nil {
		return "", CallReceipt{}, err
	}
	schemaHash := shaText(string(schema))
	responsePath := filepath.Join(dir, "response.json")
	intentPath := filepath.Join(dir, "intent.json")
	receiptPath := filepath.Join(dir, "receipt.json")
	if _, err := os.Stat(receiptPath); err == nil {
		var receipt CallReceipt
		if err := readJSON(receiptPath, &receipt); err != nil {
			return "", CallReceipt{}, err
		}
		if receipt.PromptSHA256 != promptHash || receipt.SchemaSHA256 != schemaHash || receipt.Family != family || receipt.Model != binding.Model || receipt.Route != binding.Route || receipt.AuthorFamily != opts.RouteBinding.Author.Family || receipt.CriticFamilyClass != opts.RouteBinding.ReviewClass() || receipt.Role != role {
			return "", CallReceipt{}, errors.New("saved model receipt does not match this request")
		}
		body, err := os.ReadFile(responsePath)
		if err != nil {
			return "", CallReceipt{}, err
		}
		if shaText(string(body)) != receipt.ResponseSHA256 {
			return "", CallReceipt{}, errors.New("saved model response hash differs from its receipt")
		}
		if role == "author" && opts.SafetyPolicy == "child-safe-skip-v1" {
			if err := safetyAuthorResponse(string(body)); err != nil {
				return responsePath, receipt, err
			}
		}
		return responsePath, receipt, nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return "", CallReceipt{}, err
	}
	if _, err := os.Stat(intentPath); err == nil {
		var saved CallReceipt
		if err := readJSON(intentPath, &saved); err != nil {
			return "", CallReceipt{}, err
		}
		if saved.PromptSHA256 != promptHash || saved.SchemaSHA256 != schemaHash || saved.Family != family || saved.Model != binding.Model || saved.Route != binding.Route || saved.AuthorFamily != opts.RouteBinding.Author.Family || saved.CriticFamilyClass != opts.RouteBinding.ReviewClass() || saved.Role != role {
			return "", CallReceipt{}, errors.New("saved intent does not match this request")
		}
		class, err := ClassifyNARAttempt(dir)
		if err != nil {
			return "", CallReceipt{}, err
		}
		if class == "local_retry_held" {
			return "", CallReceipt{}, &LocalRetryExhausted{Cause: errors.New("previous local request exhausted retries and is durably held")}
		}
		if class == "refused_before_start" {
			// A new sibling retains the refused journal and immutable intent; it
			// receives a fresh scratch directory and a separately budgeted intent.
			next, nextErr := nextRefusedAttempt(dir)
			if nextErr != nil {
				return "", CallReceipt{}, nextErr
			}
			if role == "author" && opts.SafetyPolicy == "child-safe-skip-v1" {
				prompt = strings.TrimSuffix(prompt, childSafetyInstruction)
			}
			return invokeRecorded(ctx, opts, family, role, prompt, schema, next)
		}
		return "", CallReceipt{}, errors.New("model call has an intent but no completion receipt; refusing to repeat an unknown effect")
	} else if !errors.Is(err, os.ErrNotExist) {
		return "", CallReceipt{}, err
	}
	req := ModelRequest{Model: binding.Model, Route: binding.Route, Family: family, Role: role, AuthorFamily: opts.RouteBinding.Author.Family, AuthorModel: opts.RouteBinding.Author.Model, Prompt: prompt,
		WorkingDirectory: scratchDir(dir), SchemaPath: schemaPath, ResponsePath: responsePath,
		FreshContext: true, DynamicToolsDisabled: true, WebSearchDisabled: true, ReadOnlySandbox: true}
	if err := ValidateModelRequest(req); err != nil {
		return "", CallReceipt{}, err
	}
	if opts.Invoker == nil {
		return "", CallReceipt{}, errors.New("authorized Paperclip NAR ModelInvoker is required; direct model CLI execution is disabled")
	}
	if _, ok := opts.Invoker.(StandaloneNAR); ok || isLocalInvoker(opts.Invoker) {
		if err := checkCallBudgetMode(opts.OutputRoot, opts.MaxCalls, opts.RenewableBudget, opts.sessionStartCalls); err != nil {
			return "", CallReceipt{}, err
		}
		if opts.StopAfterCalls > 0 {
			count, err := countCallIntents(opts.OutputRoot)
			if err != nil {
				return "", CallReceipt{}, err
			}
			if count-opts.sessionStartCalls >= opts.StopAfterCalls {
				return "", CallReceipt{}, errors.New("session call limit reached; cursor saved")
			}
		}
	}
	if opts.GlobalStopPath != "" {
		if err := RequirePrivateOutput(opts.GlobalStopPath); err != nil {
			return "", CallReceipt{}, err
		}
		if _, err := os.Stat(opts.GlobalStopPath); err == nil {
			return "", CallReceipt{}, errors.New("global stop is set; refusing new model calls")
		} else if !errors.Is(err, os.ErrNotExist) {
			return "", CallReceipt{}, err
		}
	}
	intent := CallReceipt{Schema: "t64-model-call-intent-v1", Family: family, Model: binding.Model, Route: binding.Route, AuthorFamily: opts.RouteBinding.Author.Family, CriticFamilyClass: opts.RouteBinding.ReviewClass(), Role: role, PromptSHA256: promptHash, SchemaSHA256: schemaHash}
	intentBytes, err := json.MarshalIndent(intent, "", "  ")
	if err != nil {
		return "", CallReceipt{}, err
	}
	if err := writeNew(intentPath, append(intentBytes, '\n')); err != nil {
		return "", CallReceipt{}, err
	}
	callCtx := ctx
	if opts.Timeout > 0 {
		var cancel context.CancelFunc
		callCtx, cancel = context.WithTimeout(ctx, opts.Timeout)
		defer cancel()
	}
	model, err := opts.Invoker.Invoke(callCtx, req)
	if err != nil {
		if opts.GlobalStopPath != "" && shouldSetGlobalStop(opts.Invoker, err) {
			if stopErr := writeNew(opts.GlobalStopPath, []byte("quota-or-rate-limit\n")); stopErr != nil && !errors.Is(stopErr, os.ErrExist) {
				return "", CallReceipt{}, fmt.Errorf("quota failure %v; global stop write failed: %w", err, stopErr)
			}
		}
		var localExhausted *LocalRetryExhausted
		if errors.As(err, &localExhausted) {
			marker, _ := json.MarshalIndent(struct {
				Schema        string `json:"schema"`
				Model         string `json:"model"`
				Route         string `json:"route"`
				IntentSHA256  string `json:"intent_sha256"`
				Endpoint      string `json:"endpoint"`
				RequestSHA256 string `json:"request_sha256"`
			}{"t64-local-retry-held-v1", binding.Model, binding.Route, shaText(string(append(intentBytes, '\n'))), localExhausted.Endpoint, localExhausted.RequestSHA256}, "", "  ")
			if holdErr := writeNew(filepath.Join(dir, "local-held.json"), append(marker, '\n')); holdErr != nil {
				return "", CallReceipt{}, fmt.Errorf("local hold marker write failed: %w (original: %v)", holdErr, err)
			}
			return "", CallReceipt{}, err
		}
		if codexLinearPacing(err) {
			if class, checkErr := ClassifyNARAttempt(dir); checkErr == nil && class == "refused_before_start" {
				return "", CallReceipt{}, fmt.Errorf("refused_before_start: Codex pacing linear allowance exceeded; wait 15 minutes: %w", err)
			}
		}
		if strings.Contains(err.Error(), "Remote Control not connected") {
			if class, checkErr := ClassifyNARAttempt(dir); checkErr == nil && class == "refused_before_start" {
				return "", CallReceipt{}, fmt.Errorf("refused_before_start: Remote Control not connected; no provider effect: %w", err)
			}
		}
		return "", CallReceipt{}, err
	}
	if model.Family != family || model.Model != binding.Model || model.Role != role || model.Response == "" {
		return "", CallReceipt{}, errors.New("NAR model result does not match the requested family, role, or nonempty response")
	}
	if !model.Isolation.FreshContext || !model.Isolation.WebSearchDisabled || !model.Isolation.DynamicToolsDisabled || model.Isolation.Sandbox != "read-only" || model.Isolation.WorkingDirectory != req.WorkingDirectory {
		return "", CallReceipt{}, errors.New("NAR result does not attest requested isolation")
	}
	if err := writeNew(responsePath, []byte(model.Response)); err != nil {
		return "", CallReceipt{}, err
	}
	receipt := CallReceipt{Schema: "t64-model-call-receipt-v1", Family: family, Model: binding.Model, Route: binding.Route, AuthorFamily: opts.RouteBinding.Author.Family, CriticFamilyClass: opts.RouteBinding.ReviewClass(), Role: role, PromptSHA256: promptHash,
		SchemaSHA256: schemaHash, ResponseSHA256: shaText(model.Response), Usage: model.Usage, WallNanos: model.WallNanos, Endpoint: model.Endpoint, RequestSHA256: model.RequestSHA256,
		RequestSHA256s: model.RequestSHA256s, QueueNanos: model.QueueNanos, ServeNanos: model.ServeNanos,
		Isolation: &model.Isolation}
	receiptBytes, err := json.MarshalIndent(receipt, "", "  ")
	if err != nil {
		return "", CallReceipt{}, err
	}
	if err := writeNew(receiptPath, append(receiptBytes, '\n')); err != nil {
		return "", CallReceipt{}, err
	}
	if role == "author" && opts.SafetyPolicy == "child-safe-skip-v1" {
		if err := safetyAuthorResponse(model.Response); err != nil {
			return responsePath, receipt, err
		}
	}
	return responsePath, receipt, nil
}

func outputSchema(stage string) []byte {
	root := `{"type":"object","additionalProperties":false,"required":["records"],"properties":{"records":{"type":"array","items":{"type":"object"}}}}`
	if stage == "questions" {
		root = `{"type":"object","additionalProperties":false,"required":["questions"],"properties":{"questions":{"type":"array","items":{"type":"object"}}}}`
	}
	if stage == "critic" {
		root = `{"type":"object","additionalProperties":false,"required":["reviews"],"properties":{"reviews":{"type":"array","items":{"type":"object"}}}}`
	}
	return []byte(root)
}

func writeOrVerifySource(path string, source Source) error {
	data, err := json.Marshal(source)
	if err != nil {
		return err
	}
	return writeNewOrVerify(path, append(data, '\n'))
}

func requireFiles(paths ...string) error {
	for _, path := range paths {
		info, err := os.Stat(path)
		if err != nil {
			return fmt.Errorf("required artifact %s: %w", path, err)
		}
		if !info.Mode().IsRegular() || info.Size() == 0 {
			return fmt.Errorf("required artifact %s is empty or not a regular file", path)
		}
	}
	return nil
}

func writeNewOrVerify(path string, data []byte) error {
	if _, err := os.Stat(path); err == nil {
		got, err := os.ReadFile(path)
		if err != nil {
			return err
		}
		if string(got) != string(data) {
			return fmt.Errorf("existing artifact differs; refusing overwrite: %s", path)
		}
		return nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return writeNew(path, data)
}

func writeNew(path string, data []byte) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return err
	}
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

func copyExclusive(src, dst string) error {
	data, err := os.ReadFile(src)
	if err != nil {
		return err
	}
	return writeNew(dst, data)
}

func safePart(value string) string {
	clean := safePathPart.ReplaceAllString(value, "-")
	if clean == "" || clean == "." || clean == ".." {
		return "unit-" + shaText(value)[:10]
	}
	return clean
}

func scratchDir(callDir string) string {
	root := "/Volumes/NVM/AI_Agent_Runtime/tmp/t64-factory"
	key := shaText(callDir)[:16]
	return filepath.Join(root, key)
}

func shaText(value string) string {
	sum := sha256.Sum256([]byte(value))
	return hex.EncodeToString(sum[:])
}

type RouteStats struct {
	ConceptUnits  int   `json:"concept_units"`
	Drafts        int   `json:"drafts"`
	CriticAccepts int   `json:"critic_accepts"`
	HeldUnits     int   `json:"held_units"`
	CallWallNanos int64 `json:"call_wall_nanos"`
	Usage         Usage `json:"usage"`
}

type PlanRunReport struct {
	Schema              string                `json:"schema"`
	PlanSHA256          string                `json:"plan_sha256"`
	RequestedUnits      int                   `json:"requested_units"`
	AvailableUnits      int                   `json:"available_units"`
	AllowPartial        bool                  `json:"allow_partial"`
	StartedAtUTC        time.Time             `json:"started_at_utc"`
	WallNanos           int64                 `json:"wall_nanos"`
	StoppedByPacer      bool                  `json:"stopped_by_pacer"`
	PacerStopReason     string                `json:"pacer_stop_reason,omitempty"`
	UnitResults         []UnitResult          `json:"unit_results"`
	Routes              map[string]RouteStats `json:"routes"`
	NativeCompileStatus string                `json:"native_compile_status"`
	AdmissionStatus     string                `json:"admission_status"`
}

// RunPlan executes only a complete plan unless allowPartial is explicitly set.
// It resumes from per-route cursors and completed stage artifacts. Native token
// compilation and ledger admission are intentionally separate downstream gates.
func RunPlan(ctx context.Context, opts PipelineOptions, planPath string, allowPartial bool) (PlanRunReport, error) {
	if opts.HoldOnly && opts.HoldUnknownUnit == "" {
		return PlanRunReport{}, errors.New("hold-only requires hold-unknown-unit")
	}
	var plan Plan
	planData, err := os.ReadFile(planPath)
	if err != nil {
		return PlanRunReport{}, err
	}
	if err := json.Unmarshal(planData, &plan); err != nil {
		return PlanRunReport{}, err
	}
	if err := ValidatePlan(plan); err != nil {
		return PlanRunReport{}, err
	}
	if plan.SafetyPolicy != "" && plan.SafetyPolicy != "child-safe-skip-v1" {
		return PlanRunReport{}, errors.New("unknown safety policy")
	}
	opts.SafetyPolicy = plan.SafetyPolicy
	opts.CursorLane = plan.RouteBinding.ID()
	opts.RouteBinding = plan.RouteBinding
	if opts.RouteOverride != nil {
		if err := opts.RouteOverride.Validate(); err != nil {
			return PlanRunReport{}, err
		}
		if opts.RouteOverride.ID() != "local-deepseek-author/glm-critic" &&
			opts.RouteOverride.ID() != "local-sabi-author/glm-critic" {
			return PlanRunReport{}, errors.New("route transition requires DeepSeek or Sabi author / GLM critic")
		}
		if plan.RouteBinding.ID() != "luna-terra" && plan.RouteBinding != *opts.RouteOverride {
			return PlanRunReport{}, errors.New("route transition requires the original Luna/Terra partition")
		}
		if _, ok := opts.Invoker.(LocalChatInvoker); !ok {
			return PlanRunReport{}, errors.New("local route transition requires local invoker")
		}
		opts.RouteBinding = *opts.RouteOverride
	} else if _, ok := opts.Invoker.(LocalChatInvoker); ok && opts.RouteBinding.ID() != "local-deepseek-author/glm-critic" &&
		opts.RouteBinding.ID() != "local-sabi-author/glm-critic" {
		return PlanRunReport{}, errors.New("local invoker requires local plan or explicit route transition")
	}
	if !plan.Ready && !allowPartial {
		return PlanRunReport{}, errors.New("plan is below requested source capacity; explicit --allow-partial is required for a smoke run")
	}
	if err := opts.Config.Validate(); err != nil {
		return PlanRunReport{}, err
	}
	if opts.Invoker == nil {
		return PlanRunReport{Schema: "t64-factory-run-v1", PlanSHA256: shaText(string(planData)),
				RequestedUnits: plan.RequestedUnits, AvailableUnits: len(plan.Units), AllowPartial: allowPartial,
				UnitResults: []UnitResult{}, Routes: map[string]RouteStats{}},
			errors.New("authorized Paperclip NAR ModelInvoker is required; direct model CLI execution is disabled")
	}
	// The existing Forge prompts target training and a 24-token minimum, and its
	// persona prompts depend on future model output. Never run them as a fresh
	// correctness evaluation without a separate purpose-specific authoring path.
	if plan.SourceStatus == "p1_eval_bound_unreviewed" {
		return PlanRunReport{}, errors.New("P1 EVAL authoring held: evaluation-specific prompts and output path are not implemented")
	}
	// Source flags/legacy registry credits are not proof of SCO-873/P2 membership.
	// Do not let a future invoker accidentally author from those sources.
	if err := requireP2SourceAdmission(plan); err != nil {
		return PlanRunReport{}, err
	}
	if err := RequirePrivateOutput(opts.OutputRoot); err != nil {
		return PlanRunReport{}, err
	}
	if err := os.MkdirAll(filepath.Clean(opts.OutputRoot), 0o700); err != nil {
		return PlanRunReport{}, err
	}
	planSHA := shaText(string(planData))
	if _, ok := opts.Invoker.(StandaloneNAR); ok || isLocalInvoker(opts.Invoker) {
		lock, err := os.OpenFile(filepath.Join(opts.OutputRoot, "run.lock"), os.O_CREATE|os.O_RDWR, 0600)
		if err != nil {
			return PlanRunReport{}, err
		}
		defer lock.Close()
		if err := syscall.Flock(int(lock.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
			return PlanRunReport{}, fmt.Errorf("another NAR run owns this output root: %w", err)
		}
		defer syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
		if opts.StopAfterCalls < 0 || opts.StopAfterCalls > 400 {
			return PlanRunReport{}, errors.New("stop-after-calls must be 0..400")
		}
		opts.sessionStartCalls, err = countCallIntents(opts.OutputRoot)
		if err != nil {
			return PlanRunReport{}, err
		}
		if opts.MaxCalls < 1 || opts.MaxCalls > 400 {
			return PlanRunReport{}, errors.New("NAR requires --max-calls between 1 and 400")
		}
		budget, _ := json.Marshal(struct {
			Plan      string `json:"plan_sha256"`
			Max       int    `json:"max_calls"`
			Renewable bool   `json:"renewable_budget,omitempty"`
		}{planSHA, opts.MaxCalls, opts.RenewableBudget})
		if err := writeNewOrVerify(filepath.Join(opts.OutputRoot, "call-budget.json"), append(budget, '\n')); err != nil {
			return PlanRunReport{}, fmt.Errorf("run budget binding: %w", err)
		}
	}
	if opts.RouteOverride != nil {
		cutoverPath := "route-transition.json"
		if opts.RouteOverride.ID() == "local-sabi-author/glm-critic" {
			cutoverPath = "route-transition-sabi.json"
			// The old DeepSeek receipt is immutable evidence. Require and
			// verify its exact predecessor binding before adding Sabi.
			if plan.RouteBinding.ID() == "luna-terra" {
				var previous struct {
					Schema     string       `json:"schema"`
					PlanSHA256 string       `json:"plan_sha256"`
					From       RouteBinding `json:"from"`
					To         RouteBinding `json:"to"`
				}
				if err := readJSON(filepath.Join(opts.OutputRoot, "route-transition.json"), &previous); err != nil {
					return PlanRunReport{}, fmt.Errorf("Sabi cutover requires preserved DeepSeek transition: %w", err)
				}
				deepseek, err := NewRouteBinding("local/deepseek-v4.1-flash", "local/glm-5.3-flash")
				if err != nil {
					return PlanRunReport{}, err
				}
				if previous.Schema != "t64-route-transition-v1" || previous.PlanSHA256 != planSHA ||
					previous.From != plan.RouteBinding || previous.To != deepseek {
					return PlanRunReport{}, errors.New("previous DeepSeek route transition mismatches original plan; refusing Sabi cutover")
				}
			}
		} else if _, err := os.Stat(filepath.Join(opts.OutputRoot, "route-transition-sabi.json")); err == nil {
			return PlanRunReport{}, errors.New("Sabi transition already recorded; refusing return to DeepSeek")
		}
		cutover, _ := json.MarshalIndent(struct {
			Schema     string       `json:"schema"`
			PlanSHA256 string       `json:"plan_sha256"`
			From       RouteBinding `json:"from"`
			To         RouteBinding `json:"to"`
		}{"t64-route-transition-v1", planSHA, plan.RouteBinding, *opts.RouteOverride}, "", "  ")
		if err := writeNewOrVerify(filepath.Join(opts.OutputRoot, cutoverPath), append(cutover, '\n')); err != nil {
			return PlanRunReport{}, fmt.Errorf("route transition binding: %w", err)
		}
	}
	opts.verifiedPlanSHA = planSHA
	start := time.Now()
	reportPath := filepath.Join(filepath.Clean(opts.OutputRoot), "run-report.json")
	report := PlanRunReport{Schema: "t64-factory-run-v1", PlanSHA256: planSHA, RequestedUnits: plan.RequestedUnits,
		AvailableUnits: len(plan.Units), AllowPartial: allowPartial, StartedAtUTC: start.UTC(),
		UnitResults: []UnitResult{}, Routes: map[string]RouteStats{},
		NativeCompileStatus: "not_run: tokenizer/compiler retarget must be qualified separately",
		AdmissionStatus:     "not_admitted: native export and contract audit not run"}
	if data, readErr := os.ReadFile(reportPath); readErr == nil {
		var saved PlanRunReport
		if err := json.Unmarshal(data, &saved); err != nil {
			return report, fmt.Errorf("read saved run report: %w", err)
		}
		if saved.Schema != report.Schema || saved.PlanSHA256 != planSHA {
			return report, errors.New("saved run report belongs to another plan or schema")
		}
		report = saved
		if report.UnitResults == nil {
			report.UnitResults = []UnitResult{}
		}
		if report.Routes == nil {
			report.Routes = map[string]RouteStats{}
		}
		report.StoppedByPacer = false
		report.PacerStopReason = ""
	} else if !errors.Is(readErr, os.ErrNotExist) {
		return report, readErr
	}
	wallBeforeSession := report.WallNanos
	if err := savePlanRunReport(opts.OutputRoot, report); err != nil {
		return report, err
	}
	for _, unit := range plan.Units {
		cursorPath := filepath.Join(filepath.Clean(opts.OutputRoot), "cursors", unit.Route+".json")
		if err := os.MkdirAll(filepath.Dir(cursorPath), 0700); err != nil {
			return report, err
		}
		cursor, err := loadOrNewCursor(cursorPath, unit.Route, planSHA)
		if err != nil {
			return report, err
		}
		if contains(cursor.CompletedUnits, unit.UnitID) {
			continue
		}
		if opts.HoldUnknownUnit != "" {
			if opts.HoldUnknownUnit != unit.UnitID || cursor.CurrentUnit != unit.UnitID {
				return report, errors.New("hold-unknown-unit must match the current incomplete cursor")
			}
			unknown, err := unknownCallIntents(filepath.Join(opts.OutputRoot, "units", safePart(unit.UnitID)))
			if err != nil {
				return report, err
			}
			if len(unknown) == 0 {
				return report, errors.New("refusing hold: current unit has no unknown-effect intent")
			}
			calls, err := collectUnitCallReceipts(opts.OutputRoot, unit.UnitID)
			if err != nil {
				return report, err
			}
			details, err := unknownHoldDetails(opts.OutputRoot, unknown)
			if err != nil {
				return report, err
			}
			held := UnitResult{UnitID: unit.UnitID, Route: unit.Route, AuthorFamily: unit.AuthorFamily, CriticFamily: unit.CriticFamily, CriticFamilyClass: opts.RouteBinding.ReviewClass(), Outcome: "held_unknown_effect", CallReceipts: calls, UnknownEffects: details, Disagreements: []string{"explicitly held without retry; unknown-effect intent retained"}}
			replaceUnitResult(&report, held)
			rebuildRouteStats(&report)
			report.WallNanos = wallBeforeSession + time.Since(start).Nanoseconds()
			if err := savePlanRunReport(opts.OutputRoot, report); err != nil {
				return report, err
			}
			cursor.CompletedUnits = append(cursor.CompletedUnits, unit.UnitID)
			cursor.CurrentUnit, cursor.Stage, cursor.RepairRounds, cursor.ApprovalSHA256 = "", "held_unknown_effect", 0, ""
			if err := SaveCursor(cursorPath, cursor); err != nil {
				return report, err
			}
			opts.HoldUnknownUnit = ""
			if opts.HoldOnly {
				return report, nil
			}
			continue
		}
		// An unfinished legacy unit is not safe to complete with a different
		// model family. Retain every old intent/receipt; hold this unit and
		// advance ONLY its original plan-bound cursor. Local units interrupted
		// after a completed call resume their own durable receipts normally.
		if opts.RouteOverride != nil && plan.RouteBinding != *opts.RouteOverride {
			unitRoot := filepath.Join(opts.OutputRoot, "units", safePart(unit.UnitID))
			if _, statErr := os.Stat(unitRoot); statErr == nil {
				localStarted, scanErr := unitHasSelectedRouteIntents(unitRoot, opts.RouteBinding)
				if scanErr != nil {
					return report, scanErr
				}
				if !localStarted {
					unknown, checkErr := unknownCallIntents(unitRoot)
					if checkErr != nil {
						return report, checkErr
					}
					if len(unknown) != 0 {
						return report, fmt.Errorf("legacy unit %s has unheld unknown calls; use shard restart --hold-unknown, do not replay", unit.UnitID)
					}
					calls, callErr := collectUnitCallReceipts(opts.OutputRoot, unit.UnitID)
					if callErr != nil {
						return report, callErr
					}
					held := UnitResult{UnitID: unit.UnitID, Route: unit.Route, AuthorFamily: unit.AuthorFamily,
						CriticFamily: unit.CriticFamily, CriticFamilyClass: plan.RouteBinding.ReviewClass(),
						Outcome: "held_route_transition", CallReceipts: calls,
						Disagreements: []string{"unfinished legacy unit held on cross-family transition; no call replay"}}
					replaceUnitResult(&report, held)
					rebuildRouteStats(&report)
					if err := savePlanRunReport(opts.OutputRoot, report); err != nil {
						return report, err
					}
					cursor.CompletedUnits = append(cursor.CompletedUnits, unit.UnitID)
					cursor.CurrentUnit, cursor.Stage, cursor.RepairRounds, cursor.ApprovalSHA256 = "", "held_route_transition", 0, ""
					if err := SaveCursor(cursorPath, cursor); err != nil {
						return report, err
					}
					continue
				}
			} else if !errors.Is(statErr, os.ErrNotExist) {
				return report, statErr
			}
		}
		allowed, reason, err := mayStartUnit(opts, unit)
		if err != nil {
			return report, err
		}
		if !allowed {
			report.StoppedByPacer = true
			report.PacerStopReason = reason
			report.WallNanos = wallBeforeSession + time.Since(start).Nanoseconds()
			if err := savePlanRunReport(opts.OutputRoot, report); err != nil {
				return report, err
			}
			break
		}
		if cursor.CurrentUnit != unit.UnitID {
			cursor.CurrentUnit, cursor.Stage = unit.UnitID, "author_critic"
			cursor.RepairRounds = 0
			cursor.ApprovalSHA256 = ""
		} else if cursor.Stage == "" {
			cursor.Stage = "author_critic"
		}
		if err := SaveCursor(cursorPath, cursor); err != nil {
			return report, err
		}
		unitOpts := opts
		unitOpts.CursorPath = cursorPath
		activeUnit := unit
		activeUnit.Route = opts.RouteBinding.ID()
		activeUnit.AuthorFamily = opts.RouteBinding.Author.Family
		activeUnit.CriticFamily = opts.RouteBinding.Critic.Family
		unitResult, runErr := RunUnit(ctx, unitOpts, planSHA, activeUnit)
		var localExhausted *LocalRetryExhausted
		if errors.As(runErr, &localExhausted) {
			unitResult.Outcome, unitResult.Accepted, unitResult.Bundles = "held", 0, nil
			unitResult.Disagreements = append(unitResult.Disagreements, "local HTTP retry budget exhausted; terminal call failure, no model response")
			runErr = nil
		}
		if errors.Is(runErr, errSafetySkip) {
			unitResult.Outcome, unitResult.Accepted, unitResult.Bundles = "held", 0, nil
			unitResult.Disagreements = append(unitResult.Disagreements, "author SKIP or unparseable output; held without admission")
			runErr = nil
		}
		if opts.SafetyPolicy == "child-safe-skip-v1" && modelOutputRejection(runErr) {
			unknown, checkErr := unknownCallIntents(filepath.Join(opts.OutputRoot, "units", safePart(unit.UnitID)))
			if checkErr != nil {
				return report, checkErr
			}
			if len(unknown) == 0 {
				unitResult.Outcome, unitResult.Accepted, unitResult.Bundles = "held", 0, nil
				unitResult.Disagreements = append(unitResult.Disagreements, "Forge rejected completed model output; unit held without admission: "+runErr.Error())
				runErr = nil
			}
		}
		cursor, err = LoadCursor(cursorPath, unit.Route, planSHA)
		if err != nil {
			return report, err
		}
		unitResult.CallReceipts, err = collectUnitCallReceipts(opts.OutputRoot, unit.UnitID)
		if err != nil {
			return report, err
		}
		replaceUnitResult(&report, unitResult)
		rebuildRouteStats(&report)
		if runErr == nil {
			cursor.CompletedUnits = append(cursor.CompletedUnits, unit.UnitID)
			cursor.CurrentUnit, cursor.Stage, cursor.RepairRounds = "", "complete", 0
			cursor.ApprovalSHA256 = ""
		}
		if err := SaveCursor(cursorPath, cursor); err != nil {
			return report, err
		}
		report.WallNanos = wallBeforeSession + time.Since(start).Nanoseconds()
		if err := savePlanRunReport(opts.OutputRoot, report); err != nil {
			return report, err
		}
		if runErr != nil {
			return report, runErr
		}
	}
	if opts.HoldOnly {
		return report, errors.New("hold-only target not found as incomplete unit")
	}
	report.WallNanos = wallBeforeSession + time.Since(start).Nanoseconds()
	if err := savePlanRunReport(opts.OutputRoot, report); err != nil {
		return report, err
	}
	return report, nil
}

// Safe resume requires *every* intent in this unit to match the selected
// author/critic models. Never mix a prior DeepSeek author with a Sabi critic
// or repeat an unknown-effect request under a different provider.
func unitHasSelectedRouteIntents(root string, binding RouteBinding) (bool, error) {
	found, mismatch := false, false
	err := filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() || d.Name() != "intent.json" {
			return nil
		}
		var intent CallReceipt
		if err := readJSON(path, &intent); err != nil {
			return err
		}
		found = true
		switch intent.Role {
		case "author":
			mismatch = mismatch || intent.Model != binding.Author.Model || intent.Route != binding.Author.Route
		case "critic":
			allowed := intent.Model == binding.Critic.Model && intent.Route == binding.Critic.Route
			if binding.Author.Model == "local/w680-sabi-noema" && binding.Critic.Model == "local/glm-5.3-flash" {
				allowed = allowed || (intent.Model == "local/deepseek-v4.1-flash-maya-s-4090" && intent.Route == "local/deepseek-maya-s")
			}
			mismatch = mismatch || !allowed
		default:
			mismatch = true
		}
		return nil
	})
	return found && !mismatch, err
}

func isLocalInvoker(invoker ModelInvoker) bool {
	_, ok := invoker.(LocalChatInvoker)
	return ok
}

func mayStartUnit(opts PipelineOptions, unit Unit) (bool, string, error) {
	if _, ok := opts.Invoker.(StandaloneNAR); ok || isLocalInvoker(opts.Invoker) {
		return true, "", nil
	}
	if opts.PacerConfigPath != "" || opts.PacerStatePath != "" || opts.PacerLogPath != "" {
		lane := opts.PacerLane
		if lane == "" {
			return false, "pacer lane is required for live burstq state", errors.New("pacer lane is required")
		}
		return MayStartBurstLane(opts.PacerConfigPath, opts.PacerStatePath, opts.PacerLogPath, lane, time.Now())
	}
	allowed, err := MayStartNext(opts.PacerPath, unit.Route)
	if !allowed {
		return false, "legacy pacer snapshot shed route " + unit.Route, err
	}
	return allowed, "", err
}

func replaceUnitResult(report *PlanRunReport, result UnitResult) {
	for i := range report.UnitResults {
		if report.UnitResults[i].UnitID == result.UnitID {
			report.UnitResults[i] = result
			return
		}
	}
	report.UnitResults = append(report.UnitResults, result)
}

func rebuildRouteStats(report *PlanRunReport) {
	report.Routes = map[string]RouteStats{}
	for _, row := range report.UnitResults {
		stats := report.Routes[row.Route]
		stats.ConceptUnits++
		stats.Drafts += row.Drafts
		stats.CriticAccepts += row.Accepted
		if row.Outcome == "held" {
			stats.HeldUnits++
		}
		for _, call := range row.CallReceipts {
			stats.CallWallNanos += call.WallNanos
			if call.Usage.Known {
				stats.Usage.InputTokens += call.Usage.InputTokens
				stats.Usage.OutputTokens += call.Usage.OutputTokens
				stats.Usage.TotalTokens += call.Usage.TotalTokens
			} else {
				stats.Usage.Known = false
			}
		}
		report.Routes[row.Route] = stats
	}
	for route, stats := range report.Routes {
		known := true
		for _, row := range report.UnitResults {
			if row.Route != route {
				continue
			}
			for _, call := range row.CallReceipts {
				known = known && call.Usage.Known
			}
		}
		stats.Usage.Known = known && stats.ConceptUnits > 0
		report.Routes[route] = stats
	}
}

func collectUnitCallReceipts(outputRoot, unitID string) ([]CallReceipt, error) {
	root := filepath.Join(filepath.Clean(outputRoot), "units", safePart(unitID))
	if _, err := os.Stat(root); errors.Is(err, os.ErrNotExist) {
		return []CallReceipt{}, nil
	} else if err != nil {
		return nil, err
	}
	var receipts []CallReceipt
	err := filepath.WalkDir(root, func(path string, entry os.DirEntry, walkErr error) error {
		if walkErr != nil {
			return walkErr
		}
		if entry.IsDir() || entry.Name() != "receipt.json" {
			return nil
		}
		var receipt CallReceipt
		if err := readJSON(path, &receipt); err != nil {
			return err
		}
		if receipt.Schema != "t64-model-call-receipt-v1" {
			return nil
		}
		receipts = append(receipts, receipt)
		return nil
	})
	if err != nil {
		return nil, err
	}
	sort.Slice(receipts, func(i, j int) bool {
		if receipts[i].Role != receipts[j].Role {
			return receipts[i].Role < receipts[j].Role
		}
		return receipts[i].PromptSHA256 < receipts[j].PromptSHA256
	})
	return receipts, nil
}

func loadOrNewCursor(path, lane, planSHA string) (Cursor, error) {
	if _, err := os.Stat(path); errors.Is(err, os.ErrNotExist) {
		return NewCursor(lane, planSHA)
	} else if err != nil {
		return Cursor{}, err
	}
	return LoadCursor(path, lane, planSHA)
}

func contains(values []string, want string) bool {
	for _, value := range values {
		if value == want {
			return true
		}
	}
	return false
}

func savePlanRunReport(root string, report PlanRunReport) error {
	data, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	return atomicfile.Write(filepath.Join(filepath.Clean(root), "run-report.json"), append(data, '\n'), 0o600)
}

// Every durable intent consumes budget, including calls with unknown effects.
func checkCallBudget(root string, max int) error {
	if max < 1 || max > 400 {
		return errors.New("NAR requires --max-calls between 1 and 400")
	}
	count, err := countCallIntents(root)
	if err != nil {
		return err
	}
	if count >= max {
		return fmt.Errorf("NAR call budget exhausted (%d/%d durable intents); cursor saved", count, max)
	}
	return nil
}

// Renewable mode is explicitly plan-bound and budgets each locked invocation.
func checkCallBudgetMode(root string, max int, renewable bool, sessionStart int) error {
	if !renewable {
		return checkCallBudget(root, max)
	}
	if max < 1 || max > 400 {
		return errors.New("NAR requires --max-calls between 1 and 400")
	}
	count, err := countCallIntents(root)
	if err != nil {
		return err
	}
	if count < sessionStart {
		return errors.New("call intent count decreased during invocation")
	}
	if count-sessionStart >= max {
		return fmt.Errorf("NAR invocation call budget exhausted (%d/%d); cursor saved", count-sessionStart, max)
	}
	return nil
}

func countCallIntents(root string) (int, error) {
	count := 0
	err := filepath.WalkDir(filepath.Join(root, "units"), func(path string, d os.DirEntry, err error) error {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		if err != nil {
			return err
		}
		if !d.IsDir() && d.Name() == "intent.json" {
			count++
		}
		return nil
	})
	return count, err
}

// Preserve the original journal; thread IDs are recovery pointers, not proof of completion.
func unknownHoldDetails(root string, paths []string) ([]UnknownEffectHold, error) {
	holds := make([]UnknownEffectHold, 0, len(paths))
	for _, path := range paths {
		rel, err := filepath.Rel(root, path)
		if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return nil, errors.New("unknown intent outside run root")
		}
		hold := UnknownEffectHold{IntentPath: rel, Reason: "explicitly held after unknown provider effect; never replay"}
		f, err := os.Open(filepath.Join(filepath.Dir(path), "nar-receipt", "receipt.jsonl"))
		if err == nil {
			scanner := bufio.NewScanner(f)
			scanner.Buffer(make([]byte, 4096), 16*1024*1024)
			seen := map[string]bool{}
			for scanner.Scan() {
				var row struct {
					ThreadID string `json:"threadId"`
				}
				if json.Unmarshal(scanner.Bytes(), &row) == nil && row.ThreadID != "" && len(row.ThreadID) <= 256 && !strings.ContainsAny(row.ThreadID, "\r\n\x00") && !seen[row.ThreadID] {
					hold.ThreadIDs = append(hold.ThreadIDs, row.ThreadID)
					seen[row.ThreadID] = true
				}
			}
			f.Close()
		}
		holds = append(holds, hold)
	}
	return holds, nil
}

func validLocalEndpoint(model, endpoint string) bool {
	switch model {
	case "local/deepseek-v4.1-flash", "local/deepseek-v4.1-flash-maya-s-4090":
		return endpoint == defaultDeepSeek+"/chat/completions"
	case "local/w680-sabi-noema":
		return endpoint == defaultSabi+"/chat/completions"
	case "local/glm-5.3-flash":
		return endpoint == defaultGLM+"/chat/completions"
	default:
		return false
	}
}

// A local 5xx/refusal hold is known terminal, not an unknown NAR provider
// effect. Verify its exact persisted intent before treating it as resolved.
func knownLocalHeld(dir string) (bool, error) {
	data, err := os.ReadFile(filepath.Join(dir, "local-held.json"))
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	var marker struct {
		Schema        string `json:"schema"`
		Model         string `json:"model"`
		Route         string `json:"route"`
		IntentSHA256  string `json:"intent_sha256"`
		Endpoint      string `json:"endpoint"`
		RequestSHA256 string `json:"request_sha256"`
	}
	if err := json.Unmarshal(data, &marker); err != nil {
		return false, err
	}
	intentBytes, err := os.ReadFile(filepath.Join(dir, "intent.json"))
	if err != nil {
		return false, err
	}
	var intent CallReceipt
	if err := json.Unmarshal(intentBytes, &intent); err != nil {
		return false, err
	}
	if marker.Schema != "t64-local-retry-held-v1" || marker.Model != intent.Model ||
		marker.Route != intent.Route || !strings.HasPrefix(marker.Route, "local/") ||
		marker.IntentSHA256 != shaText(string(intentBytes)) ||
		len(marker.RequestSHA256) != 64 || !validLocalEndpoint(marker.Model, marker.Endpoint) {
		return false, errors.New("local held marker does not match original intent")
	}
	return true, nil
}

// An explicit hold never removes or repeats an unknown call intent.
func unknownCallIntents(root string) ([]string, error) {
	var unknown []string
	err := filepath.WalkDir(root, func(path string, d os.DirEntry, err error) error {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		if err != nil {
			return err
		}
		if !d.IsDir() && d.Name() == "intent.json" {
			_, err := os.Stat(filepath.Join(filepath.Dir(path), "receipt.json"))
			if errors.Is(err, os.ErrNotExist) {
				held, holdErr := knownLocalHeld(filepath.Dir(path))
				if holdErr != nil {
					return holdErr
				}
				if held {
					return nil
				}
				class, checkErr := ClassifyNARAttempt(filepath.Dir(path))
				if checkErr != nil {
					return checkErr
				}
				if class != "refused_before_start" {
					unknown = append(unknown, path)
				}
			} else if err != nil {
				return err
			}
		}
		return nil
	})
	return unknown, err
}

// In a root QA packet there can be no parent; preserve the original response
// and explicitly materialize an omitted null before Forge's strict validator.
func normalizeMissingQAParent(path string) (string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil {
		return path, nil
	}
	var rows []map[string]json.RawMessage
	if err := json.Unmarshal(obj["records"], &rows); err != nil {
		return path, nil
	}
	changed := false
	for _, row := range rows {
		if row == nil {
			return path, nil
		} // Let Forge reject malformed records, never panic.
		if _, ok := row["parent_candidate_id"]; !ok {
			row["parent_candidate_id"] = json.RawMessage("null")
			changed = true
		}
	}
	if !changed {
		return path, nil
	}
	obj["records"], err = json.Marshal(rows)
	if err != nil {
		return "", err
	}
	result, err := json.Marshal(obj)
	if err != nil {
		return "", err
	}
	derived := filepath.Join(filepath.Dir(path), "response-root-qa-null-parent.json")
	if err := writeNewOrVerify(derived, append(result, '\n')); err != nil {
		return "", err
	}
	return derived, nil
}

// A narrow set of model-output failures can be repaired once without weakening Forge.
func repairableOutputError(err error) bool {
	for _, problem := range []string{"invalid JSON at line", "fabricated evidence quote", "record schema mismatch or untrusted metadata injection"} {
		if strings.Contains(err.Error(), problem) {
			return true
		}
	}
	return false
}

// Restore nonbreaking spaces and ASCII letter case only when the model's quote
// has exactly one equivalent occurrence in the bound source. The
// raw response stays immutable, and Forge still checks the resulting quote.
func normalizeEvidenceSpaces(path, sourceID, source string) (string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	var obj map[string]json.RawMessage
	if json.Unmarshal(raw, &obj) != nil {
		return path, nil
	}
	var rows []map[string]json.RawMessage
	if json.Unmarshal(obj["records"], &rows) != nil {
		return path, nil
	}
	changed := false
	for _, row := range rows {
		var evidence []map[string]json.RawMessage
		if json.Unmarshal(row["evidence"], &evidence) != nil {
			continue
		}
		rowChanged := false
		for _, e := range evidence {
			var sid, quote string
			if json.Unmarshal(e["source_id"], &sid) != nil || json.Unmarshal(e["quote"], &quote) != nil || sid != sourceID || quote == "" || strings.Contains(source, quote) {
				continue
			}
			found, ok := uniqueNBSPQuote(source, quote)
			if !ok {
				continue
			}
			e["quote"], err = json.Marshal(found)
			if err != nil {
				return "", err
			}
			rowChanged, changed = true, true
		}
		if rowChanged {
			row["evidence"], err = json.Marshal(evidence)
			if err != nil {
				return "", err
			}
		}
	}
	if !changed {
		return path, nil
	}
	obj["records"], err = json.Marshal(rows)
	if err != nil {
		return "", err
	}
	result, err := json.Marshal(obj)
	if err != nil {
		return "", err
	}
	derived := filepath.Join(filepath.Dir(path), "response-evidence-whitespace.json")
	if err := writeNewOrVerify(derived, append(result, '\n')); err != nil {
		return "", err
	}
	return derived, nil
}

func uniqueNBSPQuote(source, quote string) (string, bool) {
	src, q := []rune(source), []rune(quote)
	if len(q) == 0 || len(q) > len(src) {
		return "", false
	}
	at, matches := 0, 0
	for i := 0; i <= len(src)-len(q); i++ {
		equal := true
		for j, ch := range q {
			actual := src[i+j]
			if actual == '\u00a0' {
				actual = ' '
			}
			if ch == '\u00a0' {
				ch = ' '
			}
			if actual >= 'A' && actual <= 'Z' {
				actual += 'a' - 'A'
			}
			if ch >= 'A' && ch <= 'Z' {
				ch += 'a' - 'A'
			}
			if actual != ch {
				equal = false
				break
			}
		}
		if equal {
			at, matches = i, matches+1
			if matches > 1 {
				return "", false
			}
		}
	}
	if matches != 1 {
		return "", false
	}
	return string(src[at : at+len(q)]), true
}
