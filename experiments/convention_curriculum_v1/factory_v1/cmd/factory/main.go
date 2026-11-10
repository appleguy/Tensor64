package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"tensor64/curriculum-factory-v1/internal/factory"
)

const (
	defaultRepo         = "/Volumes/NVM/AI_Coding_Projects/Tensor64"
	defaultPanel        = "/Volumes/NVM/Tensor64-Private/working/training_panel/convention_sco309_20261030/ASSISTANT_REVIEWED_PANEL_v1/sources.jsonl"
	defaultPacerConfig  = "/Volumes/NVM/Research/quota-burst-20261105/burstq.json"
	defaultPacerState   = "/Volumes/NVM/Research/quota-burst-20261105/burstq.state.json"
	defaultPacerLog     = "/Volumes/NVM/Research/quota-burst-20261105/burstq.log.jsonl"
	defaultTokenizer    = "/Volumes/NVM/Tensor64-Private/working/g2b_tokenizer_t50/legacy-prefix-10k-v1/tokenizer.json"
	defaultTokenizerSHA = "8db1fa4ad2fbf213c84909d55fe36e0815b121234a1e21380de56bd5959fee13"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "factory:", err)
		os.Exit(2)
	}
}

func run(args []string) error {
	if len(args) == 0 {
		return errors.New("usage: factory inspect|plan|run")
	}
	cmd := args[0]
	if cmd == "p1-eval-packet" {
		if len(args) != 2 {
			return errors.New("usage: factory p1-eval-packet OUTPUT")
		}
		return factory.WriteP1EvalPacket(args[1])
	}
	if cmd == "classify-call" {
		fs := flag.NewFlagSet(cmd, flag.ContinueOnError)
		dir := fs.String("call-dir", "", "private durable call directory")
		if err := fs.Parse(args[1:]); err != nil {
			return err
		}
		if *dir == "" || fs.NArg() != 0 {
			return errors.New("classify-call requires --call-dir")
		}
		if err := factory.RequirePrivateOutput(*dir); err != nil {
			return err
		}
		class, err := factory.ClassifyNARAttempt(*dir)
		if err != nil {
			return err
		}
		fmt.Println(class)
		return nil
	}
	fs := flag.NewFlagSet(cmd, flag.ContinueOnError)
	repo := fs.String("repo", defaultRepo, "canonical Tensor64 repo")
	p1Packet := fs.String("p1-eval-passages", "", "private P1 EVAL packet")
	p2Packet := fs.String("p2-passages", "", "private P2 passage packet for a manifest-bound plan")
	panel := fs.String("source-panel", defaultPanel, "reviewed source metadata JSONL")
	units := fs.Int("units", 40, "required distinct concept units")
	out := fs.String("out", "", "private JSON output path (plan only)")
	planPath := fs.String("plan-file", "", "saved private factory plan (run only)")
	outRoot := fs.String("out-root", "", "private run output directory (run only)")
	tokenizer := fs.String("tokenizer", defaultTokenizer, "explicit tokenizer artifact for provisional text export")
	tokenizerSHA := fs.String("tokenizer-sha256", defaultTokenizerSHA, "SHA-256 of the explicit tokenizer artifact")
	eosID := fs.Int("eos-id", 1, "terminal EOS id")
	encodeSpecial := fs.Bool("encode-special-tokens", true, "request special-token encoding policy for provisional output")
	label := fs.String("label", factory.ProvisionalTokenizerLabel, "smoke output label")
	allowPartial := fs.Bool("allow-partial", false, "allow a plan below requested capacity")
	pacerConfig := fs.String("pacer-config", defaultPacerConfig, "live burstq config")
	pacerState := fs.String("pacer-state", defaultPacerState, "live burstq state")
	pacerLog := fs.String("pacer-log", defaultPacerLog, "live burstq event log")
	authorModel := fs.String("author-model", "", "catalog model identity (plan/inspect only; not capacity admission)")
	criticModel := fs.String("critic-model", "", "independent-family catalog model identity (plan/inspect only)")
	invoker := fs.String("invoker", "nar", "model host: nar, local, or none")
	routePlan := fs.String("route-plan", "", "explicit local route transition while preserving existing plan, cursor and SHA")
	localPool := fs.String("local-pool", factory.DefaultLocalPool, "shared cross-process FIFO local model slots")
	globalStop := fs.String("global-stop", "", "shared private stop file; never removed automatically")
	maxCalls := fs.Int("max-calls", 0, "required NAR run-wide call budget (1-400, including prior intents)")
	renewableBudget := fs.Bool("renewable-budget", false, "apply max-calls to this invocation rather than lifetime; bind this policy to the plan")
	holdUnknown := fs.String("hold-unknown-unit", "", "explicitly hold the current unit after an unknown-effect call; never replay it")
	holdOnly := fs.Bool("hold-only", false, "persist an explicit unknown hold without making model calls")
	stopAfterCalls := fs.Int("stop-after-calls", 0, "stop after this many new calls in this invocation (0 disables)")
	pacerLane := fs.String("pacer-lane", "luna", "burstq lane controlling this run")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return errors.New("unexpected positional arguments")
	}
	if cmd != "inspect" && cmd != "plan" && cmd != "run" {
		return fmt.Errorf("unknown command %q", cmd)
	}
	if cmd == "run" {
		if *authorModel != "" || *criticModel != "" || *p2Packet != "" || *p1Packet != "" {
			return errors.New("run uses saved plan bindings; route overrides are prohibited")
		}
		if *planPath == "" || *outRoot == "" {
			return errors.New("run requires --plan-file and --out-root under Tensor64-Private")
		}
		if err := factory.RequirePrivateOutput(*outRoot); err != nil {
			return err
		}
		ctx := context.Background()
		config := factory.DefaultConfig()
		var modelInvoker factory.ModelInvoker
		switch *invoker {
		case "nar":
			if *routePlan != "" {
				return errors.New("route-plan override requires local invoker")
			}
			modelInvoker = factory.StandaloneNAR{}
		case "local":
			modelInvoker = factory.LocalChatInvoker{PoolDir: *localPool}
		case "none":
		default:
			return errors.New("invoker must be nar, local or none")
		}
		var override *factory.RouteBinding
		if *routePlan != "" {
			author := ""
			switch *routePlan {
			case "local-deepseek-author/glm-critic":
				author = "local/deepseek-v4.1-flash"
			case "local-sabi-author/glm-critic":
				author = "local/w680-sabi-noema"
			default:
				return errors.New("unknown route plan")
			}
			binding, err := factory.NewRouteBinding(author, "local/glm-5.3-flash")
			if err != nil {
				return err
			}
			override = &binding
		}
		callTimeout := 32 * time.Minute
		if *invoker == "local" {
			callTimeout = 0
		} // queue wait is unbounded; each active HTTP request has its own 10-minute limit
		pipeline := factory.PipelineOptions{RepoRoot: *repo, OutputRoot: *outRoot, RouteOverride: override, PacerConfigPath: *pacerConfig,
			PacerStatePath: *pacerState, PacerLogPath: *pacerLog, PacerLane: *pacerLane,
			GlobalStopPath: *globalStop, MaxCalls: *maxCalls, RenewableBudget: *renewableBudget, HoldUnknownUnit: *holdUnknown, HoldOnly: *holdOnly, StopAfterCalls: *stopAfterCalls, Config: config, Timeout: callTimeout, Invoker: modelInvoker}
		if *holdOnly {
			report, err := factory.RunPlan(ctx, pipeline, *planPath, *allowPartial)
			data, marshalErr := json.MarshalIndent(report, "", "  ")
			if marshalErr != nil {
				return marshalErr
			}
			if err != nil {
				return printThenError(data, err)
			}
			_, err = os.Stdout.Write(append(data, '\n'))
			return err
		}
		report, err := factory.RunSmoke(ctx, pipeline, factory.SmokeOptions{PlanPath: *planPath,
			TokenizerPath: *tokenizer, TokenizerSHA256: *tokenizerSHA, EOSID: *eosID,
			EncodeSpecialTokens: *encodeSpecial, Label: *label, AllowPartial: *allowPartial})
		data, marshalErr := json.MarshalIndent(report, "", "  ")
		if marshalErr != nil {
			return marshalErr
		}
		if err != nil {
			return printThenError(data, err)
		}
		_, err = os.Stdout.Write(append(data, '\n'))
		return err
	}

	route, err := factory.NewRouteBinding(*authorModel, *criticModel)
	if err != nil {
		return err
	}
	base := filepath.Join(*repo, "experiments", "convention_curriculum_v1")
	contract := filepath.Join(base, "contract_v1")
	var catalog factory.Catalog
	if *p2Packet != "" && *p1Packet != "" {
		return errors.New("choose one passage packet")
	}
	if *p1Packet != "" {
		catalog, err = factory.LoadP1EvalCatalog(*p1Packet)
	} else if *p2Packet != "" {
		catalog, err = factory.LoadP2Catalog(*p2Packet)
	} else {
		catalog, err = factory.LoadCatalog(filepath.Join(contract, "SOURCE_FAMILY_REGISTRY_v1.json"), filepath.Join(base, "starter_sources.jsonl"), *panel)
	}
	if err != nil {
		return err
	}
	plan, err := factory.BuildPlan(*units, catalog, filepath.Join(contract, "DEFICIT_MATRIX_v1.json"), route)
	if err != nil {
		return err
	}
	if *p1Packet != "" {
		plan.SourceStatus = "p1_eval_bound_unreviewed"
	}
	if *p2Packet != "" {
		plan.SourceStatus = "p2_train_bound_unreviewed"
	}
	type sourceSummary struct {
		SourceID    string `json:"source_id"`
		FactCluster string `json:"fact_cluster"`
		Topic       string `json:"topic"`
		RightsClass string `json:"rights_class"`
	}
	sources := make([]sourceSummary, 0, len(catalog.Sources))
	for _, source := range catalog.Sources {
		sources = append(sources, sourceSummary{source.SourceID, source.FactCluster, source.Topic, source.RightsClass})
	}
	result := struct {
		Schema       string               `json:"schema"`
		Requested    int                  `json:"requested_units"`
		Available    int                  `json:"available_units"`
		Ready        bool                 `json:"ready"`
		Blockers     []string             `json:"blockers"`
		Sources      []sourceSummary      `json:"eligible_sources"`
		SourceStats  any                  `json:"source_stats"`
		Routes       map[string]int       `json:"route_counts"`
		RouteBinding factory.RouteBinding `json:"route_binding"`
		Capacity     string               `json:"capacity_status"`
	}{
		Schema: "t64-factory-preflight-v1", Requested: plan.RequestedUnits,
		Available: plan.AvailableUnits, Ready: plan.Ready, Blockers: plan.Blockers,
		Sources: sources, SourceStats: catalog.Stats, Routes: map[string]int{}, RouteBinding: route,
		Capacity: "not admitted: recognized catalog identities only",
	}
	for _, unit := range plan.Units {
		result.Routes[unit.Route]++
	}
	data, err := json.MarshalIndent(result, "", "  ")
	if err != nil {
		return err
	}
	if cmd == "plan" {
		if !plan.Ready {
			return printThenError(data, errors.New(plan.Blockers[0]))
		}
		if *out == "" {
			return errors.New("plan requires --out under Tensor64-Private")
		}
		if err := factory.RequirePrivateOutput(*out); err != nil {
			return err
		}
		if err := os.MkdirAll(filepath.Dir(*out), 0o700); err != nil {
			return err
		}
		planData, err := json.MarshalIndent(plan, "", "  ")
		if err != nil {
			return err
		}
		if err := writeNew(*out, append(planData, '\n')); err != nil {
			return err
		}
	} else if *out != "" {
		if err := factory.RequirePrivateOutput(*out); err != nil {
			return err
		}
		if err := os.MkdirAll(filepath.Dir(*out), 0o700); err != nil {
			return err
		}
		if err := writeNew(*out, append(data, '\n')); err != nil {
			return err
		}
	}
	_, err = os.Stdout.Write(append(data, '\n'))
	return err
}

func printThenError(data []byte, err error) error {
	_, _ = os.Stdout.Write(append(data, '\n'))
	return err
}

func writeNew(path string, data []byte) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		_ = os.Remove(path)
		return err
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		_ = os.Remove(path)
		return err
	}
	return f.Close()
}
