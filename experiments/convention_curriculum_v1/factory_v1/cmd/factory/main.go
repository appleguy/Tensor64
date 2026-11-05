package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"tensor64/curriculum-factory-v1/internal/factory"
)

const (
	defaultRepo  = "/Volumes/NVM/AI_Coding_Projects/Tensor64"
	defaultPanel = "/Volumes/NVM/Tensor64-Private/working/training_panel/convention_sco309_20261030/ASSISTANT_REVIEWED_PANEL_v1/sources.jsonl"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "factory:", err)
		os.Exit(2)
	}
}

func run(args []string) error {
	if len(args) == 0 {
		return errors.New("usage: factory inspect|plan")
	}
	cmd := args[0]
	fs := flag.NewFlagSet(cmd, flag.ContinueOnError)
	repo := fs.String("repo", defaultRepo, "canonical Tensor64 repo")
	panel := fs.String("source-panel", defaultPanel, "reviewed source metadata JSONL")
	units := fs.Int("units", 40, "required distinct concept units")
	out := fs.String("out", "", "private JSON output path (plan only)")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return errors.New("unexpected positional arguments")
	}
	if cmd != "inspect" && cmd != "plan" {
		return fmt.Errorf("unknown command %q", cmd)
	}

	base := filepath.Join(*repo, "experiments", "convention_curriculum_v1")
	contract := filepath.Join(base, "contract_v1")
	catalog, err := factory.LoadCatalog(
		filepath.Join(contract, "SOURCE_FAMILY_REGISTRY_v1.json"),
		filepath.Join(base, "starter_sources.jsonl"),
		*panel,
	)
	if err != nil {
		return err
	}
	plan, err := factory.BuildPlan(*units, catalog, filepath.Join(contract, "DEFICIT_MATRIX_v1.json"))
	if err != nil {
		return err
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
		Schema      string          `json:"schema"`
		Requested   int             `json:"requested_units"`
		Available   int             `json:"available_units"`
		Ready       bool            `json:"ready"`
		Blockers    []string        `json:"blockers"`
		Sources     []sourceSummary `json:"eligible_sources"`
		SourceStats any             `json:"source_stats"`
		Routes      map[string]int  `json:"route_counts"`
	}{
		Schema: "t64-factory-preflight-v1", Requested: plan.RequestedUnits,
		Available: plan.AvailableUnits, Ready: plan.Ready, Blockers: plan.Blockers,
		Sources: sources, SourceStats: catalog.Stats, Routes: map[string]int{},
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
