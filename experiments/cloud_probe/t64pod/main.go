// t64pod admits bounded Tensor64 training, experiment and inference jobs.
// Provider mutations require explicit run/serve/watch/stop/reap --execute.
package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
	"time"
)

const defaultState = "/Volumes/NVM/AI_Agent_Runtime/state/runpod"
const defaultResults = "/Volumes/NVM/Tensor64-Private/working/t64pod"

func run(ctx context.Context, args []string) error {
	if len(args) == 0 {
		return errors.New("usage: t64pod quote|pin|run|serve|watch|stop|reap|bill [flags]; run/serve/watch/stop/reap/bill require --execute")
	}
	fs := flag.NewFlagSet(args[0], flag.ContinueOnError)
	state := fs.String("state", defaultState, "existing Runpod state directory (key read only from api_key)")
	armFile := fs.String("arm", "", "arm manifest JSON")
	measurementFile := fs.String("measurements", "measurements.json", "measured cloud ladder results JSON")
	output := fs.String("output", "", "write quote/pinned arm JSON to this path")
	resultRoot := fs.String("results", defaultResults, "NVM results root")
	job := fs.String("job", "", "unique short job name; never reuse")
	until := fs.String("until", "", "watch deadline, RFC3339 UTC")
	executeFlag := fs.Bool("execute", false, "allow Runpod mutations (never use from a burst seat)")
	verify := fs.Bool("verify-inputs", false, "hash and verify launch pins during quote")
	if err := fs.Parse(args[1:]); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return errors.New("unexpected positional arguments")
	}
	if args[0] != "quote" && args[0] != "pin" && args[0] != "run" && args[0] != "serve" && args[0] != "watch" && args[0] != "stop" && args[0] != "reap" && args[0] != "bill" {
		return errors.New("unknown command")
	}
	var arm plan
	if args[0] == "quote" || args[0] == "pin" || args[0] == "run" || args[0] == "serve" || args[0] == "watch" {
		var err error
		arm, err = loadPlan(*armFile)
		if err != nil {
			return err
		}
	}
	if args[0] == "pin" {
		if *output == "" {
			return errors.New("pin requires --output")
		}
		if err := pinPlan(&arm); err != nil {
			return err
		}
		return writeJSON(*output, arm)
	}
	mutate := args[0] != "quote"
	if mutate && !*executeFlag {
		return errors.New("read-only default: run/serve/watch/stop/reap/bill require --execute")
	}
	if args[0] == "quote" && *executeFlag {
		return errors.New("quote cannot accept --execute")
	}
	// Watch is intentionally ledger-free: WRX80 reads the shared N: credential
	// and writes heartbeats to N:, without duplicating a secret or acquiring
	// the Mac admission ledger (whose OS flock is unavailable on Windows).
	if args[0] == "watch" {
		p, err := newProvider(*state, true)
		if err != nil {
			return err
		}
		deadline := time.Now().UTC().Add(time.Duration(arm.seconds()+60) * time.Second)
		if *until != "" {
			deadline, err = time.Parse(time.RFC3339, *until)
			if err != nil {
				return err
			}
		}
		return watch(ctx, p, *state, *job, deadline, arm.TeardownSeconds)
	}
	if args[0] == "serve" && arm.jobKind() != "serve" {
		return errors.New("serve command requires kind=serve")
	}
	if args[0] == "run" && arm.jobKind() == "serve" {
		return errors.New("use serve for kind=serve")
	}
	p, err := newProvider(*state, mutate)
	if err != nil {
		return err
	}
	l, err := openLedger(*state)
	if err != nil {
		return err
	}
	defer func() {
		if l != nil {
			l.Close()
		}
	}()
	// The first provider operation is the complete historic account-spend read.
	spent, err := p.billing(ctx)
	if err != nil {
		if args[0] != "stop" && args[0] != "reap" && args[0] != "bill" {
			return err
		}
		fmt.Fprintln(os.Stderr, "billing unavailable; allowing cleanup-only command, never new resources")
	} else if err = l.append(event{Kind: "reconcile", Amount: spent}); err != nil {
		return err
	}
	if l.Spent+l.active() >= alarmUSD {
		fmt.Fprintln(os.Stderr, "ALARM: account spend plus protected commitments is at least $80")
	}
	if args[0] == "bill" {
		r, ok := l.Jobs[*job]
		if !ok || !r.Closed || r.Pod == "" {
			return errors.New("bill requires a closed job with recorded pod ID")
		}
		actual, posted, billErr := p.podBilling(ctx, r.Pod)
		if billErr != nil {
			return billErr
		}
		if !posted {
			fmt.Println("Provider per-pod billing pending; full reserved envelope remains protected.")
			return nil
		}
		if err = l.recordActual(*job, actual); err != nil {
			return err
		}
		fmt.Println("Provider per-pod actual billed USD:", actual.String())
		return os.WriteFile(filepath.Join(*resultRoot, *job, "billing.json"), formatBillingReceipt(*job, r.Pod, actual, true), 0600)
	}
	if args[0] == "reap" || args[0] == "stop" {
		r, ok := l.Jobs[*job]
		if !ok || r.Closed || !safeName.MatchString(*job) {
			return errors.New("stop/reap requires an open journaled job")
		}
		if args[0] == "reap" && time.Now().Before(r.Deadline) {
			return errors.New("use stop for intentional early deletion; reap only after deadline")
		}
		if err = p.cleanup(ctx, *job); err != nil {
			return err
		}
		if err = l.append(event{Kind: "close", Job: *job}); err != nil {
			return err
		}
		if *resultRoot != "" {
			_ = writeJSON(filepath.Join(*resultRoot, *job, "stop-receipt.json"), map[string]any{"job": *job, "reason": args[0], "api_verified_absent": true, "reserved_usd": r.Amount})
		}
		return nil
	}
	if err = withinCampaign(time.Now(), arm.seconds()+60); err != nil {
		return err
	}
	inv, err := p.inventory(ctx)
	if err != nil {
		return err
	}
	if err = inv.empty(); err != nil {
		return err
	}
	var measurements []measurement
	b, err := os.ReadFile(*measurementFile)
	if err != nil {
		return err
	}
	if err = json.Unmarshal(b, &measurements); err != nil {
		return err
	}
	cat, err := p.catalog(ctx, arm.gpuN())
	if err != nil {
		return err
	}
	q, err := makeQuote(arm, cat, measurements, l.Spent)
	if err != nil {
		return err
	}
	if err = l.admit(q.Maximum); err != nil {
		return err
	}
	if *verify || args[0] == "run" || args[0] == "serve" {
		if err = arm.verifyAssets(); err != nil {
			return err
		}
		q.Launchable = true
	}
	if q.Alarm {
		fmt.Fprintln(os.Stderr, "ALARM: quoted commitment reaches $80 of the $100 cap")
	}
	if args[0] == "quote" {
		if *output != "" {
			if err = writeJSON(*output, q); err != nil {
				return err
			}
		}
		e := json.NewEncoder(os.Stdout)
		e.SetIndent("", "  ")
		return e.Encode(q)
	}
	if err = os.MkdirAll(*resultRoot, 0700); err != nil {
		return err
	}
	if !filepath.IsAbs(*resultRoot) {
		return errors.New("results must use an absolute NVM path")
	}
	if args[0] == "serve" {
		return executeServe(ctx, p, l, *state, *resultRoot, *job, arm, q)
	}
	return execute(ctx, p, l, *state, *resultRoot, *job, arm, q)
}
func main() {
	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()
	if err := run(ctx, os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "t64pod:", err)
		os.Exit(1)
	}
}
