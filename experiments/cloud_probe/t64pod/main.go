// t64pod quotes and runs one existing Tensor64 training arm. No provider mutation
// is possible without the explicit run/watch/reap --execute command.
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
		return errors.New("usage: t64pod quote|pin|run|watch|reap [flags]; run/watch/reap require --execute for paid-resource mutations")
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
	if args[0] != "quote" && args[0] != "pin" && args[0] != "run" && args[0] != "watch" && args[0] != "reap" {
		return errors.New("unknown command")
	}
	var arm plan
	if args[0] == "quote" || args[0] == "pin" || args[0] == "run" || args[0] == "watch" {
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
		return errors.New("read-only default: run/watch/reap require --execute")
	}
	if args[0] == "quote" && *executeFlag {
		return errors.New("quote cannot accept --execute")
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
		if args[0] != "watch" && args[0] != "reap" {
			return err
		}
		fmt.Fprintln(os.Stderr, "billing unavailable; allowing cleanup-only command, never new resources")
	} else if err = l.append(event{Kind: "reconcile", Amount: spent}); err != nil {
		return err
	}
	if l.Spent+l.active() >= alarmUSD {
		fmt.Fprintln(os.Stderr, "ALARM: account spend plus protected commitments is at least $80")
	}
	if args[0] == "watch" {
		deadline := time.Now().UTC().Add(time.Duration(arm.seconds()+60) * time.Second)
		if *until != "" {
			deadline, err = time.Parse(time.RFC3339, *until)
			if err != nil {
				return err
			}
		}
		l.Close()
		l = nil // Watcher must not hold the launcher's admission lock.
		return watch(ctx, p, *state, *job, deadline, arm.TeardownSeconds)
	}
	if args[0] == "reap" {
		r, ok := l.Jobs[*job]
		if !ok || r.Closed || !safeName.MatchString(*job) {
			return errors.New("reap requires an unresolved journaled job")
		}
		if time.Now().Before(r.Deadline) {
			return errors.New("reservation remains protected until its watchdog deadline; inspect resources without releasing it early")
		}
		if err = p.cleanup(ctx, *job); err != nil {
			return err
		}
		return l.append(event{Kind: "close", Job: *job})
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
	cat, err := p.catalog(ctx)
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
	if *verify || args[0] == "run" {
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
