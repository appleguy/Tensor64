package factory

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"syscall"
	"time"
)

type heldLocalSlotKey struct{}

// Claim the existing per-provider lock files, so old and new workers share the
// same hard capacities. A slot is reserved before writing a provider intent.
func acquireReviewer(ctx context.Context, pool, stop string) (string, func(), error) {
	if pool == "" {
		pool = DefaultLocalPool
	}
	for {
		if stop != "" {
			if _, err := os.Stat(stop); err == nil {
				return "", nil, errors.New("global stop is set; refusing reviewer")
			} else if !errors.Is(err, os.ErrNotExist) {
				return "", nil, err
			}
		}
		for _, role := range []string{"critic", "critic-maya-s"} {
			dir := filepath.Join(pool, role)
			if err := os.MkdirAll(dir, 0700); err != nil {
				return "", nil, err
			}
			f, err := os.OpenFile(filepath.Join(dir, "slot-0.lock"), os.O_CREATE|os.O_RDWR, 0600)
			if err != nil {
				return "", nil, err
			}
			err = syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
			if err == nil {
				return role, func() { _ = syscall.Flock(int(f.Fd()), syscall.LOCK_UN); _ = f.Close() }, nil
			}
			_ = f.Close()
			if err != syscall.EWOULDBLOCK && err != syscall.EAGAIN {
				return "", nil, err
			}
		}
		select {
		case <-ctx.Done():
			return "", nil, ctx.Err()
		case <-time.After(100 * time.Millisecond):
		}
	}
}

// Existing immutable intents decide the model on restart, never the free slot.
func invokePooledCritic(ctx context.Context, opts PipelineOptions, prompt string, schema []byte, dir string) (string, CallReceipt, error) {
	inv, local := opts.Invoker.(LocalChatInvoker)
	if !local || os.Getenv("T64_QA_REVIEW_POOL") != "1" || opts.RouteBinding.ID() != "local-sabi-author/glm-critic" {
		return invokeRecorded(ctx, opts, opts.RouteBinding.Critic.Family, "critic", prompt, schema, dir)
	}
	var saved CallReceipt
	err := readJSON(filepath.Join(dir, "intent.json"), &saved)
	if err == nil {
		if saved.Model == "local/deepseek-v4.1-flash-maya-s-4090" && saved.Route == "local/deepseek-maya-s" {
			opts.RouteBinding.Critic, err = knownModel(saved.Model)
			if err != nil {
				return "", CallReceipt{}, err
			}
		}
		return invokeRecorded(ctx, opts, opts.RouteBinding.Critic.Family, "critic", prompt, schema, dir)
	}
	if !errors.Is(err, os.ErrNotExist) {
		return "", CallReceipt{}, fmt.Errorf("read critic intent: %w", err)
	}
	role, release, err := acquireReviewer(ctx, inv.PoolDir, opts.GlobalStopPath)
	if err != nil {
		return "", CallReceipt{}, err
	}
	defer release()
	if role == "critic-maya-s" {
		opts.RouteBinding.Critic, err = knownModel("local/deepseek-v4.1-flash-maya-s-4090")
		if err != nil {
			return "", CallReceipt{}, err
		}
	}
	return invokeRecorded(context.WithValue(ctx, heldLocalSlotKey{}, role), opts, opts.RouteBinding.Critic.Family, "critic", prompt, schema, dir)
}
