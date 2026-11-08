package factory

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

const scratchRoot = "/Volumes/NVM/AI_Agent_Runtime/tmp/t64-factory"

// StandaloneNAR invokes the existing shared-daemon NAR, never a provider CLI.
// Local Qwen remains unavailable until its existing server/capacity is live.
type StandaloneNAR struct{}

func (StandaloneNAR) Invoke(ctx context.Context, r ModelRequest) (ModelResult, error) {
	if err := ValidateModelRequest(r); err != nil {
		return ModelResult{}, err
	}
	if r.Model != "codex/gpt-6-luna" && r.Model != "codex/gpt-6.1-terra" {
		return ModelResult{}, errors.New("NAR local Qwen transport unavailable: existing 3090 route not connected")
	}
	if err := RequirePrivateOutput(r.ResponsePath); err != nil {
		return ModelResult{}, err
	}
	scratch := filepath.Clean(r.WorkingDirectory)
	rel, err := filepath.Rel(scratchRoot, scratch)
	if err != nil || rel == "." || strings.HasPrefix(rel, "..") || filepath.IsAbs(rel) {
		return ModelResult{}, errors.New("scratch path must be a new child of the factory scratch root")
	}
	if err := os.MkdirAll(scratchRoot, 0700); err != nil {
		return ModelResult{}, err
	}
	// A pre-existing directory may contain another request's state or a symlink.
	if err := os.Mkdir(scratch, 0700); err != nil {
		return ModelResult{}, fmt.Errorf("fresh scratch unavailable: %w", err)
	}
	receiptDir := filepath.Join(filepath.Dir(r.ResponsePath), "nar-receipt")
	if _, err := os.Lstat(receiptDir); !errors.Is(err, os.ErrNotExist) {
		return ModelResult{}, errors.New("NAR receipt path already exists or cannot be checked; refusing replay")
	}
	cmd := exec.CommandContext(ctx, "/opt/homebrew/bin/node", "/Volumes/NVM/Paperclip/master/packages/paperclip-runner/scripts/run-standalone-codex.mjs",
		"--codex-home", "/Volumes/NVM/Paperclip/workspaces/platform-lead-outside/context/codex-home", "--cwd", scratch,
		"--model", strings.TrimPrefix(r.Model, "codex/"), "--effort", "medium", "--sandbox", "read-only", "--web-search", "disabled",
		"--receipt-dir", receiptDir, "--timeout-ms", "1800000", "--name", "t64-qa", "--prompt", r.Prompt)
	start := time.Now()
	output, err := cmd.CombinedOutput()
	if err != nil {
		return ModelResult{}, fmt.Errorf("NAR standalone failed (outcome may be unknown; do not retry): %w: %.1000s", err, output)
	}
	text, err := narFinal(filepath.Join(receiptDir, "receipt.jsonl"))
	if err != nil {
		return ModelResult{}, err
	}
	return ModelResult{Model: r.Model, Family: r.Family, Role: r.Role, Response: text, WallNanos: time.Since(start).Nanoseconds(),
		Isolation: Isolation{FreshContext: true, WebSearchDisabled: true, DynamicToolsDisabled: true, ProviderBuiltinsDisabled: false, Sandbox: "read-only", WorkingDirectory: scratch}}, nil
}

// Select only a completed final assistant message, never reasoning or deltas.
func narFinal(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 4096), 16*1024*1024)
	var answer string
	for scanner.Scan() {
		var row struct {
			Phase string `json:"phase"`
			Event struct {
				EventType string `json:"eventType"`
				Payload   struct {
					Kind    string `json:"kind"`
					Channel string `json:"channel"`
					Text    string `json:"text"`
				} `json:"payload"`
			} `json:"event"`
		}
		if err := json.Unmarshal(scanner.Bytes(), &row); err != nil {
			return "", err
		}
		if row.Phase == "event" && row.Event.EventType == "item.completed" && row.Event.Payload.Kind == "agentMessage" && row.Event.Payload.Channel == "final" {
			if answer != "" {
				return "", errors.New("multiple final assistant messages in NAR receipt")
			}
			answer = row.Event.Payload.Text
		}
	}
	if err := scanner.Err(); err != nil {
		return "", err
	}
	if strings.TrimSpace(answer) == "" {
		return "", errors.New("NAR receipt has no final assistant message")
	}
	return answer, nil
}
