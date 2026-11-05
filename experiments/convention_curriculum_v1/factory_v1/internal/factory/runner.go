package factory

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

type ModelRequest struct {
	Family           string
	Role             string
	AuthorFamily     string
	Prompt           string
	WorkingDirectory string
	SchemaPath       string
	ResponsePath     string
}

type Usage struct {
	InputTokens  int64 `json:"input_tokens"`
	OutputTokens int64 `json:"output_tokens"`
	TotalTokens  int64 `json:"total_tokens"`
	Known        bool  `json:"known"`
}

type ModelResult struct {
	Family    string `json:"family"`
	Role      string `json:"role"`
	Response  string `json:"response"`
	Usage     Usage  `json:"usage"`
	WallNanos int64  `json:"wall_nanos"`
}

func BuildModelArgs(r ModelRequest) ([]string, string, error) {
	if r.Family != "luna" && r.Family != "sonnet" {
		return nil, "", fmt.Errorf("unknown model family %q", r.Family)
	}
	if r.Role != "author" && r.Role != "critic" {
		return nil, "", fmt.Errorf("role must be author or critic")
	}
	if r.AuthorFamily != "luna" && r.AuthorFamily != "sonnet" {
		return nil, "", fmt.Errorf("unknown author family %q", r.AuthorFamily)
	}
	if r.Role == "author" && r.Family != r.AuthorFamily {
		return nil, "", errors.New("author must run in the assigned author family")
	}
	if r.Role == "critic" && r.Family == r.AuthorFamily {
		return nil, "", errors.New("self-critique pairing prohibited")
	}
	if r.Prompt == "" || r.WorkingDirectory == "" || r.ResponsePath == "" {
		return nil, "", errors.New("prompt, isolated working directory and response path are required")
	}
	switch r.Family {
	case "luna":
		if r.SchemaPath == "" {
			return nil, "", errors.New("Codex requires an output schema")
		}
		return []string{"exec", "--ephemeral", "--sandbox", "read-only", "--skip-git-repo-check", "--json", "--output-schema", r.SchemaPath, "--output-last-message", r.ResponsePath, "-C", r.WorkingDirectory, "-"}, "codex", nil
	case "sonnet":
		return []string{"-p", "--model", "sonnet", "--no-session-persistence", "--tools", "", "--output-format", "json"}, "claude", nil
	default:
		return nil, "", fmt.Errorf("unknown model family %q", r.Family)
	}
}

func RunModel(ctx context.Context, r ModelRequest, lookup func(string) (string, error)) (ModelResult, error) {
	args, binary, err := BuildModelArgs(r)
	if err != nil {
		return ModelResult{}, err
	}
	const scratchRoot = "/Volumes/NVM/AI_Agent_Runtime/tmp/"
	cleanWorkdir := filepath.Clean(r.WorkingDirectory)
	if !filepath.IsAbs(cleanWorkdir) || !strings.HasPrefix(cleanWorkdir+string(os.PathSeparator), scratchRoot) {
		return ModelResult{}, fmt.Errorf("model working directory must be under %s", scratchRoot)
	}
	if err := os.MkdirAll(cleanWorkdir, 0o700); err != nil {
		return ModelResult{}, err
	}
	if err := RequirePrivateOutput(r.ResponsePath); err != nil {
		return ModelResult{}, err
	}
	if err := os.MkdirAll(filepath.Dir(r.ResponsePath), 0o700); err != nil {
		return ModelResult{}, err
	}
	path, err := lookup(binary)
	if err != nil {
		return ModelResult{}, err
	}
	var stdout, stderr bytes.Buffer
	cmd := exec.CommandContext(ctx, path, args...)
	cmd.Dir = r.WorkingDirectory
	cmd.Stdin = bytes.NewBufferString(r.Prompt)
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	start := time.Now()
	if err := cmd.Run(); err != nil {
		return ModelResult{}, fmt.Errorf("%s %s failed: %w; stderr=%q", binary, r.Role, err, stderr.String())
	}
	text, usage, err := decodeModelResponse(r.Family, stdout.Bytes(), r.ResponsePath)
	if err != nil {
		return ModelResult{}, err
	}
	if err := os.WriteFile(r.ResponsePath, []byte(text), 0o600); err != nil {
		return ModelResult{}, err
	}
	return ModelResult{Family: r.Family, Role: r.Role, Response: text, Usage: usage, WallNanos: time.Since(start).Nanoseconds()}, nil
}

func decodeModelResponse(family string, stdout []byte, responsePath string) (string, Usage, error) {
	if family == "luna" {
		body, err := os.ReadFile(responsePath)
		if err != nil {
			return "", Usage{}, fmt.Errorf("read Codex final response: %w", err)
		}
		return string(body), findUsage(stdout), nil
	}
	var envelope struct {
		Result string         `json:"result"`
		Usage  map[string]any `json:"usage"`
	}
	if err := json.Unmarshal(stdout, &envelope); err != nil {
		return "", Usage{}, fmt.Errorf("decode Claude JSON envelope: %w", err)
	}
	if envelope.Result == "" {
		return "", Usage{}, errors.New("Claude returned no result field")
	}
	usage := Usage{}
	usage.InputTokens = number(envelope.Usage["input_tokens"])
	usage.OutputTokens = number(envelope.Usage["output_tokens"])
	usage.TotalTokens = number(envelope.Usage["total_tokens"])
	usage.Known = usage.InputTokens > 0 || usage.OutputTokens > 0 || usage.TotalTokens > 0
	return envelope.Result, usage, nil
}

func findUsage(lines []byte) Usage {
	var result Usage
	dec := json.NewDecoder(bytes.NewReader(lines))
	for {
		var value any
		if err := dec.Decode(&value); err != nil {
			break
		}
		walkUsage(value, &result)
	}
	result.Known = result.InputTokens > 0 || result.OutputTokens > 0 || result.TotalTokens > 0
	return result
}

func walkUsage(value any, usage *Usage) {
	switch v := value.(type) {
	case map[string]any:
		for k, child := range v {
			switch k {
			case "input_tokens", "inputTokens":
				usage.InputTokens = max(usage.InputTokens, number(child))
			case "output_tokens", "outputTokens":
				usage.OutputTokens = max(usage.OutputTokens, number(child))
			case "total_tokens", "totalTokens":
				usage.TotalTokens = max(usage.TotalTokens, number(child))
			}
			walkUsage(child, usage)
		}
	case []any:
		for _, child := range v {
			walkUsage(child, usage)
		}
	}
}

func number(v any) int64 {
	if n, ok := v.(float64); ok && n >= 0 {
		return int64(n)
	}
	return 0
}

func RunForge(ctx context.Context, repoRoot string, args ...string) ([]byte, error) {
	for i := 0; i+1 < len(args); i++ {
		if args[i] == "--out" || args[i] == "--out-dir" {
			if err := RequirePrivateOutput(args[i+1]); err != nil {
				return nil, err
			}
		}
	}
	python := filepath.Join(repoRoot, ".venv", "bin", "python3")
	forge := filepath.Join(repoRoot, "experiments", "convention_curriculum_v1", "forge.py")
	cmdArgs := append([]string{forge}, args...)
	cmd := exec.CommandContext(ctx, python, cmdArgs...)
	cmd.Dir = repoRoot
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		return stdout.Bytes(), fmt.Errorf("existing forge.py command failed: %w; stderr=%q", err, stderr.String())
	}
	return stdout.Bytes(), nil
}

func BuildForgeExportArgs(reviewed []string, tokenizerPath, tokenizerSHA, outputDir string) ([]string, error) {
	if len(reviewed) == 0 || tokenizerPath == "" || outputDir == "" {
		return nil, errors.New("reviewed bundles, tokenizer path and private output directory are required")
	}
	if len(tokenizerSHA) != 64 {
		return nil, errors.New("explicit tokenizer SHA-256 is required")
	}
	if _, err := hex.DecodeString(tokenizerSHA); err != nil {
		return nil, errors.New("tokenizer SHA-256 is malformed")
	}
	if tokenizerSHA == "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98" {
		return nil, errors.New("b6f63c50 is a frozen research control, not a tokenizer-of-record default")
	}
	if err := RequirePrivateOutput(outputDir); err != nil {
		return nil, err
	}
	args := []string{"export", "--role", "train", "--tokenizer", tokenizerPath, "--tokenizer-sha256", tokenizerSHA, "--out-dir", outputDir}
	for _, path := range reviewed {
		args = append(args, "--reviewed", path)
	}
	return args, nil
}

func RunContractCheck(ctx context.Context, repoRoot, command string, args ...string) ([]byte, error) {
	if command != "verify" && command != "audit-batch" && command != "persona-lint" {
		return nil, fmt.Errorf("unsupported contract check command %q", command)
	}
	for _, arg := range args {
		if arg == "--apply" || arg == "--write" {
			return nil, errors.New("factory contract validation is read-only")
		}
	}
	python := filepath.Join(repoRoot, ".venv", "bin", "python3")
	checker := filepath.Join(repoRoot, "experiments", "convention_curriculum_v1", "contract_v1", "contract_check.py")
	cmdArgs := append([]string{checker, command}, args...)
	cmd := exec.CommandContext(ctx, python, cmdArgs...)
	cmd.Dir = repoRoot
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr
	if err := cmd.Run(); err != nil {
		return stdout.Bytes(), fmt.Errorf("contract_check.py %s failed: %w; stderr=%q", command, err, stderr.String())
	}
	return stdout.Bytes(), nil
}
