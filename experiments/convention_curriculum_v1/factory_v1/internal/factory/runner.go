package factory

import (
	"bytes"
	"context"
	"encoding/hex"
	"errors"
	"fmt"
	"os/exec"
	"path/filepath"
)

type ModelRequest struct {
	Family               string
	Model                string
	Route                string
	Role                 string
	AuthorFamily         string
	AuthorModel          string
	Prompt               string
	WorkingDirectory     string
	SchemaPath           string
	ResponsePath         string
	FreshContext         bool
	DynamicToolsDisabled bool
	WebSearchDisabled    bool
	ReadOnlySandbox      bool
}

type Usage struct {
	InputTokens  int64 `json:"input_tokens"`
	OutputTokens int64 `json:"output_tokens"`
	TotalTokens  int64 `json:"total_tokens"`
	Known        bool  `json:"known"`
}

type Isolation struct {
	FreshContext             bool   `json:"fresh_context"`
	WebSearchDisabled        bool   `json:"web_search_disabled"`
	DynamicToolsDisabled     bool   `json:"dynamic_tools_disabled"`
	ProviderBuiltinsDisabled bool   `json:"provider_builtins_disabled"`
	Sandbox                  string `json:"sandbox"`
	WorkingDirectory         string `json:"working_directory"`
	Endpoint                 string `json:"endpoint,omitempty"`
	RequestSHA256            string `json:"request_sha256,omitempty"`
}

type ModelResult struct {
	Isolation      Isolation `json:"isolation"`
	Model          string    `json:"model"`
	Family         string    `json:"family"`
	Role           string    `json:"role"`
	Response       string    `json:"response"`
	Usage          Usage     `json:"usage"`
	WallNanos      int64     `json:"wall_nanos"`
	Endpoint       string    `json:"endpoint,omitempty"`
	RequestSHA256  string    `json:"request_sha256,omitempty"`
	RequestSHA256s []string  `json:"request_sha256s,omitempty"`
	QueueNanos     int64     `json:"queue_nanos,omitempty"`
	ServeNanos     int64     `json:"serve_nanos,omitempty"`
}

// ModelInvoker is supplied by the authorized Paperclip NAR host runtime. It
// must honor the declared provider controls for each request. This module
// intentionally contains no model CLI launcher.
type ModelInvoker interface {
	Invoke(context.Context, ModelRequest) (ModelResult, error)
}

func ValidateModelRequest(r ModelRequest) error {
	binding, err := knownModel(r.Model)
	if err != nil {
		return err
	}
	if binding.Family != r.Family || binding.Route != r.Route {
		return errors.New("model family does not match catalog")
	}
	if r.Role != "author" && r.Role != "critic" {
		return errors.New("role must be author or critic")
	}
	if r.AuthorFamily != "gpt" && r.AuthorFamily != "qwen" && r.AuthorFamily != "deepseek" {
		return fmt.Errorf("unknown or policy-closed author family %q", r.AuthorFamily)
	}
	if r.Role == "author" && r.Family != r.AuthorFamily {
		return errors.New("author must run in the assigned author family")
	}
	if r.Role == "critic" && r.Family == r.AuthorFamily && !(r.AuthorModel == "codex/gpt-6-luna" && r.Model == "codex/gpt-6.1-terra") &&
		!(r.AuthorModel == "local/w680-sabi-noema" && r.Model == "local/w680-sabi-noema") {
		return errors.New("self-critique pairing prohibited")
	}
	if r.Prompt == "" || r.WorkingDirectory == "" || r.SchemaPath == "" || r.ResponsePath == "" {
		return errors.New("prompt, isolated working directory, output schema and response path are required")
	}
	if !r.FreshContext || !r.DynamicToolsDisabled || !r.WebSearchDisabled || !r.ReadOnlySandbox {
		return errors.New("model requests require fresh context, disabled dynamic tools and web search, and read-only sandbox")
	}
	return nil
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
