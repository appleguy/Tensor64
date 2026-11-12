// SC64 runner MCP bridge supporting pinned G3 pilot and lever ABBA modes.
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

type request struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params"`
}

type call struct {
	Name      string                 `json:"name"`
	Arguments map[string]interface{} `json:"arguments"`
}

type toolArgs struct {
	Mode       string `json:"mode"`
	Lever      string `json:"lever"`
	OutputRoot string `json:"output_root"`
	BuildA     string `json:"build_a"`
	BuildB     string `json:"build_b"`
}

// BuildABBAArgs constructs arguments and expected summary path for a lever's run_abba_physical.py.
func BuildABBAArgs(repoRoot, lever, outputRoot, buildA, buildB string) ([]string, string, error) {
	lever = strings.TrimSpace(lever)
	if lever == "" {
		return nil, "", fmt.Errorf("lever is required for abba mode")
	}
	if !strings.HasPrefix(lever, "lever") {
		lever = "lever" + lever
	}

	scriptPath := filepath.Join(repoRoot, "codesign", "binding_chain_750", lever, "run_abba_physical.py")

	if outputRoot == "" {
		ts := time.Now().Format("20060102-150405")
		outputRoot = filepath.Join("/Volumes/NVM/Tensor64-Private/working", fmt.Sprintf("b-7bk-%s-abba-%s", lever, ts))
	}
	summaryPath := filepath.Join(outputRoot, "ABBA_SUMMARY.json")

	args := []string{scriptPath}
	if lever == "lever5" {
		if buildA == "" {
			buildA = "/Volumes/NVM/Tensor64-Private/working/b-7bk-lever5-builds/A/g5l2"
		}
		if buildB == "" {
			buildB = "/Volumes/NVM/Tensor64-Private/working/b-7bk-lever5-builds/B/g5l2"
		}
		args = append(args, "--build-a", buildA, "--build-b", buildB)
	} else {
		if buildA != "" {
			args = append(args, "--build-a", buildA)
		}
		if buildB != "" {
			args = append(args, "--build-b", buildB)
		}
	}
	args = append(args, "--output-root", outputRoot, "--execute")
	return args, summaryPath, nil
}

func formatBoundedABBAPut(exitCode int, summaryPath string, output []byte) string {
	lines := strings.Split(string(output), "\n")
	tailStart := 0
	if len(lines) > 30 {
		tailStart = len(lines) - 30
	}
	tail := strings.Join(lines[tailStart:], "\n")
	msg := fmt.Sprintf("exit status: %d\nABBA_SUMMARY: %s\nlast lines:\n%s", exitCode, summaryPath, tail)
	if len(msg) > 8192 {
		msg = msg[:8192] + "\n[output truncated]"
	}
	return msg
}

func main() {
	in := bufio.NewScanner(os.Stdin)
	in.Buffer(make([]byte, 4096), 1024*1024)
	out := bufio.NewWriter(os.Stdout)
	used := false
	repoRoot := "/Volumes/NVM/AI_Coding_Projects/Tensor64"

	for in.Scan() {
		var q request
		if json.Unmarshal(in.Bytes(), &q) != nil || len(q.ID) == 0 {
			continue
		}
		var result any
		switch q.Method {
		case "initialize":
			result = map[string]any{
				"protocolVersion": "2025-03-26",
				"capabilities":    map[string]any{"tools": map[string]any{}},
				"serverInfo":      map[string]string{"name": "sc64", "version": "2"},
			}
		case "ping":
			result = map[string]any{}
		case "tools/list":
			result = map[string]any{
				"tools": []any{
					map[string]any{
						"name":        "sc64-run",
						"description": "Run SC64 tasks: pinned G3 pilot (default) or lever ABBA run through the sc64_session queue (wait_timeout 3600).",
						"inputSchema": map[string]any{
							"type": "object",
							"properties": map[string]any{
								"mode": map[string]any{
									"type":        "string",
									"enum":        []string{"pilot", "abba"},
									"description": "Mode to run: 'pilot' (default) or 'abba'",
								},
								"lever": map[string]any{
									"type":        "string",
									"description": "Lever name for abba mode (e.g. lever3, lever6)",
								},
								"output_root": map[string]any{
									"type":        "string",
									"description": "Optional output root directory",
								},
								"build_a": map[string]any{
									"type":        "string",
									"description": "Optional build A root",
								},
								"build_b": map[string]any{
									"type":        "string",
									"description": "Optional build B root",
								},
							},
						},
					},
				},
			}
		case "tools/call":
			var c call
			if json.Unmarshal(q.Params, &c) != nil || c.Name != "sc64-run" {
				result = map[string]any{"isError": true, "content": []any{map[string]string{"type": "text", "text": "Blocked: unknown tool"}}}
				break
			}
			if used {
				result = map[string]any{"isError": true, "content": []any{map[string]string{"type": "text", "text": "Blocked: trial already attempted; no automatic retry"}}}
				break
			}
			used = true

			// Parse arguments
			var args toolArgs
			if len(c.Arguments) > 0 {
				argBytes, _ := json.Marshal(c.Arguments)
				_ = json.Unmarshal(argBytes, &args)
			}

			if args.Mode == "abba" || (args.Mode == "" && args.Lever != "") {
				// ABBA mode
				cmdArgs, summaryPath, err := BuildABBAArgs(repoRoot, args.Lever, args.OutputRoot, args.BuildA, args.BuildB)
				if err != nil {
					result = map[string]any{"isError": true, "content": []any{map[string]string{"type": "text", "text": fmt.Sprintf("Error building ABBA args: %v", err)}}}
					break
				}
				cmd := exec.Command("/usr/bin/python3", cmdArgs...)
				b, err := cmd.CombinedOutput()
				exitCode := 0
				if cmd.ProcessState != nil {
					exitCode = cmd.ProcessState.ExitCode()
				} else if err != nil {
					exitCode = 1
				}
				msg := formatBoundedABBAPut(exitCode, summaryPath, b)
				result = map[string]any{"isError": err != nil, "content": []any{map[string]string{"type": "text", "text": msg}}}
			} else {
				// Default pilot mode runs hardened runner with preflight
				runnerScript := filepath.Join(repoRoot, "ops", "sabi-sc64", "cmd", "sc64-run")
				cmd := exec.Command("/usr/bin/python3", runnerScript)
				b, err := cmd.CombinedOutput()
				msg := string(b)
				if len(msg) > 8192 {
					msg = msg[:8192] + "\n[output truncated]"
				}
				result = map[string]any{"isError": err != nil, "content": []any{map[string]string{"type": "text", "text": msg}}}
			}
		default:
			fmt.Fprintf(out, "{\"jsonrpc\":\"2.0\",\"id\":%s,\"error\":{\"code\":-32601,\"message\":\"method not found\"}}\n", q.ID)
			out.Flush()
			continue
		}
		b, err := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": q.ID, "result": result})
		if err == nil {
			fmt.Fprintln(out, string(b))
			out.Flush()
		}
	}
}
