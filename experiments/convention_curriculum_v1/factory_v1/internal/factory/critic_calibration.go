package factory

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"time"
)

// CriticCalibration submits a blinded multi-source calibration as one recorded call.
func CriticCalibration(ctx context.Context, repo, input, out, extra string, timeout time.Duration) (string, error) {
	if err := RequirePrivateOutput(out); err != nil {
		return "", err
	}
	blind, err := os.ReadFile(input)
	if err != nil {
		return "", err
	}
	rubric, err := os.ReadFile(filepath.Join(repo, "experiments/convention_curriculum_v1/prompts/06_critic.md"))
	if err != nil {
		return "", err
	}
	persona, err := os.ReadFile(filepath.Join(repo, "experiments/convention_curriculum_v1/PERSONA.md"))
	if err != nil {
		return "", err
	}
	prompt := string(rubric) + "\n\n# PERSONA\n" + string(persona) + "\n\nCALIBRATION OUTPUT OVERRIDE: Review every numbered item independently against its own source. Return only a JSON object with key reviews containing one object per item. Each object must contain id (the given three-digit id as a string), verdict (accept, repair, or reject), scores (object with correctness, coherence, usefulness, voice, each an integer from 0 to 4), and defects (array of strings; quote the exact faulty span for every non-accept). Do not return candidate hashes or any extra keys. The complete input follows.\n" + extra + "\n" + string(blind)
	schema := []byte(`{"type":"object","additionalProperties":false,"required":["reviews"],"properties":{"reviews":{"type":"array","items":{"type":"object"}}}}`)
	route, err := criticPassRoute("codex/gpt-6-luna", "deepseek-4090")
	if err != nil {
		return "", err
	}
	opts := PipelineOptions{OutputRoot: out, RouteBinding: route, Invoker: LocalChatInvoker{DisableThinking: true, WaitOnRouterBusy: true, CriticMaxTokens: 16384}, Timeout: timeout, MaxCalls: 400, RenewableBudget: true, criticPass: true}
	response, _, err := invokeRecorded(ctx, opts, route.Critic.Family, "critic", prompt, schema, filepath.Join(out, "calls", "calibration"))
	if err != nil {
		return "", fmt.Errorf("calibration model call: %w", err)
	}
	return response, nil
}
