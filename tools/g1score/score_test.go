package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func validInputs(tokens int, rate float64) (Manifest, Capture, Replay) {
	manifest := Manifest{Schema: manifestSchema, RunID: "run-test"}
	highWater := stretchBytes
	capture := Capture{Schema: captureSchema, RunID: manifest.RunID, RDRAMHighWaterBytes: &highWater}
	replay := Replay{Schema: replaySchema, RunID: manifest.RunID}
	settings := json.RawMessage(`{"temperature":0.8,"top_p":0.95,"seed":17}`)
	start := time.Date(2026, 11, 5, 16, 0, 0, 0, time.UTC)
	for promptIndex := 0; promptIndex < minimumPrompts; promptIndex++ {
		promptID := fmt.Sprintf("prompt-%d", promptIndex+1)
		hash := strings.Repeat("a", 64)
		manifestPrompt := ManifestPrompt{
			PromptID:           promptID,
			PackedExportSHA256: hash,
			SamplerSettings:    append(json.RawMessage(nil), settings...),
		}
		capturePrompt := CapturePrompt{PromptID: promptID}
		replayPrompt := ReplayPrompt{
			PromptID:           promptID,
			PackedExportSHA256: hash,
			SamplerSettings:    append(json.RawMessage(nil), settings...),
		}
		for tokenIndex := 0; tokenIndex < tokens; tokenIndex++ {
			when := start.Add(time.Duration(float64(tokenIndex) * float64(time.Second) / rate))
			hostTime := when.Format(time.RFC3339Nano)
			manifestPrompt.TokenTimestamps = append(manifestPrompt.TokenTimestamps, TokenTimestamp{TokenIndex: tokenIndex, HostTime: &hostTime})
			tokenID := int64(promptIndex*1000 + tokenIndex)
			crc := fmt.Sprintf("%08x", tokenID+9000)
			capturePrompt.Tokens = append(capturePrompt.Tokens, CapturedToken{
				TokenIndex: tokenIndex,
				TokenID:    tokenID,
				Committed:  true,
				Visible:    true,
				LogitCRC:   crc,
			})
			replayPrompt.TokenIDs = append(replayPrompt.TokenIDs, tokenID)
			replayPrompt.TokenLogitCRCs = append(replayPrompt.TokenLogitCRCs, crc)
		}
		manifest.Prompts = append(manifest.Prompts, manifestPrompt)
		capture.Prompts = append(capture.Prompts, capturePrompt)
		replay.Prompts = append(replay.Prompts, replayPrompt)
	}
	return manifest, capture, replay
}

func TestValidFivePromptsPassAtTierBoundary(t *testing.T) {
	manifest, capture, replay := validInputs(minimumTokens, 1.25)
	result := verify(manifest, capture, replay, "stretch")
	if result.Verdict != "PASS" {
		t.Fatalf("want PASS, got %s: %+v", result.Verdict, result.Reasons)
	}
	if result.Checks.TokenIdentityPass == nil || !*result.Checks.TokenIdentityPass {
		t.Fatal("token identity should pass")
	}
	if result.LogitCRCIdentity == nil || !*result.LogitCRCIdentity {
		t.Fatal("logit CRC identity should pass independently")
	}
	if result.StrictTierPass == nil || *result.StrictTierPass {
		t.Fatal("stretch boundary should be reported as outside strict tier")
	}
}

func TestOneFlippedTokenFailsIdentity(t *testing.T) {
	manifest, capture, replay := validInputs(minimumTokens, 1.25)
	capture.Prompts[0].Tokens[42].TokenID++
	result := verify(manifest, capture, replay, "stretch")
	if result.Verdict != "FAIL" || result.Prompts[0].TokenIdentity == nil || *result.Prompts[0].TokenIdentity {
		t.Fatalf("flipped token must fail identity: %+v", result)
	}
	if !hasReason(result, "token_identity_mismatch") {
		t.Fatalf("missing token identity reason: %+v", result.Reasons)
	}
}

func Test127TokensPerPromptFails(t *testing.T) {
	manifest, capture, replay := validInputs(127, 1.25)
	result := verify(manifest, capture, replay, "stretch")
	if result.Verdict != "FAIL" || !hasReason(result, "prompt_below_128_committed_visible_tokens") {
		t.Fatalf("127 tokens must fail with a named reason: %+v", result)
	}
}

func TestRateBelowOneFails(t *testing.T) {
	manifest, capture, replay := validInputs(minimumTokens, 0.99)
	result := verify(manifest, capture, replay, "stretch")
	if result.Verdict != "FAIL" || !hasReason(result, "throughput_below_1_tok_s") {
		t.Fatalf("0.99 tok/s must fail with a named reason: %+v", result)
	}
}

func TestOneByteOverTierFails(t *testing.T) {
	manifest, capture, replay := validInputs(minimumTokens, 1.25)
	value := stretchBytes + 1
	capture.RDRAMHighWaterBytes = &value
	result := verify(manifest, capture, replay, "stretch")
	if result.Verdict != "FAIL" || !hasReason(result, "rdram_over_tier_limit") {
		t.Fatalf("one byte over stretch must fail: %+v", result)
	}
}

func TestMissingTimestampFailsClosed(t *testing.T) {
	manifest, capture, replay := validInputs(minimumTokens, 1.25)
	manifest.Prompts[0].TokenTimestamps[17].HostTime = nil
	result := verify(manifest, capture, replay, "stretch")
	if result.Verdict != "FAIL" || !hasReason(result, "missing_timestamp") {
		t.Fatalf("missing timestamp must fail with a named reason: %+v", result)
	}
	if result.Prompts[0].CommittedTokPerSecond != nil {
		t.Fatal("rate must be unknown when a committed token timestamp is missing")
	}
}

func TestDuplicatePromptFails(t *testing.T) {
	manifest, capture, replay := validInputs(minimumTokens, 1.25)
	manifest.Prompts = append(manifest.Prompts, manifest.Prompts[0])
	result := verify(manifest, capture, replay, "stretch")
	if result.Verdict != "FAIL" || !hasReason(result, "duplicate_prompt") {
		t.Fatalf("duplicate prompt must fail with a named reason: %+v", result)
	}
}

func TestLogitCRCIsSeparateFromPassFail(t *testing.T) {
	manifest, capture, replay := validInputs(minimumTokens, 1.25)
	replay.Prompts[1].TokenLogitCRCs[3] = "deadbeef"
	result := verify(manifest, capture, replay, "stretch")
	if result.Verdict != "PASS" {
		t.Fatalf("CRC mismatch must not change G1(a) verdict: %+v", result.Reasons)
	}
	if result.LogitCRCIdentity == nil || *result.LogitCRCIdentity {
		t.Fatal("CRC mismatch must be reported separately")
	}
}

func TestU05CaptureDirectoryAdapter(t *testing.T) {
	dir := t.TempDir()
	metadata := `{"rom_build_id":"build-1","g1score":{"run_id":"run-1","rdram_high_water_bytes":7000000}}`
	if err := os.WriteFile(filepath.Join(dir, "metadata.json"), []byte(metadata), 0o600); err != nil {
		t.Fatal(err)
	}
	telemetry := "META,rom_build_id=build-1\nT64BENCH,G1_TOKEN,prompt_id=p1,token_index=0,token_id=17,committed=1,visible=true,logit_crc=00000011\n"
	if err := os.WriteFile(filepath.Join(dir, "telemetry.txt"), []byte(telemetry), 0o600); err != nil {
		t.Fatal(err)
	}
	capture, err := readCapture(dir)
	if err != nil {
		t.Fatal(err)
	}
	if capture.RunID != "run-1" || capture.RDRAMHighWaterBytes == nil || *capture.RDRAMHighWaterBytes != 7000000 {
		t.Fatalf("unexpected capture metadata: %+v", capture)
	}
	if len(capture.Prompts) != 1 || len(capture.Prompts[0].Tokens) != 1 || capture.Prompts[0].Tokens[0].TokenID != 17 {
		t.Fatalf("unexpected token records: %+v", capture.Prompts)
	}
}

func TestSamplerSettingsObjectKeyOrderDoesNotMatter(t *testing.T) {
	left := json.RawMessage(`{"top_p":0.95,"seed":17}`)
	right := json.RawMessage(`{"seed":17,"top_p":0.95}`)
	equal, present := equalJSON(left, right)
	if !present || !equal {
		t.Fatal("sampler settings JSON object order should not affect identity")
	}
}

func hasReason(result Result, code string) bool {
	for _, reason := range result.Reasons {
		if reason.Code == code {
			return true
		}
	}
	return false
}

func TestVerifierIsDeterministic(t *testing.T) {
	manifest, capture, replay := validInputs(minimumTokens, 1.25)
	first := verify(manifest, capture, replay, "stretch")
	second := verify(manifest, capture, replay, "stretch")
	firstJSON, err := json.Marshal(first)
	if err != nil {
		t.Fatal(err)
	}
	secondJSON, err := json.Marshal(second)
	if err != nil {
		t.Fatal(err)
	}
	if string(firstJSON) != string(secondJSON) {
		t.Fatal("repeated scoring produced different JSON")
	}
}

func TestVerifyCommandWritesVerdictJSON(t *testing.T) {
	manifest, capture, replay := validInputs(minimumTokens, 1.25)
	dir := t.TempDir()
	writeInput := func(name string, value any) string {
		t.Helper()
		data, err := json.Marshal(value)
		if err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, data, 0o600); err != nil {
			t.Fatal(err)
		}
		return path
	}
	manifestPath := writeInput("manifest.json", manifest)
	capturePath := writeInput("capture.json", capture)
	replayPath := writeInput("replay.json", replay)
	var stdout, stderr bytes.Buffer
	status := run([]string{
		"verify",
		"--manifest", manifestPath,
		"--capture", capturePath,
		"--replay", replayPath,
		"--json",
	}, &stdout, &stderr)
	if status != 0 {
		t.Fatalf("verify exit=%d stderr=%q", status, stderr.String())
	}
	var result Result
	if err := json.Unmarshal(stdout.Bytes(), &result); err != nil {
		t.Fatalf("invalid verdict JSON: %v: %s", err, stdout.String())
	}
	if result.Schema != resultSchema || result.Verdict != "PASS" || len(result.Prompts) != minimumPrompts {
		t.Fatalf("unexpected CLI result: %+v", result)
	}
}
