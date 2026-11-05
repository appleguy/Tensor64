package main

import (
	"bufio"
	"bytes"
	"encoding/csv"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
)

const (
	manifestSchema = "t64.hil-manifest.v0"
	captureSchema  = "t64.g1score.capture.v1"
	replaySchema   = "t64.cpu-replay.v1"
	resultSchema   = "t64.g1score.result.v1"
	minimumPrompts = 5
	minimumTokens  = 128
	minimumTokS    = 1.0
	stretchBytes   = uint64(8357228)
	strictBytes    = uint64(7597480)
)

type Manifest struct {
	Schema  string           `json:"schema"`
	RunID   string           `json:"run_id"`
	Prompts []ManifestPrompt `json:"prompts"`
}

type ManifestPrompt struct {
	PromptID           string           `json:"prompt_id"`
	PackedExportSHA256 string           `json:"packed_export_sha256"`
	SamplerSettings    json.RawMessage  `json:"sampler_settings"`
	TokenTimestamps    []TokenTimestamp `json:"token_timestamps"`
}

type TokenTimestamp struct {
	TokenIndex int     `json:"token_index"`
	HostTime   *string `json:"host_time"`
}

type Capture struct {
	Schema              string          `json:"schema"`
	RunID               string          `json:"run_id"`
	RDRAMHighWaterBytes *uint64         `json:"rdram_high_water_bytes"`
	Prompts             []CapturePrompt `json:"prompts"`
}

type CapturePrompt struct {
	PromptID string          `json:"prompt_id"`
	Tokens   []CapturedToken `json:"tokens"`
}

type CapturedToken struct {
	TokenIndex int    `json:"token_index"`
	TokenID    int64  `json:"token_id"`
	Committed  bool   `json:"committed"`
	Visible    bool   `json:"visible"`
	LogitCRC   string `json:"logit_crc,omitempty"`
}

type Replay struct {
	Schema  string         `json:"schema"`
	RunID   string         `json:"run_id"`
	Prompts []ReplayPrompt `json:"prompts"`
}

type ReplayPrompt struct {
	PromptID           string          `json:"prompt_id"`
	PackedExportSHA256 string          `json:"packed_export_sha256"`
	SamplerSettings    json.RawMessage `json:"sampler_settings"`
	TokenIDs           []int64         `json:"token_ids"`
	TokenLogitCRCs     []string        `json:"token_logit_crcs,omitempty"`
}

type Reason struct {
	Code     string `json:"code"`
	PromptID string `json:"prompt_id,omitempty"`
	Detail   string `json:"detail,omitempty"`
}

type Checks struct {
	PromptCountPass     bool  `json:"prompt_count_pass"`
	DistinctPromptsPass bool  `json:"distinct_prompts_pass"`
	MinimumTokensPass   bool  `json:"minimum_tokens_pass"`
	TokenIdentityPass   *bool `json:"token_identity_pass"`
	ThroughputPass      *bool `json:"throughput_pass"`
	RDRAMTierPass       *bool `json:"rdram_tier_pass"`
}

type PromptResult struct {
	PromptID                string   `json:"prompt_id"`
	CommittedVisibleTokens  int      `json:"committed_visible_tokens"`
	FirstHostTime           *string  `json:"first_host_time,omitempty"`
	LastHostTime            *string  `json:"last_host_time,omitempty"`
	HostElapsedMilliseconds *float64 `json:"host_elapsed_ms,omitempty"`
	CommittedTokPerSecond   *float64 `json:"committed_tok_per_s,omitempty"`
	TokenIdentity           *bool    `json:"token_identity"`
	LogitCRCIdentity        *bool    `json:"logit_crc_identity"`
	RDRAMHighWaterBytes     *uint64  `json:"rdram_high_water_bytes,omitempty"`
	StretchTierPass         *bool    `json:"stretch_tier_pass,omitempty"`
	StrictTierPass          *bool    `json:"strict_tier_pass,omitempty"`
	Pass                    bool     `json:"pass"`
	Reasons                 []Reason `json:"reasons"`
}

type Result struct {
	Schema                 string         `json:"schema"`
	Verdict                string         `json:"verdict"`
	Tier                   string         `json:"tier"`
	MinimumPrompts         int            `json:"minimum_prompts"`
	MinimumTokensPerPrompt int            `json:"minimum_tokens_per_prompt"`
	MinimumTokPerSecond    float64        `json:"minimum_tok_per_s"`
	Thresholds             Thresholds     `json:"rdram_thresholds_bytes"`
	Checks                 Checks         `json:"checks"`
	TokenIdentity          *bool          `json:"token_identity"`
	LogitCRCIdentity       *bool          `json:"logit_crc_identity"`
	RDRAMHighWaterBytes    *uint64        `json:"rdram_high_water_bytes,omitempty"`
	StretchTierPass        *bool          `json:"stretch_tier_pass,omitempty"`
	StrictTierPass         *bool          `json:"strict_tier_pass,omitempty"`
	Prompts                []PromptResult `json:"prompts"`
	Reasons                []Reason       `json:"reasons"`
}

type Thresholds struct {
	Stretch uint64 `json:"stretch"`
	Strict  uint64 `json:"strict"`
}

func readManifest(path string) (Manifest, error) {
	var value Manifest
	if err := readJSON(path, &value); err != nil {
		return value, err
	}
	if value.Schema != manifestSchema {
		return value, fmt.Errorf("unsupported schema %q (want %q)", value.Schema, manifestSchema)
	}
	return value, nil
}

func readReplay(path string) (Replay, error) {
	var value Replay
	if err := readJSON(path, &value); err != nil {
		return value, err
	}
	if value.Schema != replaySchema {
		return value, fmt.Errorf("unsupported schema %q (want %q)", value.Schema, replaySchema)
	}
	return value, nil
}

func readCapture(path string) (Capture, error) {
	info, err := os.Stat(path)
	if err != nil {
		return Capture{}, err
	}
	if !info.IsDir() {
		var value Capture
		if err := readJSON(path, &value); err != nil {
			return value, err
		}
		if value.Schema != captureSchema {
			return value, fmt.Errorf("unsupported schema %q (want %q)", value.Schema, captureSchema)
		}
		return value, nil
	}
	return readU05Capture(path)
}

func readJSON(path string, value any) error {
	data, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	if err := decoder.Decode(value); err != nil {
		return fmt.Errorf("decode JSON: %w", err)
	}
	if err := decoder.Decode(new(any)); !errors.Is(err, io.EOF) {
		if err == nil {
			return fmt.Errorf("decode JSON: multiple top-level values")
		}
		return fmt.Errorf("decode JSON trailing data: %w", err)
	}
	return nil
}

type u05Metadata struct {
	G1Score *u05G1Metadata `json:"g1score"`
}

type u05G1Metadata struct {
	RunID               string  `json:"run_id"`
	RDRAMHighWaterBytes *uint64 `json:"rdram_high_water_bytes"`
}

func readU05Capture(dir string) (Capture, error) {
	metadataPath := filepath.Join(dir, "metadata.json")
	var metadata u05Metadata
	if err := readJSON(metadataPath, &metadata); err != nil {
		return Capture{}, err
	}
	capture := Capture{Schema: captureSchema}
	if metadata.G1Score != nil {
		capture.RunID = metadata.G1Score.RunID
		capture.RDRAMHighWaterBytes = metadata.G1Score.RDRAMHighWaterBytes
	}

	telemetryPath := filepath.Join(dir, "telemetry.txt")
	file, err := os.Open(telemetryPath)
	if err != nil {
		return Capture{}, err
	}
	defer file.Close()

	promptIndexes := make(map[string]int)
	scanner := bufio.NewScanner(file)
	scanner.Buffer(make([]byte, 4096), 1024*1024)
	lineNumber := 0
	for scanner.Scan() {
		lineNumber++
		line := scanner.Text()
		if !strings.HasPrefix(line, "T64BENCH,G1_TOKEN,") {
			continue
		}
		reader := csv.NewReader(strings.NewReader(line))
		reader.FieldsPerRecord = -1
		fields, err := reader.Read()
		if err != nil {
			return Capture{}, fmt.Errorf("telemetry.txt:%d: parse G1_TOKEN row: %w", lineNumber, err)
		}
		values := make(map[string]string)
		for _, field := range fields[2:] {
			key, value, ok := strings.Cut(field, "=")
			if ok && key != "" {
				if _, exists := values[key]; exists {
					return Capture{}, fmt.Errorf("telemetry.txt:%d: duplicate field %q", lineNumber, key)
				}
				values[key] = value
			}
		}
		promptID := values["prompt_id"]
		if promptID == "" {
			return Capture{}, fmt.Errorf("telemetry.txt:%d: G1_TOKEN row has no prompt_id", lineNumber)
		}
		index, err := strconv.Atoi(values["token_index"])
		if err != nil {
			return Capture{}, fmt.Errorf("telemetry.txt:%d: invalid token_index", lineNumber)
		}
		tokenID, err := strconv.ParseInt(values["token_id"], 10, 64)
		if err != nil {
			return Capture{}, fmt.Errorf("telemetry.txt:%d: invalid token_id", lineNumber)
		}
		committed, err := parseCaptureBool(values["committed"])
		if err != nil {
			return Capture{}, fmt.Errorf("telemetry.txt:%d: committed: %w", lineNumber, err)
		}
		visible, err := parseCaptureBool(values["visible"])
		if err != nil {
			return Capture{}, fmt.Errorf("telemetry.txt:%d: visible: %w", lineNumber, err)
		}
		promptIndex, exists := promptIndexes[promptID]
		if !exists {
			promptIndex = len(capture.Prompts)
			promptIndexes[promptID] = promptIndex
			capture.Prompts = append(capture.Prompts, CapturePrompt{PromptID: promptID})
		}
		capture.Prompts[promptIndex].Tokens = append(capture.Prompts[promptIndex].Tokens, CapturedToken{
			TokenIndex: index,
			TokenID:    tokenID,
			Committed:  committed,
			Visible:    visible,
			LogitCRC:   values["logit_crc"],
		})
	}
	if err := scanner.Err(); err != nil {
		return Capture{}, fmt.Errorf("read telemetry.txt: %w", err)
	}
	return capture, nil
}

func parseCaptureBool(value string) (bool, error) {
	switch strings.ToLower(value) {
	case "1", "true":
		return true, nil
	case "0", "false":
		return false, nil
	default:
		return false, fmt.Errorf("want 0, 1, true, or false; got %q", value)
	}
}

func verify(manifest Manifest, capture Capture, replay Replay, tier string) Result {
	result := Result{
		Schema:                 resultSchema,
		Verdict:                "FAIL",
		Tier:                   tier,
		MinimumPrompts:         minimumPrompts,
		MinimumTokensPerPrompt: minimumTokens,
		MinimumTokPerSecond:    minimumTokS,
		Thresholds:             Thresholds{Stretch: stretchBytes, Strict: strictBytes},
		Prompts:                make([]PromptResult, 0, len(manifest.Prompts)),
		Reasons:                make([]Reason, 0),
	}
	add := func(code, promptID, detail string) {
		result.Reasons = append(result.Reasons, Reason{Code: code, PromptID: promptID, Detail: detail})
	}

	if manifest.RunID == "" || capture.RunID == "" || replay.RunID == "" {
		add("missing_run_id", "", "all three inputs must identify the physical run")
	}
	if manifest.RunID != capture.RunID || manifest.RunID != replay.RunID {
		add("run_id_mismatch", "", "manifest, capture, and replay run_id values must match")
	}
	if len(manifest.Prompts) != minimumPrompts {
		add("prompt_count_not_five", "", fmt.Sprintf("found %d manifest prompts", len(manifest.Prompts)))
	}

	manifestMap, manifestDuplicates := indexManifest(manifest.Prompts)
	captureMap, captureDuplicates := indexCapture(capture.Prompts)
	replayMap, replayDuplicates := indexReplay(replay.Prompts)
	duplicateIDs := unionStrings(manifestDuplicates, captureDuplicates, replayDuplicates)
	for _, id := range duplicateIDs {
		add("duplicate_prompt", id, "prompt_id must occur once in each input")
	}
	if len(manifestMap) != minimumPrompts {
		add("distinct_prompt_count_not_five", "", fmt.Sprintf("found %d distinct manifest prompt IDs", len(manifestMap)))
	}
	for _, id := range extraIDs(captureMap, manifestMap) {
		add("unexpected_capture_prompt", id, "capture prompt is absent from the manifest")
	}
	for _, id := range extraIDs(replayMap, manifestMap) {
		add("unexpected_replay_prompt", id, "replay prompt is absent from the manifest")
	}

	if capture.RDRAMHighWaterBytes == nil {
		add("missing_rdram_high_water", "", "capture has no rdram_high_water_bytes")
	} else {
		result.RDRAMHighWaterBytes = capture.RDRAMHighWaterBytes
		stretchPass := *capture.RDRAMHighWaterBytes <= stretchBytes
		strictPass := *capture.RDRAMHighWaterBytes <= strictBytes
		result.StretchTierPass = boolPointer(stretchPass)
		result.StrictTierPass = boolPointer(strictPass)
		tierPass := stretchPass
		limit := stretchBytes
		if tier == "strict" {
			tierPass = strictPass
			limit = strictBytes
		}
		result.Checks.RDRAMTierPass = boolPointer(tierPass)
		if !tierPass {
			add("rdram_over_tier_limit", "", fmt.Sprintf("high-water %d B exceeds %s limit %d B", *capture.RDRAMHighWaterBytes, tier, limit))
		}
	}

	result.Checks.PromptCountPass = len(manifest.Prompts) == minimumPrompts
	result.Checks.DistinctPromptsPass = len(manifestMap) == minimumPrompts && len(duplicateIDs) == 0
	minimumPass := result.Checks.PromptCountPass && result.Checks.DistinctPromptsPass
	identityValues := make([]*bool, 0, len(manifest.Prompts))
	crcValues := make([]*bool, 0, len(manifest.Prompts))
	throughputPass := true
	throughputKnown := true
	for _, prompt := range manifest.Prompts {
		pr := PromptResult{
			PromptID:            prompt.PromptID,
			RDRAMHighWaterBytes: capture.RDRAMHighWaterBytes,
			StretchTierPass:     result.StretchTierPass,
			StrictTierPass:      result.StrictTierPass,
			Reasons:             make([]Reason, 0),
		}
		addPrompt := func(code, detail string) {
			pr.Reasons = append(pr.Reasons, Reason{Code: code, PromptID: prompt.PromptID, Detail: detail})
		}
		captured, hasCapture := captureMap[prompt.PromptID]
		replayed, hasReplay := replayMap[prompt.PromptID]
		if prompt.PromptID == "" {
			addPrompt("missing_prompt_id", "manifest prompt_id is empty")
		}
		if !hasCapture {
			addPrompt("missing_capture_prompt", "capture has no matching prompt")
		}
		if !hasReplay {
			addPrompt("missing_replay_prompt", "replay has no matching prompt")
		}

		visible := committedVisible(captured.Tokens)
		pr.CommittedVisibleTokens = len(visible)
		if duplicateTokenIndex(captured.Tokens) {
			addPrompt("duplicate_token_index", "capture token_index occurs more than once")
		}
		for _, token := range captured.Tokens {
			if token.TokenIndex < 0 {
				addPrompt("invalid_token_index", "capture token_index must be non-negative")
				break
			}
		}
		if len(visible) < minimumTokens {
			minimumPass = false
			addPrompt("prompt_below_128_committed_visible_tokens", fmt.Sprintf("found %d", len(visible)))
		}

		if hasCapture && hasReplay {
			pr.TokenIdentity = boolPointer(equalTokenIDs(visible, replayed.TokenIDs))
			if !*pr.TokenIdentity {
				addPrompt("token_identity_mismatch", "committed visible SC64 token IDs differ from the host replay")
			}
			if prompt.PackedExportSHA256 == "" || replayed.PackedExportSHA256 == "" {
				addPrompt("missing_packed_export_sha256", "manifest and replay must identify the packed export")
			} else if !validSHA256(prompt.PackedExportSHA256) || !validSHA256(replayed.PackedExportSHA256) {
				addPrompt("invalid_packed_export_sha256", "packed_export_sha256 must be 64 hexadecimal characters")
			} else if !strings.EqualFold(prompt.PackedExportSHA256, replayed.PackedExportSHA256) {
				addPrompt("packed_export_mismatch", "manifest and replay packed export hashes differ")
			}
			settingsMatch, settingsPresent := equalJSON(prompt.SamplerSettings, replayed.SamplerSettings)
			if !settingsPresent {
				addPrompt("missing_sampler_settings", "manifest and replay must contain sampler_settings")
			} else if !settingsMatch {
				addPrompt("sampler_settings_mismatch", "manifest and replay sampler settings differ")
			}
			pr.LogitCRCIdentity = compareLogitCRCs(visible, replayed.TokenLogitCRCs)
		} else {
			pr.TokenIdentity = boolPointer(false)
		}
		identityValues = append(identityValues, pr.TokenIdentity)
		crcValues = append(crcValues, pr.LogitCRCIdentity)

		rateOK, timed := scoreHostTimes(prompt.TokenTimestamps, visible, &pr, addPrompt)
		if !timed {
			throughputKnown = false
			throughputPass = false
		} else if !rateOK {
			throughputPass = false
		}
		pr.Pass = len(pr.Reasons) == 0
		result.Prompts = append(result.Prompts, pr)
	}
	result.Checks.MinimumTokensPass = minimumPass
	result.Checks.TokenIdentityPass = aggregateBool(identityValues)
	result.TokenIdentity = result.Checks.TokenIdentityPass
	result.LogitCRCIdentity = aggregateBool(crcValues)
	if throughputKnown {
		result.Checks.ThroughputPass = boolPointer(throughputPass)
	} else {
		result.Checks.ThroughputPass = boolPointer(false)
	}

	for _, prompt := range result.Prompts {
		if len(prompt.Reasons) != 0 {
			result.Reasons = append(result.Reasons, prompt.Reasons...)
		}
	}
	if len(result.Reasons) == 0 {
		result.Verdict = "PASS"
	}
	return result
}

func scoreHostTimes(times []TokenTimestamp, visible []CapturedToken, result *PromptResult, add func(string, string)) (bool, bool) {
	if len(visible) == 0 {
		add("missing_timestamp", "no committed visible token timestamps to score")
		return false, false
	}
	timeByIndex := make(map[int]TokenTimestamp, len(times))
	duplicate := false
	for _, stamp := range times {
		if _, exists := timeByIndex[stamp.TokenIndex]; exists {
			duplicate = true
		}
		timeByIndex[stamp.TokenIndex] = stamp
	}
	if duplicate {
		add("duplicate_timestamp_index", "token_index occurs more than once in token_timestamps")
		return false, false
	}

	parsed := make([]time.Time, 0, len(visible))
	missing := 0
	invalid := 0
	for _, token := range visible {
		stamp, exists := timeByIndex[token.TokenIndex]
		if !exists || stamp.HostTime == nil || strings.TrimSpace(*stamp.HostTime) == "" {
			missing++
			continue
		}
		when, err := time.Parse(time.RFC3339Nano, *stamp.HostTime)
		if err != nil {
			invalid++
			continue
		}
		parsed = append(parsed, when)
	}
	if missing > 0 {
		add("missing_timestamp", fmt.Sprintf("%d committed visible token(s) have no host_time", missing))
	}
	if invalid > 0 {
		add("invalid_timestamp", fmt.Sprintf("%d committed visible token(s) have an invalid RFC3339Nano host_time", invalid))
	}
	if missing > 0 || invalid > 0 || len(parsed) != len(visible) {
		return false, false
	}

	ordered := append([]CapturedToken(nil), visible...)
	sort.Slice(ordered, func(i, j int) bool { return ordered[i].TokenIndex < ordered[j].TokenIndex })
	firstStamp := timeByIndex[ordered[0].TokenIndex].HostTime
	lastStamp := timeByIndex[ordered[len(ordered)-1].TokenIndex].HostTime
	first, _ := time.Parse(time.RFC3339Nano, *firstStamp)
	last, _ := time.Parse(time.RFC3339Nano, *lastStamp)
	for i := 1; i < len(ordered); i++ {
		previous, _ := time.Parse(time.RFC3339Nano, *timeByIndex[ordered[i-1].TokenIndex].HostTime)
		current, _ := time.Parse(time.RFC3339Nano, *timeByIndex[ordered[i].TokenIndex].HostTime)
		if !current.After(previous) {
			add("timestamps_not_strictly_increasing", "host_time must increase between committed visible tokens")
			return false, false
		}
	}
	if len(ordered) < 2 {
		add("insufficient_timestamps_for_rate", "at least two committed visible tokens are needed")
		return false, false
	}
	span := last.Sub(first)
	if span <= 0 {
		add("non_positive_host_elapsed", "last committed token is not later than the first")
		return false, false
	}
	seconds := span.Seconds()
	rate := float64(len(ordered)-1) / seconds
	elapsedMS := float64(span) / float64(time.Millisecond)
	result.FirstHostTime = firstStamp
	result.LastHostTime = lastStamp
	result.HostElapsedMilliseconds = &elapsedMS
	result.CommittedTokPerSecond = &rate
	if rate < minimumTokS {
		add("throughput_below_1_tok_s", fmt.Sprintf("host rate %.6f tok/s", rate))
		return false, true
	}
	return true, true
}

func committedVisible(tokens []CapturedToken) []CapturedToken {
	result := make([]CapturedToken, 0, len(tokens))
	for _, token := range tokens {
		if token.Committed && token.Visible {
			result = append(result, token)
		}
	}
	sort.SliceStable(result, func(i, j int) bool { return result[i].TokenIndex < result[j].TokenIndex })
	return result
}

func equalTokenIDs(captured []CapturedToken, replayed []int64) bool {
	if len(captured) != len(replayed) {
		return false
	}
	for i := range captured {
		if captured[i].TokenID != replayed[i] {
			return false
		}
	}
	return true
}

func compareLogitCRCs(captured []CapturedToken, replayed []string) *bool {
	if len(captured) == 0 || len(captured) != len(replayed) {
		return nil
	}
	for i := range captured {
		if captured[i].LogitCRC == "" || replayed[i] == "" {
			return nil
		}
	}
	for i := range captured {
		if !strings.EqualFold(captured[i].LogitCRC, replayed[i]) {
			return boolPointer(false)
		}
	}
	return boolPointer(true)
}

func equalJSON(left, right json.RawMessage) (bool, bool) {
	if len(left) == 0 || len(right) == 0 || bytes.Equal(bytes.TrimSpace(left), []byte("null")) || bytes.Equal(bytes.TrimSpace(right), []byte("null")) {
		return false, false
	}
	canonical := func(raw json.RawMessage) ([]byte, error) {
		decoder := json.NewDecoder(bytes.NewReader(raw))
		decoder.UseNumber()
		var value any
		if err := decoder.Decode(&value); err != nil {
			return nil, err
		}
		return json.Marshal(value)
	}
	l, err := canonical(left)
	if err != nil {
		return false, false
	}
	r, err := canonical(right)
	if err != nil {
		return false, false
	}
	return bytes.Equal(l, r), true
}

func indexManifest(prompts []ManifestPrompt) (map[string]ManifestPrompt, []string) {
	index := make(map[string]ManifestPrompt, len(prompts))
	duplicates := make([]string, 0)
	for _, prompt := range prompts {
		if _, exists := index[prompt.PromptID]; exists {
			duplicates = append(duplicates, prompt.PromptID)
			continue
		}
		index[prompt.PromptID] = prompt
	}
	return index, uniqueSorted(duplicates)
}

func indexCapture(prompts []CapturePrompt) (map[string]CapturePrompt, []string) {
	index := make(map[string]CapturePrompt, len(prompts))
	duplicates := make([]string, 0)
	for _, prompt := range prompts {
		if _, exists := index[prompt.PromptID]; exists {
			duplicates = append(duplicates, prompt.PromptID)
			continue
		}
		index[prompt.PromptID] = prompt
	}
	return index, uniqueSorted(duplicates)
}

func indexReplay(prompts []ReplayPrompt) (map[string]ReplayPrompt, []string) {
	index := make(map[string]ReplayPrompt, len(prompts))
	duplicates := make([]string, 0)
	for _, prompt := range prompts {
		if _, exists := index[prompt.PromptID]; exists {
			duplicates = append(duplicates, prompt.PromptID)
			continue
		}
		index[prompt.PromptID] = prompt
	}
	return index, uniqueSorted(duplicates)
}

func extraIDs[T any, U any](got map[string]T, expected map[string]U) []string {
	result := make([]string, 0)
	for id := range got {
		if _, exists := expected[id]; !exists {
			result = append(result, id)
		}
	}
	sort.Strings(result)
	return result
}

func duplicateTokenIndex(tokens []CapturedToken) bool {
	seen := make(map[int]struct{}, len(tokens))
	for _, token := range tokens {
		if _, exists := seen[token.TokenIndex]; exists {
			return true
		}
		seen[token.TokenIndex] = struct{}{}
	}
	return false
}

func unionStrings(groups ...[]string) []string {
	values := make(map[string]struct{})
	for _, group := range groups {
		for _, value := range group {
			values[value] = struct{}{}
		}
	}
	result := make([]string, 0, len(values))
	for value := range values {
		result = append(result, value)
	}
	sort.Strings(result)
	return result
}

func uniqueSorted(values []string) []string {
	seen := make(map[string]struct{}, len(values))
	result := make([]string, 0, len(values))
	for _, value := range values {
		if _, exists := seen[value]; exists {
			continue
		}
		seen[value] = struct{}{}
		result = append(result, value)
	}
	sort.Strings(result)
	return result
}

func boolPointer(value bool) *bool { return &value }

func validSHA256(value string) bool {
	if len(value) != 64 {
		return false
	}
	_, err := hex.DecodeString(value)
	return err == nil
}

func aggregateBool(values []*bool) *bool {
	if len(values) == 0 {
		return nil
	}
	unknown := false
	for _, value := range values {
		if value == nil {
			unknown = true
		} else if !*value {
			return boolPointer(false)
		}
	}
	if unknown {
		return nil
	}
	return boolPointer(true)
}
