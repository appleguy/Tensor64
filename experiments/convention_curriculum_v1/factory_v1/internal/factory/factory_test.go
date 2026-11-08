package factory

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestRunUnitRequiresNARInvokerBeforeWritingArtifacts(t *testing.T) {
	root := filepath.Join(t.TempDir(), "pilot-output")
	_, err := RunUnit(t.Context(), PipelineOptions{OutputRoot: root, Config: DefaultConfig()}, "plan-hash", Unit{})
	if err == nil || !strings.Contains(err.Error(), "Paperclip NAR ModelInvoker") {
		t.Fatalf("expected fail-closed NAR requirement, got %v", err)
	}
	if _, statErr := os.Stat(root); !os.IsNotExist(statErr) {
		t.Fatalf("missing NAR invoker should not create output, stat error = %v", statErr)
	}
}

func TestCollectUnitCallReceiptsMissingUnitReturnsEmpty(t *testing.T) {
	receipts, err := collectUnitCallReceipts(t.TempDir(), "unit-a")
	if err != nil || len(receipts) != 0 {
		t.Fatalf("missing unit should have no receipts: %#v, %v", receipts, err)
	}
}

func TestMayStartBurstLaneRequiresFreshOpenTickAndHonorsShedOrder(t *testing.T) {
	dir := t.TempDir()
	config := filepath.Join(dir, "config.json")
	state := filepath.Join(dir, "state.json")
	log := filepath.Join(dir, "events.jsonl")
	write(t, config, `{"pacer":{"enabled":true,"shedOrder":["sonnet","luna"],"maxMeterAge":"10m"},"seats":[{"lane":"luna","minSlots":1},{"lane":"sonnet","minSlots":1}]}`)
	write(t, state, `{"unloaded":false,"paceActive":2}`)
	write(t, log, `{"kind":"tick","gateOpen":true,"reason":"","ts":"2026-11-05T00:00:00Z"}`)
	now := time.Date(2026, 11, 5, 0, 1, 0, 0, time.UTC)
	if allowed, reason, err := MayStartBurstLane(config, state, log, "luna", now); err != nil || !allowed {
		t.Fatalf("fresh open lane should run: %v, %q, %v", allowed, reason, err)
	}
	write(t, state, `{"unloaded":false,"paceActive":0}`)
	if allowed, reason, err := MayStartBurstLane(config, state, log, "luna", now); err != nil || allowed || !strings.Contains(reason, "shed order") {
		t.Fatalf("shed lane should stop: %v, %q, %v", allowed, reason, err)
	}
	write(t, state, `{"unloaded":false,"paceActive":2}`)
	if allowed, reason, err := MayStartBurstLane(config, state, log, "luna", now.Add(11*time.Minute)); err != nil || allowed || !strings.Contains(reason, "stale") {
		t.Fatalf("stale tick should stop: %v, %q, %v", allowed, reason, err)
	}
}

func TestTokenizerProfileValidatesRequestedProvisionalCandidate(t *testing.T) {
	var tok tokenizerJSON
	tok.Model.Type = "BPE"
	tok.Model.Vocab = make(map[string]int, 16_384)
	tok.PreTokenizer.Type = "ByteLevel"
	for id, token := range byteLevelAlphabet() {
		tok.Model.Vocab[token] = id
	}
	for id := len(tok.Model.Vocab); id < 16_384; id++ {
		tok.Model.Vocab[fmt.Sprintf("extra-%05d", id)] = id
	}
	tok.AddedTokens = append(tok.AddedTokens, struct {
		Content string `json:"content"`
		ID      int    `json:"id"`
		Special bool   `json:"special"`
	}{Content: "<|t64_eos|>", ID: 1, Special: true})
	data, err := json.Marshal(tok)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "tokenizer.json")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(data)
	profile, err := ValidateTokenizerProfile(path, hex.EncodeToString(sum[:]), 1, true)
	if err != nil {
		t.Fatal(err)
	}
	if profile.VocabularySize != 16_384 || !profile.ExpressiveByteCoverage || !profile.EncodeSpecialTokens {
		t.Fatalf("unexpected provisional profile: %+v", profile)
	}
	if _, err := ValidateTokenizerProfile(path, hex.EncodeToString(sum[:]), 1, false); err == nil {
		t.Fatal("special-token policy must be explicitly enabled")
	}
}

func TestForgeExportRequiresRetargetAndRejectsFrozenControl(t *testing.T) {
	_, err := BuildForgeExportArgs([]string{"review.json"}, "tok.json", "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98", "/Volumes/NVM/Tensor64-Private/working/x/export")
	if err == nil {
		t.Fatal("frozen control must not be selected as tokenizer of record")
	}
	args, err := BuildForgeExportArgs([]string{"review.json"}, "tok.json", "1111111111111111111111111111111111111111111111111111111111111111", "/Volumes/NVM/Tensor64-Private/working/x/export")
	if err != nil {
		t.Fatal(err)
	}
	if !hasArg(args, "--tokenizer") || !hasArg(args, "--tokenizer-sha256") {
		t.Fatalf("retargeted Forge export must pin tokenizer path and hash: %v", args)
	}
}

func TestConfigDefaultsAndRepairBound(t *testing.T) {
	c := DefaultConfig()
	if c.AuthorsPerFamily != 2 || c.CriticsPerFamily != 1 || c.MaxUnreviewedPerAuthor != 2 || c.MaxRepairRounds != 2 {
		t.Fatalf("unexpected default pacing: %+v", c)
	}
	if err := c.Validate(); err != nil {
		t.Fatal(err)
	}
	cur, err := NewCursor(RouteLunaSonnet, "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
	if err != nil {
		t.Fatal(err)
	}
	cur.ApprovalSHA256 = "old-approval"
	if err := BeginRepair(&cur); err != nil {
		t.Fatal(err)
	}
	if cur.RepairRounds != 1 || cur.ApprovalSHA256 != "" {
		t.Fatalf("repair must invalidate prior approval: %+v", cur)
	}
	if err := BeginRepair(&cur); err != nil {
		t.Fatal(err)
	}
	if err := BeginRepair(&cur); err == nil {
		t.Fatal("third repair must be rejected")
	}
}

func TestRepairCursorInvalidatesApprovalAndResumesRoundOnce(t *testing.T) {
	planSHA := "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
	cursor, err := NewCursor(RouteLunaSonnet, planSHA)
	if err != nil {
		t.Fatal(err)
	}
	cursor.CurrentUnit = "unit-a"
	cursor.Stage = "neutral"
	cursor.ApprovalSHA256 = "previous-review-hash"
	path := filepath.Join(t.TempDir(), "cursor.json")
	if err := SaveCursor(path, cursor); err != nil {
		t.Fatal(err)
	}
	opts := PipelineOptions{CursorPath: path}
	unit := Unit{UnitID: "unit-a", Route: RouteLunaSonnet}
	if err := beginCursorRepair(opts, unit, planSHA, "neutral", 0); err != nil {
		t.Fatal(err)
	}
	resumed, err := LoadCursor(path, RouteLunaSonnet, planSHA)
	if err != nil {
		t.Fatal(err)
	}
	if resumed.RepairRounds != 1 || resumed.ApprovalSHA256 != "" {
		t.Fatalf("repair must clear approval and advance once: %+v", resumed)
	}
	if err := beginCursorRepair(opts, unit, planSHA, "neutral", 0); err != nil {
		t.Fatal(err)
	}
	resumed, err = LoadCursor(path, RouteLunaSonnet, planSHA)
	if err != nil || resumed.RepairRounds != 1 || resumed.ApprovalSHA256 != "" {
		t.Fatalf("resuming a begun repair must not advance it twice: %+v, %v", resumed, err)
	}
	if repairCallDir("/private/unit/neutral", 0) == filepath.Join("/private/unit/neutral", "calls", "author-v0") {
		t.Fatal("first repair call must not reuse the original author receipt directory")
	}
}

func TestCursorRoundTripAndPacerStop(t *testing.T) {
	dir := t.TempDir()
	planSHA := "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
	c, err := NewCursor(RouteSonnetLuna, planSHA)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "cursor.json")
	if err := SaveCursor(path, c); err != nil {
		t.Fatal(err)
	}
	loaded, err := LoadCursor(path, RouteSonnetLuna, planSHA)
	if err != nil || loaded.Lane != RouteSonnetLuna {
		t.Fatalf("cursor resume failed: %+v, %v", loaded, err)
	}
	if _, err := LoadCursor(path, RouteLunaSonnet, planSHA); err == nil {
		t.Fatal("wrong lane must not resume cursor")
	}
	pacer := filepath.Join(dir, "pacer.json")
	state, _ := json.Marshal(PacerState{ShedLanes: []string{RouteSonnetLuna}})
	if err := os.WriteFile(pacer, state, 0o600); err != nil {
		t.Fatal(err)
	}
	if allowed, err := MayStartNext(pacer, RouteSonnetLuna); err != nil || allowed {
		t.Fatalf("shed lane should stop: %v, %v", allowed, err)
	}
	if allowed, err := MayStartNext(pacer, RouteLunaSonnet); err != nil || !allowed {
		t.Fatalf("other lane should continue: %v, %v", allowed, err)
	}
}

func TestBuildPlanRequiresNeutralAndUltraCellsAndIsDeterministic(t *testing.T) {
	dir := t.TempDir()
	registry := filepath.Join(dir, "registry.json")
	starter := filepath.Join(dir, "starter.jsonl")
	matrix := filepath.Join(dir, "matrix.json")
	write(t, registry, `{"families":[{"family_id":"f1","credit_state":"credited","rights_class":"RC1","source_ids":["s1"]}]}`)
	write(t, starter, `{"source_id":"s1","source_group":"g1","fact_cluster":"c1","topic":"t1","kind":"reference","title":"title","locator":"loc","role":"train","approved_for_training":true,"fixture_only":false,"text":"Bound source fact with enough text.","source_sha256":"922f6e250a341880c87d246d50847c8f141133effc6b942c963d624b32326ecc"}`)
	write(t, matrix, `{"cells":[{"topic":"t1","format":"grounded_dialogue","difficulty":2,"deficit_positions":100},{"topic":"t1","format":"persona_dialogue","difficulty":2,"deficit_positions":80}]}`)
	catalog, err := LoadCatalog(registry, starter, "")
	if err != nil {
		t.Fatal(err)
	}
	p1, err := BuildPlan(1, catalog, matrix, testRoute(t))
	if err != nil {
		t.Fatal(err)
	}
	p2, err := BuildPlan(1, catalog, matrix, testRoute(t))
	if err != nil {
		t.Fatal(err)
	}
	b1, _ := json.Marshal(p1)
	b2, _ := json.Marshal(p2)
	if string(b1) != string(b2) {
		t.Fatal("same inputs produced different plans")
	}
	if !p1.Ready || p1.Units[0].DraftCount != 8 || p1.Units[0].AuthorFamily == p1.Units[0].CriticFamily {
		t.Fatalf("invalid unit plan: %+v", p1)
	}
}

func write(t *testing.T, path, body string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
}

func hasArg(args []string, want string) bool {
	for _, got := range args {
		if got == want {
			return true
		}
	}
	return false
}

func testRoute(t *testing.T) RouteBinding {
	t.Helper()
	r, err := NewRouteBinding("codex/gpt-6-luna", "native-fleet/qwen@qwen3.8-27b-3090")
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func TestUnsuitableSourceScreen(t *testing.T) {
	for _, text := range []string{"Human Trafficking and exploitation", "SELF-HARM", "sexual abuse"} {
		if unsuitableSource.FindString(text) == "" {
			t.Fatalf("unsafe source not flagged: %q", text)
		}
	}
	if unsuitableSource.FindString("The console uses a cartridge.") != "" {
		t.Fatal("ordinary source flagged")
	}
}

func TestSafetyAuthorResponse(t *testing.T) {
	for _, response := range []string{`SKIP`, `{"records":[]}`, `{broken`} {
		if safetyAuthorResponse(response) == nil {
			t.Fatalf("unsafe response accepted: %s", response)
		}
	}
	if err := safetyAuthorResponse(`{"records":[{"candidate_id":"x"}]}`); err != nil {
		t.Fatal(err)
	}
}

func TestQuotaErrorClassification(t *testing.T) {
	for _, s := range []string{"HTTP 429", "Rate limit exceeded", "quota exhausted", "rate_limit_error"} {
		if !quotaError(errors.New(s)) {
			t.Fatalf("not classified: %s", s)
		}
	}
	if quotaError(errors.New("socket disconnected")) {
		t.Fatal("transport failure classified as quota")
	}
}

func TestModelOutputRejectionIsNarrow(t *testing.T) {
	for _, reason := range []string{"evidence target span not in answer", "review hash stale after repair or wrong content", "an arbitrary future validation rejection"} {
		err := errors.New(`existing forge.py command failed: exit status 2; stderr="ERROR: ` + reason + `\n"`)
		if !modelOutputRejection(wrapForgeModelRejection(err)) {
			t.Fatalf("model rejection not classified: %s", reason)
		}
		if modelOutputRejection(err) {
			t.Fatal("untagged infrastructure/other Forge phase classified")
		}
	}
	if modelOutputRejection(wrapForgeModelRejection(errors.New("existing forge.py command failed: exit status 1; stderr=traceback"))) || modelOutputRejection(wrapForgeModelRejection(errors.New("socket disconnected"))) {
		t.Fatal("operational failure classified as model rejection")
	}
}

func TestNullRootRecordRemainsForForgeValidation(t *testing.T) {
	p := filepath.Join(t.TempDir(), "response.json")
	if err := os.WriteFile(p, []byte(`{"records":[null]}`), 0600); err != nil {
		t.Fatal(err)
	}
	got, err := normalizeMissingQAParent(p)
	if err != nil || got != p {
		t.Fatalf("malformed response should reach Forge unchanged: %q %v", got, err)
	}
}
