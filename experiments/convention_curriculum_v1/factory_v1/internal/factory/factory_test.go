package factory

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestRoutesAlternateAndNeverSelfCritique(t *testing.T) {
	for i := 0; i < 40; i++ {
		route, author, critic, err := RouteFor(i)
		if err != nil {
			t.Fatal(err)
		}
		if author == critic {
			t.Fatalf("self-critique route at %d", i)
		}
		if i%2 == 0 && route != RouteLunaSonnet || i%2 == 1 && route != RouteSonnetLuna {
			t.Fatalf("route did not alternate at %d: %s", i, route)
		}
	}
}

func TestModelRequestEnforcesCrossFamilyWithoutDirectRunner(t *testing.T) {
	err := ValidateModelRequest(ModelRequest{Family: "luna", Role: "critic", AuthorFamily: "luna", Prompt: "p", WorkingDirectory: "/tmp/x", SchemaPath: "/tmp/s", ResponsePath: "/Volumes/NVM/Tensor64-Private/working/x/r.json"})
	if err == nil {
		t.Fatal("same-family critic pairing must fail")
	}
	if err := ValidateModelRequest(ModelRequest{Family: "luna", Role: "critic", AuthorFamily: "sonnet", Prompt: "p", WorkingDirectory: "/tmp/x", SchemaPath: "/tmp/s", ResponsePath: "/Volumes/NVM/Tensor64-Private/working/x/r.json", FreshContext: true, ToolsDisabled: true}); err != nil {
		t.Fatal(err)
	}
	if err := ValidateModelRequest(ModelRequest{Family: "luna", Role: "critic", AuthorFamily: "sonnet", Prompt: "p", WorkingDirectory: "/tmp/x", SchemaPath: "/tmp/s", ResponsePath: "/Volumes/NVM/Tensor64-Private/working/x/r.json", FreshContext: true}); err == nil {
		t.Fatal("model request must disable tools")
	}
}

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
	p1, err := BuildPlan(1, catalog, matrix)
	if err != nil {
		t.Fatal(err)
	}
	p2, err := BuildPlan(1, catalog, matrix)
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
