package factory

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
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

func TestModelArgsEnforceCrossFamilyAndFreshContexts(t *testing.T) {
	_, _, err := BuildModelArgs(ModelRequest{Family: "luna", Role: "critic", AuthorFamily: "luna", Prompt: "p", WorkingDirectory: "/tmp/x", SchemaPath: "/tmp/s", ResponsePath: "/Volumes/NVM/Tensor64-Private/working/x/r.json"})
	if err == nil {
		t.Fatal("same-family critic pairing must fail")
	}
	args, binary, err := BuildModelArgs(ModelRequest{Family: "luna", Role: "critic", AuthorFamily: "sonnet", Prompt: "p", WorkingDirectory: "/tmp/x", SchemaPath: "/tmp/s", ResponsePath: "/Volumes/NVM/Tensor64-Private/working/x/r.json"})
	if err != nil {
		t.Fatal(err)
	}
	if binary != "codex" || !hasArg(args, "--ephemeral") || !hasArg(args, "--sandbox") {
		t.Fatalf("Codex must use a fresh read-only context: %v", args)
	}
	args, binary, err = BuildModelArgs(ModelRequest{Family: "sonnet", Role: "critic", AuthorFamily: "luna", Prompt: "p", WorkingDirectory: "/tmp/x", ResponsePath: "/Volumes/NVM/Tensor64-Private/working/x/r.json"})
	if err != nil {
		t.Fatal(err)
	}
	if binary != "claude" || !hasArg(args, "--no-session-persistence") || !hasArg(args, "--tools") {
		t.Fatalf("Claude must use a fresh no-tools context: %v", args)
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
