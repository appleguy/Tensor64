package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCLIInspectUsesExplicitBindings(t *testing.T) {
	root := t.TempDir()
	base := filepath.Join(root, "experiments", "convention_curriculum_v1")
	contract := filepath.Join(base, "contract_v1")
	if err := os.MkdirAll(contract, 0700); err != nil {
		t.Fatal(err)
	}
	files := map[string]string{
		filepath.Join(contract, "SOURCE_FAMILY_REGISTRY_v1.json"): `{"families":[{"family_id":"f","credit_state":"credited","rights_class":"RC1","source_ids":["s"]}]}`,
		filepath.Join(base, "starter_sources.jsonl"):              `{"source_id":"s","source_group":"g","fact_cluster":"f","topic":"t","kind":"reference","role":"train","approved_for_training":true,"fixture_only":false,"text":"Bound source fact with enough text.","source_sha256":"922f6e250a341880c87d246d50847c8f141133effc6b942c963d624b32326ecc"}` + "\n",
		filepath.Join(contract, "DEFICIT_MATRIX_v1.json"):         `{"cells":[{"topic":"t","format":"grounded_dialogue","difficulty":2,"deficit_positions":10},{"topic":"t","format":"persona_dialogue","difficulty":2,"deficit_positions":10}]}`,
	}
	for path, body := range files {
		if err := os.WriteFile(path, []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
	}
	args := []string{"inspect", "--repo", root, "--source-panel=", "--units=1", "--author-model=codex/gpt-6-luna", "--critic-model=native-fleet/qwen@qwen3.8-27b-3090"}
	if err := run(args); err != nil {
		t.Fatal(err)
	}
	args[len(args)-1] = "--critic-model=codex/gpt-6-luna"
	if err := run(args); err == nil || !strings.Contains(err.Error(), "same-family") {
		t.Fatalf("self review: %v", err)
	}
	args[len(args)-1] = "--critic-model=sonnet"
	if err := run(args); err == nil || !strings.Contains(err.Error(), "policy-closed") {
		t.Fatalf("closed model: %v", err)
	}
	if err := run([]string{"run", "--author-model=codex/gpt-6-luna"}); err == nil || !strings.Contains(err.Error(), "overrides") {
		t.Fatalf("route override: %v", err)
	}
}
