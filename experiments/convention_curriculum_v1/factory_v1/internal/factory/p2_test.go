package factory

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestP2BindingsAgainstManifestAndOriginalBytes(t *testing.T) {
	root := t.TempDir()
	text := strings.Repeat("source text ", 20)
	digest := shaText(text)
	doc := map[string]any{"doc_id": "d1", "role": "train", "split": "TRAIN", "source_family": "webdomain:example.com", "topic_class": "science_nature_stable_knowledge", "sha256": digest, "exclusion": nil, "rights": map[string]any{"status": "not_flagged_by_pinned_gate"}, "original_utf8": map[string]any{"offset": 0, "length": len(text)}}
	raw, _ := json.Marshal(doc)
	raw = append(raw, '\n')
	manifestSHA := shaText(string(raw))
	receipt := `{"status":"UNCLEAN","admission_verdict":"PASS","output_files":{"TRAIN.jsonl":{"sha256":"` + manifestSHA + `"}}}`
	for name, body := range map[string]string{"TRAIN.jsonl": string(raw), "TRAIN.utf8.bin": text, "receipt.json": receipt} {
		if err := os.WriteFile(filepath.Join(root, name), []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
	}
	p := p2Passage{P2Binding: P2Binding{DocID: "d1", SourceFamily: "webdomain:example.com", TopicClass: "science_nature_stable_knowledge", DocumentSHA256: digest, DocumentLength: int64(len(text)), ExcerptEnd: 30}, Role: "train", Excerpt: text[:30], ExcerptSHA: shaText(text[:30])}
	p.Rights.Status = "not_flagged_by_pinned_gate"
	s, err := p2Source(p)
	if err != nil {
		t.Fatal(err)
	}
	check := func(s Source) error { return verifyP2Sources([]Source{s}, root, shaText(receipt), manifestSHA) }
	if err := check(s); err != nil {
		t.Fatal(err)
	}
	for _, mutate := range []func(*Source){func(s *Source) { s.Text = "changed" }, func(s *Source) { s.Role = "selection" }, func(s *Source) { s.P2.DocumentOffset = 1 }, func(s *Source) { s.RightsClass = "forged" }} {
		bad := s
		b := *s.P2
		bad.P2 = &b
		mutate(&bad)
		if err := check(bad); err == nil {
			t.Fatalf("accepted altered source %+v", bad)
		}
	}
	if err := os.WriteFile(filepath.Join(root, "TRAIN.utf8.bin"), []byte(strings.Repeat("X", len(text))), 0600); err != nil {
		t.Fatal(err)
	}
	if err := check(s); err == nil {
		t.Fatal("accepted altered original bytes")
	}
}

func TestSameFamilyPilotRecordRemainsUnadmitted(t *testing.T) {
	route, err := NewRouteBinding("codex/gpt-6-luna", "codex/gpt-6.1-terra")
	if err != nil {
		t.Fatal(err)
	}
	plan := Plan{RouteBinding: route, Units: []Unit{{UnitID: "d1", Source: Source{SourceID: "d1", P2: &P2Binding{SourceFamily: "webdomain:example.com"}}}}}
	iso := &Isolation{FreshContext: true, DynamicToolsDisabled: true, WebSearchDisabled: true, Sandbox: "read-only"}
	run := PlanRunReport{UnitResults: []UnitResult{{UnitID: "d1", CallReceipts: []CallReceipt{
		{Role: "author", Model: route.Author.Model, Route: route.Author.Route, CriticFamilyClass: "same-family", Isolation: iso},
		{Role: "critic", Model: route.Critic.Model, Route: route.Critic.Route, CriticFamilyClass: "same-family", Isolation: iso},
	}}}}
	row := map[string]any{"source_ids": []any{"d1"}}
	if err := annotatePilotRecord(row, plan, run); err != nil {
		t.Fatal(err)
	}
	if row["critic_family"] != "same-family" || row["accepted_for_training"] != false {
		t.Fatalf("unsafe annotation: %+v", row)
	}
	run.UnitResults[0].CallReceipts[1].Isolation = nil
	if err := annotatePilotRecord(map[string]any{"source_ids": []any{"d1"}}, plan, run); err == nil {
		t.Fatal("missing isolation accepted")
	}
}
