package factory

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type noCalls struct{ t *testing.T }

func (n noCalls) Invoke(_ context.Context, _ ModelRequest) (ModelResult, error) {
	n.t.Fatal("unexpected model call")
	return ModelResult{}, nil
}

func TestPlanAndRunRoutePreflight(t *testing.T) {
	dir := t.TempDir()
	matrix := filepath.Join(dir, "matrix.json")
	write(t, matrix, `{"cells":[{"topic":"t","format":"grounded_dialogue","difficulty":2,"deficit_positions":10},{"topic":"t","format":"persona_dialogue","difficulty":2,"deficit_positions":10}]}`)
	cat := Catalog{Sources: []Source{{SourceID: "s", FactCluster: "f", Topic: "t"}}}
	route := testRoute(t)
	p, err := BuildPlan(1, cat, matrix, route)
	if err != nil {
		t.Fatal(err)
	}
	if p.Schema != "t64-factory-plan-v2" || p.Units[0].Route != "gpt-qwen" || p.RouteBinding != route {
		t.Fatalf("bad route: %+v", p)
	}
	path := filepath.Join(dir, "plan.json")
	save := func(p Plan) {
		t.Helper()
		b, _ := json.Marshal(p)
		if err := os.WriteFile(path, b, 0600); err != nil {
			t.Fatal(err)
		}
	}
	save(p)
	opts := PipelineOptions{Config: DefaultConfig()}
	_, err = RunPlan(t.Context(), opts, path, false)
	if err == nil || !strings.Contains(err.Error(), "ModelInvoker") {
		t.Fatalf("missing invoker: %v", err)
	}
	opts.Invoker = noCalls{t}
	_, err = RunPlan(t.Context(), opts, path, false)
	if err == nil || !strings.Contains(err.Error(), "P2 TRAIN") {
		t.Fatalf("source admission: %v", err)
	}
	bad := p
	bad.Units = append([]Unit(nil), p.Units...)
	bad.Units[0].CriticFamily = "gpt"
	save(bad)
	_, err = RunPlan(t.Context(), opts, path, false)
	if err == nil || !strings.Contains(err.Error(), "stale") {
		t.Fatalf("stale unit: %v", err)
	}
	bad = p
	bad.RouteBinding.Critic.Family = "gpt"
	save(bad)
	_, err = RunPlan(t.Context(), opts, path, false)
	if err == nil || !strings.Contains(err.Error(), "binding") {
		t.Fatalf("stale model binding: %v", err)
	}
	bad = p
	bad.Schema = "t64-factory-plan-v1"
	save(bad)
	_, err = RunPlan(t.Context(), opts, path, false)
	if err == nil || !strings.Contains(err.Error(), "legacy") {
		t.Fatalf("legacy plan: %v", err)
	}
	for _, pair := range [][2]string{{"codex/gpt-6-luna", "codex/gpt-6-luna"}, {"codex/gpt-6-luna", "sonnet"}, {"codex/gpt-6-luna", "unknown"}} {
		if _, err := NewRouteBinding(pair[0], pair[1]); err == nil {
			t.Fatalf("invalid pair accepted: %v", pair)
		}
	}
	sha1 := strings.Repeat("a", 64)
	sha2 := strings.Repeat("b", 64)
	c, err := NewCursor(p.Units[0].Route, sha1)
	if err != nil {
		t.Fatal(err)
	}
	cursor := filepath.Join(dir, "cursor.json")
	if err = SaveCursor(cursor, c); err != nil {
		t.Fatal(err)
	}
	if _, err = LoadCursor(cursor, p.Units[0].Route, sha2); err == nil {
		t.Fatal("cursor accepted different plan hash")
	}
}

func TestRequestRequiresCatalogAndProviderControls(t *testing.T) {
	req := ModelRequest{Model: "native-fleet/qwen@qwen3.8-27b-3090", Route: "native-fleet/qwen", Family: "qwen", AuthorFamily: "gpt", Role: "critic", Prompt: "x", WorkingDirectory: "/tmp/x", SchemaPath: "/tmp/s", ResponsePath: "/tmp/r", FreshContext: true, DynamicToolsDisabled: true, WebSearchDisabled: true, ReadOnlySandbox: true}
	if err := ValidateModelRequest(req); err != nil {
		t.Fatal(err)
	}
	for _, mutate := range []func(*ModelRequest){func(r *ModelRequest) { r.DynamicToolsDisabled = false }, func(r *ModelRequest) { r.FreshContext = false }, func(r *ModelRequest) { r.AuthorFamily = "qwen" }, func(r *ModelRequest) { r.Model = "sonnet" }, func(r *ModelRequest) { r.Family = "gpt" }} {
		bad := req
		mutate(&bad)
		if err := ValidateModelRequest(bad); err == nil {
			t.Fatalf("accepted invalid request: %+v", bad)
		}
	}
}

func TestFallbackIsExplicitAndLabelled(t *testing.T) {
	route, err := NewRouteBinding("codex/gpt-6-luna", "codex/gpt-6.1-terra")
	if err != nil || route.ReviewClass() != "same-family" || route.ID() != "luna-terra" {
		t.Fatalf("fallback: %+v %v", route, err)
	}
	if _, err := NewRouteBinding("codex/gpt-6.1-terra", "codex/gpt-6-luna"); err == nil {
		t.Fatal("unexpected same-family pairing")
	}
	req := ModelRequest{Model: route.Critic.Model, Route: route.Critic.Route, Family: "gpt", AuthorFamily: "gpt", AuthorModel: route.Author.Model, Role: "critic", Prompt: "p", WorkingDirectory: "/tmp/x", SchemaPath: "/tmp/s", ResponsePath: "/tmp/r", FreshContext: true, DynamicToolsDisabled: true, WebSearchDisabled: true, ReadOnlySandbox: true}
	if err := ValidateModelRequest(req); err != nil {
		t.Fatal(err)
	}
	req.Model = "codex/gpt-6-luna"
	if err := ValidateModelRequest(req); err == nil {
		t.Fatal("same-model critique accepted")
	}
}
