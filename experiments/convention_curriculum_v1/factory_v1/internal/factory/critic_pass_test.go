package factory

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestCriticPassEligibilityAndDisposition(t *testing.T) {
	for outcome, want := range map[string]bool{"drafted_critic_deferred": true, "critic_accepted_unclean": true, "held": false, "": false} {
		if got := criticEligible(outcome); got != want {
			t.Fatalf("%s: %v", outcome, got)
		}
	}
	for verdict, want := range map[string]bool{"accept": true, "repair": false, "reject": false} {
		if got := criticAccepted(verdict); got != want {
			t.Fatalf("%s: %v", verdict, got)
		}
	}
}
func TestCriticPassLists(t *testing.T) {
	dir := t.TempDir()
	skip := filepath.Join(dir, "skip")
	sup := filepath.Join(dir, "sup")
	if err := os.WriteFile(skip, []byte("a\treason\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(sup, []byte("b\t/replacement/run\n"), 0600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("T64_QA_SKIP_FILE", skip)
	t.Setenv("T64_QA_SUPERSEDED_FILE", sup)
	if v, e := leadAuditSkip("a"); e != nil || v != "reason" {
		t.Fatal(v, e)
	}
	if v, e := leadAuditSuperseded("b", "/old/run"); e != nil || v == "" {
		t.Fatal(v, e)
	}
	if v, e := leadAuditSuperseded("b", "/replacement/run"); e != nil || v != "" {
		t.Fatal(v, e)
	}
}
func TestCriticPassResumeReceipt(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "qa-critic-reviewed.json")
	data := []byte(`{"review_bundle_sha256":"bound","reviews":[{"candidate_id":"a","verdict":"accept"},{"candidate_id":"b","verdict":"repair","defects":["context"]}]}`)
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	b, e := readReviewBundle(path)
	if e != nil {
		t.Fatal(e)
	}
	n, _, why := reviewDisposition(b)
	if n != 1 || len(why) != 1 {
		t.Fatal(n, why)
	}
}

func TestCriticPassNoThinkingRequest(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Template struct {
				Enable *bool `json:"enable_thinking"`
			} `json:"chat_template_kwargs"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		if body.Template.Enable == nil || *body.Template.Enable {
			t.Error("thinking was not disabled")
		}
		fmt.Fprint(w, serverJSON(`{"reviews":[]}`))
	}))
	defer server.Close()
	l := LocalChatInvoker{PoolDir: t.TempDir(), CriticBase: server.URL + "/v1", DisableThinking: true}
	result, err := l.Invoke(t.Context(), localRequest(t, "critic"))
	if err != nil || len(result.RequestSHA256) != 64 {
		t.Fatal(result, err)
	}
}

func TestCriticPassRejectRequiresReason(t *testing.T) {
	path := filepath.Join(t.TempDir(), "reply.json")
	if err := os.WriteFile(path, []byte(`{"reviews":[{"verdict":"repair","defects":[]}]}`), 0600); err != nil {
		t.Fatal(err)
	}
	if criticRejectionReasons(path) == nil {
		t.Fatal("missing reject reason accepted")
	}
}

func TestCriticPassRouteChoice(t *testing.T) {
	for _, tc := range []struct{ author, choice, critic string }{
		{"local/w680-sabi-noema", "deepseek-4090", "local/deepseek-v4.1-flash-maya-s-4090"},
		{"codex/gpt-6-luna", "deepseek-4090", "local/deepseek-v4.1-flash-maya-s-4090"},
		{"local/deepseek-v4.1-flash", "deepseek-4090", "local/glm-5.3-flash"},
		{"local/w680-sabi-noema", "glm", "local/glm-5.3-flash"},
	} {
		r, err := criticPassRoute(tc.author, tc.choice)
		if err != nil || r.Critic.Model != tc.critic || r.Author.Family == r.Critic.Family {
			t.Fatalf("%+v: %+v %v", tc, r, err)
		}
	}
	if _, err := criticPassRoute("local/w680-sabi-noema", "bad"); err == nil {
		t.Fatal("unknown critic accepted")
	}
	// Owner-approved same-family review stays labelled as same-family.
	r, err := criticPassRoute("local/w680-sabi-noema", "sabi")
	if err != nil || r.ID() != "local-sabi-author/sabi-critic-owner-approved" || r.ReviewClass() != "same-family" {
		t.Fatalf("sabi self-review: %+v %v", r, err)
	}
	if r, err := criticPassRoute("codex/gpt-6-luna", "sabi"); err != nil || r.Critic.Model != "local/w680-sabi-noema" || r.ReviewClass() != "cross-family" {
		t.Fatalf("luna/sabi calibration: %+v %v", r, err)
	}
	if _, err := NewRouteBinding("local/deepseek-v4.1-flash", "local/deepseek-v4.1-flash-maya-s-4090"); err == nil {
		t.Fatal("other same-family local review accepted")
	}
	l := LocalChatInvoker{SabiBase: "http://sabi.test/v1"}
	if ep, role, _, err := l.endpoint(ModelRequest{Model: "local/w680-sabi-noema", Role: "critic"}); err != nil || role != "critic-sabi" || ep != "http://sabi.test/v1/chat/completions" {
		t.Fatalf("sabi critic endpoint: %s %s %v", ep, role, err)
	}
}

func TestCriticPassRouterBusyWait(t *testing.T) {
	calls := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls++
		if calls == 1 {
			w.WriteHeader(429)
			fmt.Fprint(w, `{"src":"llama-swap","error":{"code":"concurrency_limit"}}`)
			return
		}
		fmt.Fprint(w, serverJSON(`{"reviews":[]}`))
	}))
	defer server.Close()
	l := LocalChatInvoker{PoolDir: t.TempDir(), AuthorBase: server.URL + "/v1", WaitOnRouterBusy: true, RetryDelay: time.Millisecond}
	r := localRequest(t, "critic")
	r.Model = "local/deepseek-v4.1-flash-maya-s-4090"
	r.Route = "local/deepseek-maya-s"
	r.Family = "deepseek"
	r.AuthorFamily = "qwen"
	r.AuthorModel = "local/w680-sabi-noema"
	_, err := l.Invoke(t.Context(), r)
	if err != nil || calls != 2 {
		t.Fatal(calls, err)
	}
}

func TestCriticPassDraftAuthor(t *testing.T) {
	path := filepath.Join(t.TempDir(), "drafts.json")
	if err := os.WriteFile(path, []byte(`{"candidates":[{"generator":"codex/gpt-6-luna"}]}`), 0600); err != nil {
		t.Fatal(err)
	}
	if model, err := criticDraftAuthor(path, "gpt"); err != nil || model != "codex/gpt-6-luna" {
		t.Fatal(model, err)
	}
	if _, err := criticDraftAuthor(path, "qwen"); err == nil {
		t.Fatal("accepted mislabeled author")
	}
}

func TestCriticPassCalibrationTokenLimit(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			MaxTokens int `json:"max_tokens"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		if body.MaxTokens != 16384 {
			t.Error(body.MaxTokens)
		}
		fmt.Fprint(w, serverJSON(`{"reviews":[]}`))
	}))
	defer server.Close()
	l := LocalChatInvoker{PoolDir: t.TempDir(), CriticBase: server.URL + "/v1", CriticMaxTokens: 16384}
	if _, err := l.Invoke(t.Context(), localRequest(t, "critic")); err != nil {
		t.Fatal(err)
	}
}

func TestUnwrapJSONFence(t *testing.T) {
	for in, want := range map[string]string{
		"```json\n{\"reviews\":[]}\n```": `{"reviews":[]}`,
		"```\n{}\n```\n":                 "{}",
		`{"reviews":[]}`:                 `{"reviews":[]}`,
		"```python\nx\n```":              "```python\nx\n```",
	} {
		if got := unwrapJSONFence(in); got != want {
			t.Errorf("%q -> %q, want %q", in, got, want)
		}
	}
}
