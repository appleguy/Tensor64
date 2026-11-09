package factory

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func localRequest(t *testing.T, role string) ModelRequest {
	t.Helper()
	model := "local/deepseek-v4.1-flash"
	if role == "critic" {
		model = "local/glm-5.3-flash"
	}
	b, err := knownModel(model)
	if err != nil {
		t.Fatal(err)
	}
	return ModelRequest{Family: b.Family, Model: b.Model, Route: b.Route, Role: role,
		AuthorFamily: "deepseek", AuthorModel: "local/deepseek-v4.1-flash",
		Prompt: "Return JSON records", WorkingDirectory: "/tmp/local-fresh", SchemaPath: "/tmp/schema",
		ResponsePath: "/tmp/response", FreshContext: true, DynamicToolsDisabled: true,
		WebSearchDisabled: true, ReadOnlySandbox: true}
}
func serverJSON(content string) string {
	data, _ := json.Marshal(map[string]any{"choices": []any{
		map[string]any{"message": map[string]any{"content": content, "reasoning_content": "PRIVATE REASONING MUST NOT LEAK"}}},
		"usage": map[string]int{"prompt_tokens": 4, "completion_tokens": 9, "total_tokens": 13}})
	return string(data)
}

func TestLocalSuccessIgnoresReasoningAndRecordsIsolation(t *testing.T) {
	var count atomic.Int32
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		count.Add(1)
		if r.URL.Path != "/v1/chat/completions" || r.Method != "POST" {
			t.Errorf("method/path: %s %s", r.Method, r.URL)
			return
		}
		var body struct {
			Model     string                           `json:"model"`
			Messages  []struct{ Role, Content string } `json:"messages"`
			Tools     json.RawMessage                  `json:"tools"`
			MaxTokens int                              `json:"max_tokens"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			return
		}
		if len(body.Messages) != 1 || body.Messages[0].Role != "user" || body.Messages[0].Content != "Return JSON records" || len(body.Tools) != 0 || body.MaxTokens != 4096 {
			t.Errorf("unexpected chat payload %+v", body)
		}
		want := "deepseek"
		if r.Header.Get("X-Role") == "critic" {
			want = "glm-5.3-flash"
		}
		_ = want
		fmt.Fprint(w, serverJSON(`{"records":[]}`))
	}))
	defer s.Close()
	for _, role := range []string{"author", "critic"} {
		l := LocalChatInvoker{PoolDir: t.TempDir(), AuthorBase: s.URL + "/v1", CriticBase: s.URL + "/v1", RetryDelay: time.Millisecond}
		result, err := l.Invoke(t.Context(), localRequest(t, role))
		if err != nil {
			t.Fatal(err)
		}
		if result.Response != `{"records":[]}` || strings.Contains(result.Response, "PRIVATE") {
			t.Fatalf("reasoning leaked: %q", result.Response)
		}
		if result.Endpoint != s.URL+"/v1/chat/completions" || len(result.RequestSHA256) != 64 ||
			!result.Isolation.ProviderBuiltinsDisabled || result.Isolation.Endpoint != result.Endpoint ||
			result.Isolation.RequestSHA256 != result.RequestSHA256 || result.Usage.TotalTokens != 13 {
			t.Fatalf("invalid receipt %+v", result)
		}
	}
	if count.Load() != 2 {
		t.Fatal(count.Load())
	}
}

func TestLocal5xxDoesNotReplay(t *testing.T) {
	var calls atomic.Int32
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if calls.Add(1) < 3 {
			w.WriteHeader(503)
			fmt.Fprint(w, "busy")
			return
		}
		fmt.Fprint(w, serverJSON("ok"))
	}))
	defer s.Close()
	l := LocalChatInvoker{PoolDir: t.TempDir(), AuthorBase: s.URL + "/v1", RetryDelay: time.Millisecond}
	r, err := l.Invoke(t.Context(), localRequest(t, "author"))
	if err == nil || calls.Load() != 1 {
		t.Fatalf("%+v %v calls=%d", r, err, calls.Load())
	}
}

func TestLocal5xxRemainsUnknown(t *testing.T) {
	var calls atomic.Int32
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		w.WriteHeader(502)
		fmt.Fprint(w, "bad gateway")
	}))
	defer s.Close()
	l := LocalChatInvoker{PoolDir: t.TempDir(), AuthorBase: s.URL + "/v1", RetryDelay: time.Millisecond}
	_, err := l.Invoke(t.Context(), localRequest(t, "author"))
	var held *LocalRetryExhausted
	if err == nil || errors.As(err, &held) || calls.Load() != 1 {
		t.Fatalf("%v attempts=%d", err, calls.Load())
	}
}

func TestLocalConnectionRefusedExhaustion(t *testing.T) {
	l := LocalChatInvoker{PoolDir: t.TempDir(), AuthorBase: "http://127.0.0.1:1/v1", RetryDelay: time.Millisecond}
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	_, err := l.Invoke(ctx, localRequest(t, "author"))
	var held *LocalRetryExhausted
	if !errors.As(err, &held) || !strings.Contains(err.Error(), "connection refused") {
		t.Fatalf("%v", err)
	}
}

func TestLocalSlotHelper(t *testing.T) {
	if os.Getenv("LOCAL_CHAT_HELPER") != "1" {
		return
	}
	role := os.Getenv("LOCAL_CHAT_ROLE")
	route := localRequest(t, role)
	l := LocalChatInvoker{PoolDir: os.Getenv("LOCAL_CHAT_POOL"), AuthorBase: os.Getenv("LOCAL_CHAT_URL") + "/v1", CriticBase: os.Getenv("LOCAL_CHAT_URL") + "/v1", RetryDelay: time.Millisecond}
	if _, err := l.Invoke(t.Context(), route); err != nil {
		t.Fatal(err)
	}
}

func TestCrossProcessLocalSemaphore(t *testing.T) {
	for _, tt := range []struct {
		role  string
		limit int
	}{{"author", 2}, {"critic", 1}} {
		t.Run(tt.role, func(t *testing.T) {
			var active, maxSeen atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				v := active.Add(1)
				for {
					old := maxSeen.Load()
					if v <= old || maxSeen.CompareAndSwap(old, v) {
						break
					}
				}
				time.Sleep(90 * time.Millisecond)
				active.Add(-1)
				fmt.Fprint(w, serverJSON("ok"))
			}))
			defer server.Close()
			pool := filepath.Join(t.TempDir(), "shared")
			var wg sync.WaitGroup
			errs := make(chan error, 6)
			for i := 0; i < 6; i++ {
				wg.Add(1)
				go func() {
					defer wg.Done()
					c := exec.Command(os.Args[0], "-test.run=^TestLocalSlotHelper$", "-test.v")
					c.Env = append(os.Environ(), "LOCAL_CHAT_HELPER=1", "LOCAL_CHAT_POOL="+pool,
						"LOCAL_CHAT_ROLE="+tt.role, "LOCAL_CHAT_URL="+server.URL)
					out, err := c.CombinedOutput()
					if err != nil {
						errs <- fmt.Errorf("%v: %s", err, out)
					}
				}()
			}
			wg.Wait()
			close(errs)
			for err := range errs {
				t.Error(err)
			}
			if seen := int(maxSeen.Load()); seen < 1 || seen > tt.limit {
				t.Fatalf("cross-process max concurrency=%d limit=%d", seen, tt.limit)
			}
			if tt.limit == 2 && maxSeen.Load() < 2 {
				t.Log("FIFO pool was correct but did not overlap two requests")
			}
		})
	}
}

func TestLocalHeldMarkerBindsOriginalIntent(t *testing.T) {
	dir := t.TempDir()
	intent := CallReceipt{Schema: "t64-model-call-intent-v1", Model: "local/deepseek-v4.1-flash", Route: "local/deepseek"}
	raw, _ := json.MarshalIndent(intent, "", "  ")
	raw = append(raw, '\n')
	if err := os.WriteFile(filepath.Join(dir, "intent.json"), raw, 0600); err != nil {
		t.Fatal(err)
	}
	marker := map[string]string{"schema": "t64-local-retry-held-v1", "model": intent.Model,
		"route": intent.Route, "intent_sha256": shaText(string(raw)), "endpoint": "http://127.0.0.1:19359/v1/chat/completions",
		"request_sha256": strings.Repeat("a", 64)}
	b, _ := json.Marshal(marker)
	if err := os.WriteFile(filepath.Join(dir, "local-held.json"), b, 0600); err != nil {
		t.Fatal(err)
	}
	held, err := knownLocalHeld(dir)
	if err != nil || !held {
		t.Fatal(held, err)
	}
	marker["intent_sha256"] = strconv.Itoa(1)
	b, _ = json.Marshal(marker)
	_ = os.WriteFile(filepath.Join(dir, "local-held.json"), b, 0600)
	if _, err = knownLocalHeld(dir); err == nil {
		t.Fatal("unbound local marker accepted")
	}
}

func TestCodexLinearPacingClassification(t *testing.T) {
	for _, tt := range []struct {
		text string
		want bool
	}{
		{"Codex quota reserve refused: routeq: quota REFUSED run=nar-x: linear allowance exceeded", true},
		{"linear allowance exceeded", true},
		{"routeq: quota REFUSED", true},
		{"HTTP 429 actual rate limit", false},
		{"quota exhausted hard cap", false},
		{"connection refused", false},
	} {
		if got := codexLinearPacing(errors.New(tt.text)); got != tt.want {
			t.Errorf("%q: got %v want %v", tt.text, got, tt.want)
		}
	}
}

func TestLocalHTTPQuotaWordsNeverSetCodexGlobalStop(t *testing.T) {
	for _, errorText := range []string{"HTTP 503: quota temporarily unavailable", "HTTP 429: quota hard limit", "routeq: quota REFUSED"} {
		if shouldSetGlobalStop(LocalChatInvoker{}, errors.New(errorText)) {
			t.Errorf("local error %q must not trigger shared Codex stop", errorText)
		}
	}
	if !shouldSetGlobalStop(StandaloneNAR{}, errors.New("quota hard limit")) {
		t.Fatal("real Codex hard quota must still stop")
	}
	if shouldSetGlobalStop(StandaloneNAR{}, errors.New("quota REFUSED: linear allowance exceeded")) {
		t.Fatal("routeq pacing refusal must not set global stop")
	}
}

func TestLocalDroppedConnectionDoesNotReplay(t *testing.T) {
	var calls atomic.Int32
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if calls.Add(1) == 1 {
			conn, _, err := w.(http.Hijacker).Hijack()
			if err == nil {
				conn.Close() // client sees EOF, as from a dropped tunnel
			}
			return
		}
		fmt.Fprint(w, serverJSON("ok"))
	}))
	defer s.Close()
	l := LocalChatInvoker{PoolDir: t.TempDir(), AuthorBase: s.URL + "/v1", RetryDelay: time.Millisecond}
	r, err := l.Invoke(t.Context(), localRequest(t, "author"))
	if err == nil || calls.Load() != 1 {
		t.Fatalf("%+v %v calls=%d", r, err, calls.Load())
	}
}

func TestMayaCriticBindingAndWire(t *testing.T) {
	route, err := NewRouteBinding("local/w680-sabi-noema", "local/deepseek-v4.1-flash-maya-s-4090")
	if err != nil || route.ReviewClass() != "cross-family" {
		t.Fatalf("route %+v: %v", route, err)
	}
	if _, err := NewRouteBinding("local/deepseek-v4.1-flash", "local/deepseek-v4.1-flash-maya-s-4090"); err == nil {
		t.Fatal("same-family review allowed")
	}
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			Model string `json:"model"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		if body.Model != "deepseek-v4.1-flash-maya-s-4090" {
			t.Errorf("model = %s", body.Model)
		}
		fmt.Fprint(w, serverJSON("ok"))
	}))
	defer s.Close()
	req := localRequest(t, "critic")
	req.Model, req.Route, req.Family = route.Critic.Model, route.Critic.Route, route.Critic.Family
	req.AuthorModel, req.AuthorFamily = route.Author.Model, route.Author.Family
	l := LocalChatInvoker{PoolDir: t.TempDir(), AuthorBase: s.URL + "/v1"}
	_, pool, slots, err := l.endpoint(req)
	if err != nil || pool != "critic-maya-s" || slots != 1 {
		t.Fatalf("pool=%s slots=%d err=%v", pool, slots, err)
	}
	if _, err := l.Invoke(t.Context(), req); err != nil {
		t.Fatal(err)
	}
}

func TestReviewerPoolSelectsFreeReviewer(t *testing.T) {
	pool := t.TempDir()
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	first, releaseFirst, err := acquireReviewer(ctx, pool, "")
	if err != nil || first != "critic" {
		t.Fatalf("first %q %v", first, err)
	}
	second, releaseSecond, err := acquireReviewer(ctx, pool, "")
	if err != nil || second != "critic-maya-s" {
		t.Fatalf("second %q %v", second, err)
	}
	releaseFirst()
	third, releaseThird, err := acquireReviewer(ctx, pool, "")
	if err != nil || third != "critic" {
		t.Fatalf("third %q %v", third, err)
	}
	releaseSecond()
	releaseThird()
}
