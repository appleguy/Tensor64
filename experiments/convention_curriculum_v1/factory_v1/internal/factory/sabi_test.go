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
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func sabiRequest(t *testing.T) ModelRequest {
	t.Helper()
	req := localRequest(t, "author")
	binding, err := knownModel("local/w680-sabi-noema")
	if err != nil {
		t.Fatal(err)
	}
	req.Model, req.Route, req.Family = binding.Model, binding.Route, binding.Family
	req.AuthorFamily, req.AuthorModel = "qwen", binding.Model
	return req
}

func sabiReply(content, reason string) string {
	encoded, _ := json.Marshal(map[string]any{
		"choices": []any{map[string]any{
			"finish_reason": reason,
			"message":       map[string]any{"content": content, "reasoning_content": "PRIVATE THOUGHTS"},
		}},
		"usage": map[string]int{"prompt_tokens": 100, "completion_tokens": 200, "total_tokens": 300},
	})
	return string(encoded)
}

func TestSabiAuthorRouteAndReasoningIgnored(t *testing.T) {
	binding, err := NewRouteBinding("local/w680-sabi-noema", "local/glm-5.3-flash")
	if err != nil || binding.ID() != "local-sabi-author/glm-critic" || binding.ReviewClass() != "cross-family" {
		t.Fatalf("%+v %v", binding, err)
	}
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		var payload struct {
			Model     string `json:"model"`
			MaxTokens int    `json:"max_tokens"`
			Messages  []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
			Tools json.RawMessage `json:"tools"`
		}
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Error(err)
		}
		if payload.Model != "w680/sabi-noema-native" || payload.MaxTokens != sabiFirstMaxTokens || len(payload.Messages) != 1 || payload.Messages[0].Role != "user" || len(payload.Tools) != 0 {
			t.Errorf("unexpected request: %+v", payload)
		}
		fmt.Fprint(w, sabiReply(`{"records":[]}`, "stop"))
	}))
	defer server.Close()
	result, err := (LocalChatInvoker{SabiBase: server.URL + "/v1", PoolDir: t.TempDir()}).Invoke(t.Context(), sabiRequest(t))
	if err != nil {
		t.Fatal(err)
	}
	if result.Response != `{"records":[]}` || result.Model != "local/w680-sabi-noema" || result.Family != "qwen" || len(result.RequestSHA256) != 64 ||
		result.QueueNanos <= 0 || result.ServeNanos <= 0 || len(result.RequestSHA256s) != 1 || result.Usage.TotalTokens != 300 {
		t.Fatalf("invalid Sabi response/receipt: %+v", result)
	}
	if calls.Load() != 1 {
		t.Fatalf("requests=%d", calls.Load())
	}
}

func TestSabiReasoningOnlyLengthRetriesOnce(t *testing.T) {
	var calls atomic.Int32
	var limits []int
	var mu sync.Mutex
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body struct {
			MaxTokens int `json:"max_tokens"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
		}
		mu.Lock()
		limits = append(limits, body.MaxTokens)
		mu.Unlock()
		if calls.Add(1) == 1 {
			fmt.Fprint(w, sabiReply("", "length"))
		} else {
			fmt.Fprint(w, sabiReply(`{"records":[]}`, "stop"))
		}
	}))
	defer server.Close()
	res, err := (LocalChatInvoker{SabiBase: server.URL + "/v1", PoolDir: t.TempDir()}).Invoke(t.Context(), sabiRequest(t))
	if err != nil {
		t.Fatal(err)
	}
	if calls.Load() != 2 || len(limits) != 2 || limits[0] != sabiFirstMaxTokens || limits[1] != sabiRetryMaxTokens ||
		len(res.RequestSHA256s) != 2 || res.RequestSHA256s[0] == res.RequestSHA256s[1] || res.RequestSHA256 != res.RequestSHA256s[1] ||
		res.Response != `{"records":[]}` {
		t.Fatalf("unexpected length retry: %+v calls=%d limits=%v", res, calls.Load(), limits)
	}
}

func TestSabiSecondEmptyLengthHoldsAfterExactlyOneRetry(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		fmt.Fprint(w, sabiReply("", "length"))
	}))
	defer server.Close()
	_, err := (LocalChatInvoker{SabiBase: server.URL + "/v1", PoolDir: t.TempDir()}).Invoke(t.Context(), sabiRequest(t))
	var held *LocalRetryExhausted
	if !errors.As(err, &held) || calls.Load() != 2 || held.Endpoint != server.URL+"/v1/chat/completions" {
		t.Fatalf("must hold after one larger retry: %v calls=%d", err, calls.Load())
	}
}

func TestSabiSlotHelper(t *testing.T) {
	if os.Getenv("SABI_SLOT_HELPER") != "1" {
		return
	}
	inv := LocalChatInvoker{SabiBase: os.Getenv("SABI_FAKE_URL") + "/v1", PoolDir: os.Getenv("SABI_FAKE_POOL")}
	if _, err := inv.Invoke(context.Background(), sabiRequest(t)); err != nil {
		t.Fatal(err)
	}
}

func TestSabiSemaphoreAcrossWorkerProcesses(t *testing.T) {
	var active, maxSeen atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		n := active.Add(1)
		for {
			last := maxSeen.Load()
			if n <= last || maxSeen.CompareAndSwap(last, n) {
				break
			}
		}
		time.Sleep(160 * time.Millisecond)
		active.Add(-1)
		fmt.Fprint(w, sabiReply("ok", "stop"))
	}))
	defer server.Close()
	pool := filepath.Join(t.TempDir(), "shared")
	var wg sync.WaitGroup
	errs := make(chan error, 6)
	for i := 0; i < 6; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			c := exec.Command(os.Args[0], "-test.run=^TestSabiSlotHelper$", "-test.v")
			c.Env = append(os.Environ(), "SABI_SLOT_HELPER=1", "SABI_FAKE_POOL="+pool, "SABI_FAKE_URL="+server.URL)
			if out, err := c.CombinedOutput(); err != nil {
				errs <- fmt.Errorf("%v: %s", err, out)
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
	if maxSeen.Load() != 2 {
		t.Fatalf("cross-process Sabi concurrency=%d, expected exactly two", maxSeen.Load())
	}
}

func TestRouteTransitionRefusesMixedAuthorIntents(t *testing.T) {
	root := t.TempDir()
	binding, err := NewRouteBinding("local/w680-sabi-noema", "local/glm-5.3-flash")
	if err != nil {
		t.Fatal(err)
	}
	call := filepath.Join(root, "neutral", "calls", "author-v0")
	if err := os.MkdirAll(call, 0700); err != nil {
		t.Fatal(err)
	}
	write := func(model, route string) {
		t.Helper()
		b, _ := json.Marshal(CallReceipt{Model: model, Route: route, Role: "author"})
		if err := os.WriteFile(filepath.Join(call, "intent.json"), b, 0600); err != nil {
			t.Fatal(err)
		}
	}
	write("local/deepseek-v4.1-flash", "local/deepseek")
	allowed, err := unitHasSelectedRouteIntents(root, binding)
	if err != nil || allowed {
		t.Fatalf("DeepSeek state must not resume as Sabi: %v %v", allowed, err)
	}
	write("local/w680-sabi-noema", "local/w680-sabi")
	allowed, err = unitHasSelectedRouteIntents(root, binding)
	if err != nil || !allowed {
		t.Fatalf("Sabi must resume its own intent: %v %v", allowed, err)
	}
}
