package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// chunk is one streaming NDJSON line in b12086 format ("data: " prefix).
func chunk(token int, stop bool) string {
	b, _ := json.Marshal(map[string]any{
		"content": "x",
		"tokens":  []int{token},
		"stop":    stop,
	})
	return "data: " + string(b) + "\n"
}

func finalChunk(stopType string, promptN, cacheN int) string {
	b, _ := json.Marshal(map[string]any{
		"content":       "x",
		"tokens":        []int{999},
		"stop":          true,
		"stop_type":     stopType,
		"tokens_cached": cacheN,
		"timings":       map[string]any{"prompt_n": promptN, "cache_n": cacheN, "prompt_ms": 12.5, "predicted_n": 10},
	})
	return "data: " + string(b) + "\n"
}

// TestRunStreamAbort verifies token counting and mid-generation abort:
// the client stops after stopAfter tokens without seeing a stop chunk, and
// the server-side stream is torn down (connection close aborts the slot).
func TestRunStreamAbort(t *testing.T) {
	var serverChunks int
	mux := http.NewServeMux()
	mux.HandleFunc("/completion", func(w http.ResponseWriter, r *http.Request) {
		var req CompletionRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Fatalf("bad request: %v", err)
		}
		if !req.Stream {
			t.Fatalf("expected stream=true")
		}
		w.Header().Set("Content-Type", "application/x-ndjson")
		fl, _ := w.(http.Flusher)
		for i := 0; i < 100; i++ {
			fmt.Fprint(w, chunk(i, false))
			fl.Flush()
			serverChunks++
			select {
			case <-r.Context().Done():
				return
			case <-time.After(2 * time.Millisecond):
			}
		}
		fmt.Fprint(w, finalChunk("eos", 500, 0))
		fl.Flush()
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()
	s := NewServer(srv.URL)
	generated, final, err := s.RunStream(context.Background(), CompletionRequest{Model: "qwen", Prompt: "p", IDSlot: 1}, 8)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if final != nil {
		t.Fatalf("expected abort (nil final), got %+v", final)
	}
	if generated != 8 {
		t.Fatalf("generated = %d, want 8", generated)
	}
	if serverChunks >= 100 {
		t.Fatalf("server stream not torn down: %d chunks written", serverChunks)
	}
}

// TestRunStreamToStop verifies a natural stop returns the final chunk with
// timings parsed.
func TestRunStreamToStop(t *testing.T) {
	mux := http.NewServeMux()
	mux.HandleFunc("/completion", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/x-ndjson")
		fmt.Fprint(w, chunk(1, false))
		fmt.Fprint(w, chunk(2, false))
		fmt.Fprint(w, finalChunk("max", 1234, 900))
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()
	s := NewServer(srv.URL)
	generated, final, err := s.RunStream(context.Background(), CompletionRequest{Model: "qwen", Prompt: "p"}, 0)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if generated != 3 {
		t.Fatalf("generated = %d, want 3", generated)
	}
	if final == nil || final.StopType != "max" {
		t.Fatalf("bad final: %+v", final)
	}
	if final.ProcessedTokens() != 1234 || final.CachedTokens() != 900 {
		t.Fatalf("timings not parsed: %+v", final.Timings)
	}
}

// TestRunOnceNonStream verifies the non-streaming path parses timings and
// processed/cached totals.
func TestRunOnceNonStream(t *testing.T) {
	mux := http.NewServeMux()
	mux.HandleFunc("/completion", func(w http.ResponseWriter, r *http.Request) {
		var req CompletionRequest
		json.NewDecoder(r.Body).Decode(&req)
		if req.Stream {
			t.Fatalf("expected stream=false")
		}
		json.NewEncoder(w).Encode(map[string]any{
			"content":   "ok",
			"stop":      true,
			"stop_type": "eos",
			"timings":   map[string]any{"prompt_n": 17, "cache_n": 3000, "prompt_ms": 5, "predicted_n": 1},
		})
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()
	s := NewServer(srv.URL)
	res, err := s.RunOnce(context.Background(), CompletionRequest{Model: "qwen", Prompt: "p", IDSlot: 1, MaxTokens: 1})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if res.ProcessedTokens() != 17 || res.CachedTokens() != 3000 {
		t.Fatalf("bad token math: %+v", res)
	}
	if res.TotalPromptTokens() != 3017 {
		t.Fatalf("total = %d, want 3017", res.TotalPromptTokens())
	}
}

// TestSlotActionURL verifies the save/restore URL shape and query escaping.
func TestSlotActionURL(t *testing.T) {
	var gotPath, gotQuery, gotCT, gotBody string
	mux := http.NewServeMux()
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		gotPath = r.URL.Path
		gotQuery = r.URL.RawQuery
		gotCT = r.Header.Get("Content-Type")
		b, _ := io.ReadAll(r.Body)
		gotBody = string(b)
		w.WriteHeader(200)
		fmt.Fprint(w, `{"ok":true}`)
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()
	s := NewServer(srv.URL + "/") // trailing slash must be trimmed
	status, body, err := s.SlotAction(1, "save", "sess one.bin")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if status != 200 || !strings.Contains(body, "ok") {
		t.Fatalf("bad response %d %s", status, body)
	}
	if gotPath != "/slots/1" {
		t.Fatalf("path = %q, want /slots/1", gotPath)
	}
	wantQuery := "action=save"
	if gotQuery != wantQuery {
		t.Fatalf("query = %q, want %q", gotQuery, wantQuery)
	}
	wantBody := `{"filename":"sess one.bin"}`
	if gotBody != wantBody {
		t.Fatalf("body = %q, want %q (endpoint reads filename from the body)", gotBody, wantBody)
	}
	if gotCT != "application/json" {
		t.Fatalf("content-type = %q, want application/json", gotCT)
	}
}

// TestPassMath covers both acceptance thresholds and their degenerate inputs.
func TestPassMath(t *testing.T) {
	if !PauseResumePass(100, 102400) {
		t.Fatalf("100 < 5%% of 102400 must pass")
	}
	if PauseResumePass(5120, 102400) {
		t.Fatalf("5120 == 5%% of 102400 must not pass (strict)")
	}
	if PauseResumePass(1, 0) {
		t.Fatalf("zero ctx must not pass")
	}
	if !SaveRestorePass(9, 100) {
		t.Fatalf("9 < 10%% of 100 must pass")
	}
	if SaveRestorePass(10, 100) {
		t.Fatalf("10 == 10%% of 100 must not pass (strict)")
	}
	if SaveRestorePass(1, 0) {
		t.Fatalf("zero prompt must not pass")
	}
}

// TestBuildPromptDeterminism is the core invariant: identical inputs yield
// identical bytes so a resume/restore request hits the fill request's KV
// prefix.
func TestBuildPromptDeterminism(t *testing.T) {
	a := BuildPrompt("pause3090", 3000)
	b := BuildPrompt("pause3090", 3000)
	if a != b {
		t.Fatalf("BuildPrompt is not deterministic")
	}
	if c := BuildPrompt("other", 3000); c == a {
		t.Fatalf("different labels must differ")
	}
	if !strings.Contains(a, "SCO675KVPROBE-pause3090") {
		t.Fatalf("marker missing from prompt")
	}
	// 16 tokens per sentence approx: 3000 target => 187 sentences.
	wantReps := 3000 / 16
	gotReps := strings.Count(a, fillerSentence)
	if gotReps != wantReps {
		t.Fatalf("reps = %d, want %d", gotReps, wantReps)
	}
	if got := LongTaskPrompt(a); !strings.Contains(got, "5000 words") {
		t.Fatalf("long task suffix missing")
	}
}

// TestStateRoundTrip verifies the session->slot record file survives
// load/upsert/save/reload.
func TestStateRoundTrip(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "state.json")
	st, err := LoadState(p) // missing file => empty state, no error
	if err != nil {
		t.Fatalf("load missing: %v", err)
	}
	rec := SessionRecord{Session: "ses_123", Model: "qwen-pool/qwen", Card: "3090", Slot: 1, Interrupted: time.Now().UTC(), Note: "n"}
	st.Upsert(rec)
	if err := st.Save(p); err != nil {
		t.Fatalf("save: %v", err)
	}
	if _, err := os.Stat(p); err != nil {
		t.Fatalf("state file missing: %v", err)
	}
	st2, err := LoadState(p)
	if err != nil {
		t.Fatalf("reload: %v", err)
	}
	got, ok := st2.Records["ses_123"]
	if !ok {
		t.Fatalf("record lost on reload")
	}
	if got.Model != rec.Model || got.Card != rec.Card || got.Slot != rec.Slot {
		t.Fatalf("record mismatch: %+v", got)
	}
	// upsert overwrites
	got.Note = "n2"
	st2.Upsert(got)
	if err := st2.Save(p); err != nil {
		t.Fatalf("resave: %v", err)
	}
	st3, _ := LoadState(p)
	if st3.Records["ses_123"].Note != "n2" {
		t.Fatalf("upsert did not overwrite")
	}
}

// TestModelString extracts the model string from a raw session object.
func TestModelString(t *testing.T) {
	raw := []byte(`{"model":{"providerID":"qwen-pool","modelID":"qwen"}}`)
	if got := ModelString(raw); got != "qwen-pool/qwen" {
		t.Fatalf("got %q", got)
	}
	if got := ModelString([]byte(`{"other":1}`)); got != "" {
		t.Fatalf("expected empty for absent model, got %q", got)
	}
	if got := ModelString([]byte(`not json`)); got != "" {
		t.Fatalf("expected empty for bad json, got %q", got)
	}
	if got := ModelString([]byte(`{"model":{"providerID":"native-fleet","id":"wrx80/qwen3.8-27b-3090"}}`)); got != "native-fleet/wrx80/qwen3.8-27b-3090" {
		t.Fatalf("id-field model: got %q", got)
	}
}

// TestModelFromMessages finds the serving model on the newest message that
// carries one.
func TestModelFromMessages(t *testing.T) {
	raw := []byte(`{"data":[{"id":"m1","type":"user"},{"id":"m2","type":"assistant","model":{"providerID":"native-fleet","id":"wrx80/qwen3.8-27b-3090"}}]}`)
	if got := ModelFromMessages(raw); got != "native-fleet/wrx80/qwen3.8-27b-3090" {
		t.Fatalf("got %q", got)
	}
	if got := ModelFromMessages([]byte(`{"data":[]}`)); got != "" {
		t.Fatalf("expected empty, got %q", got)
	}
	if got := ModelFromMessages([]byte(`nope`)); got != "" {
		t.Fatalf("expected empty for bad json, got %q", got)
	}
}
