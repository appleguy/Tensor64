package main

import (
	"bytes"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
)

func TestFilter(t *testing.T) {
	var sent string
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		sent = string(b)
		w.WriteHeader(200)
	}))
	defer up.Close()
	u, _ := url.Parse(up.URL)
	h := handler(u)
	req := `{"model":"w680/sabi-noema-native","chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"xhigh"},"tools":[{"type":"function","function":{"name":"skill"}},{"type":"function","function":{"name":"sc64_sc64-run"}}]}`
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewBufferString(req)))
	if w.Code != 200 || strings.Contains(sent, `"skill"`) || !strings.Contains(sent, allowed) {
		t.Fatalf("status %d upstream %s", w.Code, sent)
	}
	for _, bad := range []string{strings.Replace(req, `"xhigh"`, `"low"`, 1), strings.Replace(req, allowed, "shell", 1)} {
		w = httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", bytes.NewBufferString(bad)))
		if w.Code != 400 {
			t.Fatalf("expected rejection: %d", w.Code)
		}
	}
}
