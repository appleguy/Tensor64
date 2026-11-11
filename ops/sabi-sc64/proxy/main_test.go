package main

import (
	"bytes"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
	"time"
)

func TestFilter(t *testing.T) {
	var sent string
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/slots" {
			_, _ = io.WriteString(w, `[{"id":0,"is_processing":true},{"id":1,"is_processing":true},{"id":2,"is_processing":true},{"id":3,"is_processing":false}]`)
			return
		}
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

func TestBusyFailsBeforeSubmission(t *testing.T) {
	submitted := false
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/slots" {
			_, _ = io.WriteString(w, `[{"id":0,"is_processing":true},{"id":1,"is_processing":true},{"id":2,"is_processing":true},{"id":3,"is_processing":true}]`)
			return
		}
		submitted = true
	}))
	defer up.Close()
	u, _ := url.Parse(up.URL)
	req := `{"model":"w680/sabi-noema-native","chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"xhigh"}}`
	w := httptest.NewRecorder()
	handler(u).ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(req)))
	if w.Code != 503 || submitted {
		t.Fatalf("status %d submitted %v", w.Code, submitted)
	}
}
func TestConcurrentRequestsUseOneSlot(t *testing.T) {
	started := make(chan struct{}, 2)
	release := make(chan struct{})
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/slots" {
			_, _ = io.WriteString(w, `[{"id":0,"is_processing":true},{"id":1,"is_processing":true},{"id":2,"is_processing":true},{"id":3,"is_processing":false}]`)
			return
		}
		started <- struct{}{}
		<-release
	}))
	defer up.Close()
	u, _ := url.Parse(up.URL)
	h := handler(u)
	req := `{"model":"w680/sabi-noema-native","chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"xhigh"}}`
	done := make(chan struct{}, 2)
	call := func() {
		h.ServeHTTP(httptest.NewRecorder(), httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(req)))
		done <- struct{}{}
	}
	go call()
	<-started
	go call()
	select {
	case <-started:
		t.Fatal("second request reached upstream while first active")
	case <-time.After(100 * time.Millisecond):
	}
	close(release)
	<-done
	<-done
}
