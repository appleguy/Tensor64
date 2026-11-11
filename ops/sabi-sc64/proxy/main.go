// Filter the provider tool catalog to the only authorized SC64 operation.
package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net/http"
	"net/http/httputil"
	"net/url"
	"time"
)

const allowed = "sc64_sc64-run"

func handler(target *url.URL) http.Handler {
	proxy := httputil.NewSingleHostReverseProxy(target)
	// Includes streaming response lifetime, preventing a simultaneous title
	// request from consuming a second slot.
	one := make(chan struct{}, 1)
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet && r.URL.Path == "/v1/models" {
			proxy.ServeHTTP(w, r)
			return
		}
		if r.Method != http.MethodPost || r.URL.Path != "/v1/chat/completions" {
			http.Error(w, "unsupported provider request", http.StatusForbidden)
			return
		}
		b, err := io.ReadAll(io.LimitReader(r.Body, 16<<20))
		if err != nil {
			http.Error(w, "request read failed", 400)
			return
		}
		var body map[string]json.RawMessage
		if json.Unmarshal(b, &body) != nil {
			http.Error(w, "invalid request", 400)
			return
		}
		var model string
		_ = json.Unmarshal(body["model"], &model)
		if model != "w680/sabi-noema-native" {
			http.Error(w, "unexpected model", 400)
			return
		}
		var thinking struct {
			Enable bool   `json:"enable_thinking"`
			Effort string `json:"reasoning_effort"`
		}
		if json.Unmarshal(body["chat_template_kwargs"], &thinking) != nil || !thinking.Enable || thinking.Effort != "xhigh" {
			http.Error(w, "xhigh thinking required", 400)
			return
		}
		if raw, ok := body["tools"]; ok {
			var tools []json.RawMessage
			if json.Unmarshal(raw, &tools) != nil {
				http.Error(w, "invalid tools", 400)
				return
			}
			filtered := make([]json.RawMessage, 0, 1)
			for _, t := range tools {
				var tool struct {
					Type     string `json:"type"`
					Function struct {
						Name string `json:"name"`
					} `json:"function"`
				}
				if json.Unmarshal(t, &tool) != nil {
					http.Error(w, "invalid tool", 400)
					return
				}
				if tool.Type == "function" && tool.Function.Name == allowed {
					filtered = append(filtered, t)
				}
			}
			if len(filtered) != 1 {
				http.Error(w, "SC64 tool missing or duplicated", 400)
				return
			}
			body["tools"], _ = json.Marshal(filtered)
		}
		// Named tool choices could otherwise refer to a filtered tool.
		if raw, ok := body["tool_choice"]; ok {
			var choice string
			if json.Unmarshal(raw, &choice) != nil || (choice != "auto" && choice != "none" && choice != "required") {
				http.Error(w, "named tool choice denied", 400)
				return
			}
		}
		b, err = json.Marshal(body)
		if err != nil {
			http.Error(w, "request encoding failed", 500)
			return
		}
		select {
		case one <- struct{}{}:
			defer func() { <-one }()
		case <-r.Context().Done():
			return
		}
		if err := idleSlot(r.Context(), target); err != nil {
			http.Error(w, "W680 slot unavailable; request not submitted", http.StatusServiceUnavailable)
			return
		}
		r.Body = io.NopCloser(bytes.NewReader(b))
		r.ContentLength = int64(len(b))
		r.Header.Set("Content-Length", jsonNumber(len(b)))
		proxy.ServeHTTP(w, r)
	})
}

// Slot observation is an additional fail-closed preflight, not a reservation:
// the actual budget comes from inherited existing author-pool locks.
func idleSlot(ctx context.Context, target *url.URL) error {
	ctx, cancel := context.WithTimeout(ctx, 4*time.Second)
	defer cancel()
	u := *target
	u.Path = "/slots"
	u.RawQuery = ""
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
	if err != nil {
		return err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("slots status %d", resp.StatusCode)
	}
	var slots []struct {
		ID   *int  `json:"id"`
		Busy *bool `json:"is_processing"`
	}
	if err = json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(&slots); err != nil {
		return err
	}
	if len(slots) != 4 {
		return fmt.Errorf("unexpected slot count")
	}
	seen := map[int]bool{}
	idle := false
	for _, slot := range slots {
		if slot.ID == nil || slot.Busy == nil || *slot.ID < 0 || *slot.ID > 3 || seen[*slot.ID] {
			return fmt.Errorf("invalid slot status")
		}
		seen[*slot.ID] = true
		idle = idle || !*slot.Busy
	}
	if !idle {
		return fmt.Errorf("all slots busy")
	}
	return nil
}
func jsonNumber(n int) string { b, _ := json.Marshal(n); return string(b) }
func main() {
	target, err := url.Parse("http://10.0.0.101:19129")
	if err != nil {
		log.Fatal(err)
	}
	log.Fatal(http.ListenAndServe("127.0.0.1:19596", handler(target)))
}
