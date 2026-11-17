package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"time"
)

var podID = regexp.MustCompile(`^[a-zA-Z0-9-]{6,64}$`)
var proxyDomain = "proxy.runpod.net"

func serviceURL(id string) (string, error) {
	if !podID.MatchString(id) {
		return "", errors.New("invalid pod id for HTTPS proxy")
	}
	return "https://" + id + "-8000." + proxyDomain + "/v1", nil
}
func serviceRequest(ctx context.Context, base, token, path string, payload any, out any) error {
	var body io.Reader
	method := http.MethodGet
	if payload != nil {
		b, err := json.Marshal(payload)
		if err != nil {
			return err
		}
		body = bytes.NewReader(b)
		method = http.MethodPost
	}
	req, err := http.NewRequestWithContext(ctx, method, base+path, body)
	if err != nil {
		return err
	}
	req.Header.Set("Authorization", "Bearer "+token)
	req.Header.Set("Content-Type", "application/json")
	client := &http.Client{Timeout: 10 * time.Second, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
	resp, err := client.Do(req)
	if err != nil {
		return errors.New("inference HTTPS proxy transport unavailable")
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		return fmt.Errorf("inference proxy HTTP %d", resp.StatusCode)
	}
	if out == nil {
		_, err = io.Copy(io.Discard, io.LimitReader(resp.Body, 1<<20))
		return err
	}
	return json.NewDecoder(io.LimitReader(resp.Body, 1<<20)).Decode(out)
}
func probeCompletion(ctx context.Context, base, token, model string) (string, error) {
	var result struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	err := serviceRequest(ctx, base, token, "/chat/completions", map[string]any{
		"model": model, "messages": []map[string]string{{"role": "user", "content": "Reply with one short sentence acknowledging the connection."}},
		"max_tokens": 128, "temperature": 0.0, "stream": false,
	}, &result)
	if err != nil {
		return "", err
	}
	if len(result.Choices) == 0 || result.Choices[0].Message.Content == "" {
		return "", errors.New("inference completion returned no user-visible text")
	}
	return result.Choices[0].Message.Content, nil
}
func watcherAlive(state, job string, original watchReceipt) bool {
	b, err := os.ReadFile(watchPath(state, job))
	if err != nil {
		return false
	}
	var v watchReceipt
	if json.Unmarshal(b, &v) != nil {
		return false
	}
	now := time.Now()
	return v.Job == job && v.Host == original.Host && v.CleanupSeconds == original.CleanupSeconds &&
		v.Deadline.Equal(original.Deadline) && !v.Done &&
		now.Sub(v.At) < 15*time.Second && !v.At.After(now.Add(2*time.Second))
}
func executeServe(ctx context.Context, p *provider, l *ledger, state, resultRoot, job string, arm plan, q quote) (retErr error) {
	if !safeName.MatchString(job) || arm.jobKind() != "serve" {
		return errors.New("invalid serve job")
	}
	if err := arm.verifyAssets(); err != nil {
		return err
	}
	if !arm.TermsVerified {
		return errors.New("paid serve requires verified cost terms")
	}
	if len(arm.GPUs) == 0 {
		return errors.New("serve requires explicit gpu_preferences")
	}
	if err := withinCampaign(time.Now(), q.WallSeconds+60); err != nil {
		return err
	}
	w, err := readWatch(state, job, q.WallSeconds, arm.TeardownSeconds)
	if err != nil {
		return err
	}
	if _, exists := l.Jobs[job]; exists {
		return errors.New("job name already used")
	}
	if err := l.admit(q.Maximum); err != nil {
		return err
	}
	dir := filepath.Join(resultRoot, job)
	if err := os.Mkdir(dir, 0700); err != nil {
		return err
	}
	secret := make([]byte, 32)
	if _, err := rand.Read(secret); err != nil {
		return err
	}
	token := hex.EncodeToString(secret)
	if err := os.WriteFile(filepath.Join(dir, "auth-token"), []byte(token+"\n"), 0600); err != nil {
		return err
	}
	if err := writeJSON(filepath.Join(dir, "arm.json"), arm); err != nil {
		return err
	}
	if err := writeJSON(filepath.Join(dir, "quote.json"), q); err != nil {
		return err
	}
	if err := l.append(event{Kind: "reserve", Job: job, Amount: q.Maximum, Deadline: w.Deadline}); err != nil {
		return err
	}
	started := time.Now().UTC()
	success, ambiguous := false, false
	defer func() {
		if success {
			return
		}
		cleanupCtx, cancel := context.WithTimeout(context.Background(), time.Duration(arm.TeardownSeconds)*time.Second)
		defer cancel()
		cleanupErr := p.cleanup(cleanupCtx, job)
		if cleanupErr == nil && ambiguous {
			cleanupErr = errors.New("ambiguous create; reservation retained through watchdog deadline")
		}
		if cleanupErr == nil {
			cleanupErr = l.append(event{Kind: "close", Job: job})
		}
		_ = writeJSON(filepath.Join(dir, "receipt.json"), map[string]any{"job": job, "result": "failed", "error": fmt.Sprint(retErr), "api_verified_absent": cleanupErr == nil, "cleanup_error": fmt.Sprint(cleanupErr)})
		retErr = errors.Join(retErr, cleanupErr)
	}()
	// Bound all cloud operations by the independent deletion deadline.
	activeCtx, cancel := context.WithDeadline(ctx, w.Deadline.Add(-time.Duration(arm.TeardownSeconds)*time.Second))
	defer cancel()
	created, chosen, unknown, err := p.createWithFallback(activeCtx, l, arm, q, job, "", token)
	ambiguous = unknown
	if err != nil {
		return err
	}
	base, err := serviceURL(created.ID)
	if err != nil {
		return err
	}
	// Only a fresh heartbeat from the ORIGINAL other host is accepted.
	setupEnd := time.Now().Add(time.Duration(arm.SetupSeconds) * time.Second)
	for {
		if !watcherAlive(state, job, w) {
			return errors.New("independent watcher lost or altered during model startup")
		}
		var status pod
		if err = p.call(activeCtx, "GET", "/pods/"+created.ID, nil, &status); err != nil {
			return err
		}
		if status.hourly() <= 0 || status.hourly() > chosen.Hourly*USD(arm.gpuN()) {
			return errors.New("live GPU rate missing or exceeds reserved catalog rate")
		}
		var models struct {
			Data []struct {
				ID string `json:"id"`
			} `json:"data"`
		}
		checkCtx, cc := context.WithTimeout(activeCtx, 8*time.Second)
		checkErr := serviceRequest(checkCtx, base, token, "/models", nil, &models)
		cc()
		if checkErr == nil && len(models.Data) > 0 {
			// Verify the actual OpenAI-compatible completion endpoint, not
			// merely the port or HTTP health.
			response, probeErr := probeCompletion(activeCtx, base, token, models.Data[0].ID)
			if probeErr == nil {
				if err = writeJSON(filepath.Join(dir, "completion-receipt.json"), map[string]any{"model": arm.Model, "completion": response, "at": time.Now().UTC()}); err != nil {
					return err
				}
				if err = writeJSON(filepath.Join(dir, "receipt.json"), map[string]any{
					"job": job, "result": "serving", "gpu": chosen.ID, "data_center": chosen.DataCenter, "pod_id": created.ID,
					"openai_base_url": base, "auth_token_file": filepath.Join(dir, "auth-token"),
					"started_at": started, "ready_at": time.Now().UTC(), "watchdog_deadline": w.Deadline,
					"reserved_usd": q.Maximum, "cleanup": "pending explicit stop or independent watchdog",
				}); err != nil {
					return err
				}
				fmt.Println("OpenAI-compatible base URL:", base)
				fmt.Println("Bearer token file:", filepath.Join(dir, "auth-token"))
				success = true
				return nil
			}
		}
		if time.Now().After(setupEnd) {
			return errors.New("server did not pass authenticated model+completion check within setup cap")
		}
		select {
		case <-activeCtx.Done():
			return activeCtx.Err()
		case <-time.After(5 * time.Second):
		}
	}
}
