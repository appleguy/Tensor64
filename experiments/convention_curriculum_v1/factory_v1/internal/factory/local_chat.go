package factory

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"
)

const (
	DefaultLocalPool     = "/Volumes/NVM/Tensor64-Private/working/qa-pilot/local-slots"
	defaultDeepSeek      = "http://127.0.0.1:19359/v1"
	defaultGLM           = "http://127.0.0.1:18086/v1"
	defaultSabi          = "http://10.0.0.101:19129/v1"
	sabiFirstMaxTokens   = 12288
	sabiRetryMaxTokens   = 16384
	localRequestTimeout  = 10 * time.Minute
	criticRequestTimeout = 25 * time.Minute // GLM reasons at length before answering
	localAttempts        = 4                // initial request plus up to three safe retries
)

// Sabi author profile: T64_SABI_BASE, T64_SABI_MODEL and T64_SABI_SLOTS select the
// serving deployment (W680 by default, WRX tp2 when the worker exports it).
func sabiWireModel() string {
	if m := os.Getenv("T64_SABI_MODEL"); m != "" {
		return m
	}
	return "w680/sabi-noema-native"
}

// Sabi wraps whole JSON replies in one Markdown fence; only that exact outer
// wrapper is removed, so the JSON body reaches the strict parser unchanged.
func unwrapJSONFence(s string) string {
	t := strings.TrimSpace(s)
	if !strings.HasPrefix(t, "```") || !strings.HasSuffix(t, "```") || len(t) < 6 {
		return s
	}
	nl := strings.IndexByte(t, '\n')
	if nl < 0 {
		return s
	}
	if tag := strings.TrimSpace(t[3:nl]); tag != "" && tag != "json" {
		return s
	}
	return strings.TrimSpace(t[nl+1 : len(t)-3])
}

func sabiSlots() int {
	if n, err := strconv.Atoi(os.Getenv("T64_SABI_SLOTS")); err == nil && n >= 1 && n <= 8 {
		return n
	}
	return 2
}

// LocalChatInvoker sends exactly one user message, with no tools or prior turns.
// Slots and FIFO wait tickets live on the shared filesystem, not in Go memory.
type LocalChatInvoker struct {
	PoolDir          string
	AuthorBase       string
	SabiBase         string
	CriticBase       string
	Client           *http.Client
	RetryDelay       time.Duration
	DisableThinking  bool // optional per-request fast review; does not change server settings
	WaitOnRouterBusy bool // only retry explicit llama-swap concurrency rejections
	CriticMaxTokens  int  // optional calibration output cap
}

type LocalRetryExhausted struct {
	Cause         error
	Endpoint      string
	RequestSHA256 string
}

func (e *LocalRetryExhausted) Error() string {
	return fmt.Sprintf("local HTTP retries exhausted; hold unit: %v", e.Cause)
}
func (e *LocalRetryExhausted) Unwrap() error { return e.Cause }

func (l LocalChatInvoker) endpoint(r ModelRequest) (string, string, int, error) {
	switch {
	case r.Model == "local/deepseek-v4.1-flash" && r.Role == "author":
		base := l.AuthorBase
		if base == "" {
			base = defaultDeepSeek
		}
		return strings.TrimRight(base, "/") + "/chat/completions", "author", 2, nil
	case r.Model == "local/w680-sabi-noema" && r.Role == "author":
		base := l.SabiBase
		if base == "" {
			base = os.Getenv("T64_SABI_BASE")
		}
		if base == "" {
			base = defaultSabi
		}
		return strings.TrimRight(base, "/") + "/chat/completions", "author-sabi", sabiSlots(), nil
	case r.Model == "local/w680-sabi-noema" && r.Role == "critic":
		base := l.SabiBase
		if base == "" {
			base = os.Getenv("T64_SABI_BASE")
		}
		if base == "" {
			base = defaultSabi
		}
		return strings.TrimRight(base, "/") + "/chat/completions", "critic-sabi", sabiSlots(), nil
	case r.Model == "local/deepseek-v4.1-flash-maya-s-4090" && r.Role == "critic":
		base := l.AuthorBase
		if base == "" {
			base = defaultDeepSeek
		}
		return strings.TrimRight(base, "/") + "/chat/completions", "critic-maya-s", 1, nil
	case r.Model == "local/glm-5.3-flash" && r.Role == "critic":
		base := l.CriticBase
		if base == "" {
			base = defaultGLM
		}
		return strings.TrimRight(base, "/") + "/chat/completions", "critic", 1, nil
	default:
		return "", "", 0, fmt.Errorf("local route/model/role not authorized: %s %s", r.Model, r.Role)
	}
}

// The struct field order is the exact, SHA-bound OpenAI chat-completions wire shape.
func localChatBody(model, prompt string, maxTokens int) ([]byte, error) {
	return json.Marshal(struct {
		Model    string `json:"model"`
		Messages []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
		MaxTokens int `json:"max_tokens"`
	}{
		Model: model,
		Messages: []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		}{{"user", prompt}},
		MaxTokens: maxTokens,
	})
}

func (l LocalChatInvoker) Invoke(ctx context.Context, r ModelRequest) (ModelResult, error) {
	if err := ValidateModelRequest(r); err != nil {
		return ModelResult{}, err
	}
	endpoint, role, slots, err := l.endpoint(r)
	if err != nil {
		return ModelResult{}, err
	}
	wireModel := "deepseek"
	maxTokens := 4096
	if role == "critic" {
		wireModel = "glm-5.3-flash"
	}
	if role == "critic-maya-s" {
		wireModel = "deepseek-v4.1-flash-maya-s-4090"
	}
	if role == "author-sabi" || role == "critic-sabi" {
		wireModel = sabiWireModel()
		maxTokens = sabiFirstMaxTokens
	}
	if r.Role == "critic" && l.CriticMaxTokens > 0 {
		maxTokens = l.CriticMaxTokens
	}
	requestBody, err := localChatBody(wireModel, r.Prompt, maxTokens)
	if err != nil {
		return ModelResult{}, err
	}
	if l.DisableThinking && r.Role == "critic" {
		var body map[string]any
		if err := json.Unmarshal(requestBody, &body); err != nil {
			return ModelResult{}, err
		}
		body["chat_template_kwargs"] = map[string]bool{"enable_thinking": false}
		requestBody, err = json.Marshal(body)
		if err != nil {
			return ModelResult{}, err
		}
	}
	digest := sha256.Sum256(requestBody)
	requestSHA := hex.EncodeToString(digest[:])
	pool := l.PoolDir
	if pool == "" {
		pool = DefaultLocalPool
	}
	client := l.Client
	if client == nil {
		client = &http.Client{}
	}
	delay := l.RetryDelay
	if delay == 0 {
		delay = 15 * time.Second
	}
	start := time.Now()
	var queueNanos, serveNanos int64
	httpRetries := 0
	lengthRetried := false
	requestHashes := []string{requestSHA}
	for {
		queueStart := time.Now()
		release := func() {}
		var err error
		if held, _ := ctx.Value(heldLocalSlotKey{}).(string); held != role {
			release, err = acquireLocalSlot(ctx, pool, role, slots)
		}
		queueNanos += time.Since(queueStart).Nanoseconds()
		if err != nil {
			return ModelResult{}, err
		}
		serveStart := time.Now()
		timeout := localRequestTimeout
		if r.Role == "critic" {
			timeout = criticRequestTimeout
		}
		reqCtx, cancel := context.WithTimeout(ctx, timeout)
		req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, endpoint, bytes.NewReader(requestBody))
		if err != nil {
			cancel()
			release()
			return ModelResult{}, err
		}
		req.Header.Set("Content-Type", "application/json")
		resp, callErr := client.Do(req)
		var body []byte
		var status int
		if callErr == nil {
			status = resp.StatusCode
			body, err = io.ReadAll(io.LimitReader(resp.Body, 16<<20))
			_ = resp.Body.Close()
			if err != nil {
				callErr = err
			}
		}
		cancel()
		serveNanos += time.Since(serveStart).Nanoseconds()
		release()
		// Only a refused connection proves the server did not receive the call.
		// A reset, timeout, EOF or server error can have an unknown effect.
		retryable := errors.Is(callErr, syscall.ECONNREFUSED)
		if callErr == nil && status >= 200 && status < 300 {
			var response struct {
				Choices []struct {
					Message struct {
						Content json.RawMessage `json:"content"`
					} `json:"message"`
					FinishReason string `json:"finish_reason"`
				} `json:"choices"`
				Usage struct {
					Prompt     int64 `json:"prompt_tokens"`
					Completion int64 `json:"completion_tokens"`
					Total      int64 `json:"total_tokens"`
				} `json:"usage"`
			}
			if err := json.Unmarshal(body, &response); err != nil {
				return ModelResult{}, fmt.Errorf("local chat JSON: %w", err)
			}
			if len(response.Choices) != 1 {
				return ModelResult{}, errors.New("local chat requires exactly one choice")
			}
			var content string
			if err := json.Unmarshal(response.Choices[0].Message.Content, &content); err != nil {
				return ModelResult{}, fmt.Errorf("local chat content is not text: %w", err)
			}
			if strings.TrimSpace(content) == "" {
				if (role == "author-sabi" || role == "critic-sabi") && response.Choices[0].FinishReason == "length" && !lengthRetried {
					// Completed, known-effect response with only reasoning. A fresh
					// request with a larger token ceiling is safe; never expose
					// reasoning_content as the assistant answer.
					lengthRetried = true
					maxTokens = sabiRetryMaxTokens
					requestBody, err = localChatBody(wireModel, r.Prompt, maxTokens)
					if err != nil {
						return ModelResult{}, err
					}
					hash := sha256.Sum256(requestBody)
					requestSHA = hex.EncodeToString(hash[:])
					requestHashes = append(requestHashes, requestSHA)
					continue
				}
				return ModelResult{}, &LocalRetryExhausted{
					Cause:    fmt.Errorf("completed local chat returned empty message.content (finish_reason=%q); reasoning ignored", response.Choices[0].FinishReason),
					Endpoint: endpoint, RequestSHA256: requestSHA,
				}
			}
			if role == "critic-sabi" {
				content = unwrapJSONFence(content)
			}
			return ModelResult{
				Model: r.Model, Family: r.Family, Role: r.Role, Response: content, WallNanos: time.Since(start).Nanoseconds(),
				Endpoint: endpoint, RequestSHA256: requestSHA, RequestSHA256s: requestHashes,
				QueueNanos: queueNanos, ServeNanos: serveNanos,
				Usage:     Usage{InputTokens: response.Usage.Prompt, OutputTokens: response.Usage.Completion, TotalTokens: response.Usage.Total, Known: true},
				Isolation: Isolation{FreshContext: true, WebSearchDisabled: true, DynamicToolsDisabled: true, ProviderBuiltinsDisabled: true, Sandbox: "read-only", WorkingDirectory: r.WorkingDirectory, Endpoint: endpoint, RequestSHA256: requestSHA},
			}, nil
		}
		if callErr == nil {
			if l.WaitOnRouterBusy && status == http.StatusTooManyRequests {
				var busy struct {
					Src   string `json:"src"`
					Error struct {
						Code string `json:"code"`
					} `json:"error"`
				}
				if json.Unmarshal(body, &busy) == nil && busy.Src == "llama-swap" && busy.Error.Code == "concurrency_limit" {
					select {
					case <-ctx.Done():
						return ModelResult{}, ctx.Err()
					case <-time.After(delay):
						continue
					}
				}
			}
			callErr = fmt.Errorf("HTTP %d: %.300s", status, body)
		}
		if !retryable {
			return ModelResult{}, fmt.Errorf("local HTTP non-retryable: %w", callErr)
		}
		if httpRetries >= localAttempts-1 {
			return ModelResult{}, &LocalRetryExhausted{Cause: fmt.Errorf("%s after %d transport retries: %w", endpoint, httpRetries, callErr), Endpoint: endpoint, RequestSHA256: requestSHA}
		}
		httpRetries++
		select {
		case <-ctx.Done():
			return ModelResult{}, ctx.Err()
		case <-time.After(delay):
		}
	}
}

func flockContext(ctx context.Context, f *os.File) error {
	for {
		err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX|syscall.LOCK_NB)
		if err == nil {
			return nil
		}
		if err != syscall.EWOULDBLOCK && err != syscall.EAGAIN {
			return err
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(100 * time.Millisecond):
		}
	}
}

// Ticket order is allocated under the queue lock; only the oldest waiter may
// take a free slot. A dead waiter's ticket is cleaned under that same lock.
// Flock automatically returns a held slot after a process crash.
func acquireLocalSlot(ctx context.Context, pool, role string, capacity int) (func(), error) {
	dir := filepath.Join(pool, role)
	if err := os.MkdirAll(filepath.Join(dir, "queue"), 0700); err != nil {
		return nil, err
	}
	lock, err := os.OpenFile(filepath.Join(dir, "queue.lock"), os.O_RDWR|os.O_CREATE, 0600)
	if err != nil {
		return nil, err
	}
	defer lock.Close()
	if err := flockContext(ctx, lock); err != nil {
		return nil, err
	}
	counter := filepath.Join(dir, "next-ticket")
	b, err := os.ReadFile(counter)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
		return nil, err
	}
	next, err := strconv.ParseUint(strings.TrimSpace(string(b)), 10, 64)
	if len(b) == 0 {
		next, err = 0, nil
	}
	if err != nil {
		syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
		return nil, err
	}
	next++
	if err := os.WriteFile(counter, []byte(strconv.FormatUint(next, 10)), 0600); err != nil {
		syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
		return nil, err
	}
	ticket := filepath.Join(dir, "queue", fmt.Sprintf("%020d-%d.ticket", next, os.Getpid()))
	if err := os.WriteFile(ticket, []byte(strconv.Itoa(os.Getpid())), 0600); err != nil {
		syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
		return nil, err
	}
	syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
	defer os.Remove(ticket)
	for {
		if err := flockContext(ctx, lock); err != nil {
			return nil, err
		}
		waiters, err := os.ReadDir(filepath.Join(dir, "queue"))
		if err != nil {
			syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
			return nil, err
		}
		names := make([]string, 0, len(waiters))
		for _, item := range waiters {
			if !strings.HasSuffix(item.Name(), ".ticket") {
				continue
			}
			path := filepath.Join(dir, "queue", item.Name())
			pb, err := os.ReadFile(path)
			if err != nil {
				continue
			}
			pid, err := strconv.Atoi(string(pb))
			if err != nil || pid < 1 || (syscall.Kill(pid, 0) == syscall.ESRCH) {
				_ = os.Remove(path)
				continue
			}
			names = append(names, item.Name())
		}
		sort.Strings(names)
		if len(names) > 0 && filepath.Base(ticket) == names[0] {
			for i := 0; i < capacity; i++ {
				slot, err := os.OpenFile(filepath.Join(dir, fmt.Sprintf("slot-%d.lock", i)), os.O_RDWR|os.O_CREATE, 0600)
				if err != nil {
					syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
					return nil, err
				}
				if syscall.Flock(int(slot.Fd()), syscall.LOCK_EX|syscall.LOCK_NB) == nil {
					_ = os.Remove(ticket)
					syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
					return func() { _ = syscall.Flock(int(slot.Fd()), syscall.LOCK_UN); _ = slot.Close() }, nil
				}
				_ = slot.Close()
			}
		}
		syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(100 * time.Millisecond):
		}
	}
}
