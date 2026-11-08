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
	DefaultLocalPool    = "/Volumes/NVM/Tensor64-Private/working/qa-pilot/local-slots"
	defaultDeepSeek     = "http://127.0.0.1:19359/v1"
	defaultGLM          = "http://127.0.0.1:18086/v1"
	localRequestTimeout = 10 * time.Minute
	localAttempts       = 4 // initial request plus up to three safe retries
)

// LocalChatInvoker sends exactly one user message, with no tools or prior turns.
// Slots and FIFO wait tickets live on the shared filesystem, not in Go memory.
type LocalChatInvoker struct {
	PoolDir    string
	AuthorBase string
	CriticBase string
	Client     *http.Client
	RetryDelay time.Duration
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

func (l LocalChatInvoker) Invoke(ctx context.Context, r ModelRequest) (ModelResult, error) {
	if err := ValidateModelRequest(r); err != nil {
		return ModelResult{}, err
	}
	endpoint, role, slots, err := l.endpoint(r)
	if err != nil {
		return ModelResult{}, err
	}
	wireModel := "deepseek"
	if role == "critic" {
		wireModel = "glm-5.3-flash"
	}
	requestBody, err := json.Marshal(struct {
		Model    string `json:"model"`
		Messages []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
		MaxTokens int `json:"max_tokens"`
	}{
		Model: wireModel,
		Messages: []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		}{{"user", r.Prompt}},
		MaxTokens: 4096,
	})
	if err != nil {
		return ModelResult{}, err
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
	for attempt := 1; attempt <= localAttempts; attempt++ {
		release, err := acquireLocalSlot(ctx, pool, role, slots)
		if err != nil {
			return ModelResult{}, err
		}
		reqCtx, cancel := context.WithTimeout(ctx, localRequestTimeout)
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
		release()
		retryable := status >= 500 && status <= 599 || errors.Is(callErr, syscall.ECONNREFUSED)
		if callErr == nil && status >= 200 && status < 300 {
			var response struct {
				Choices []struct {
					Message struct {
						Content json.RawMessage `json:"content"`
					} `json:"message"`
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
				return ModelResult{}, errors.New("local chat returned empty content (reasoning is not an answer)")
			}
			return ModelResult{
				Model: r.Model, Family: r.Family, Role: r.Role, Response: content, WallNanos: time.Since(start).Nanoseconds(),
				Endpoint: endpoint, RequestSHA256: requestSHA,
				Usage:     Usage{InputTokens: response.Usage.Prompt, OutputTokens: response.Usage.Completion, TotalTokens: response.Usage.Total, Known: true},
				Isolation: Isolation{FreshContext: true, WebSearchDisabled: true, DynamicToolsDisabled: true, ProviderBuiltinsDisabled: true, Sandbox: "read-only", WorkingDirectory: r.WorkingDirectory, Endpoint: endpoint, RequestSHA256: requestSHA},
			}, nil
		}
		if callErr == nil {
			callErr = fmt.Errorf("HTTP %d: %.300s", status, body)
		}
		if !retryable {
			return ModelResult{}, fmt.Errorf("local HTTP non-retryable: %w", callErr)
		}
		if attempt == localAttempts {
			return ModelResult{}, &LocalRetryExhausted{Cause: fmt.Errorf("%s attempt %d: %w", endpoint, attempt, callErr), Endpoint: endpoint, RequestSHA256: requestSHA}
		}
		select {
		case <-ctx.Done():
			return ModelResult{}, ctx.Err()
		case <-time.After(delay):
		}
	}
	return ModelResult{}, errors.New("unreachable local retry state")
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
