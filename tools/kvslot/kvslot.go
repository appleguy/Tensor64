// Package kvslot drives llama.cpp slot-level KV cache save/restore and
// OpenCode session interrupts for the SCO-675 pausable/resumable Qwen pool.
//
// It talks to two sides:
//  1. llama-server (b12086) on WRX80: /slots, /completion with id_slot
//     pinning, and POST /slots/{id}?action=save|restore.
//  2. OpenCode (19404 on the Mac): POST /api/session/{id}/interrupt and
//     session metadata, recording the session->(model, card, slot) mapping.
package main

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"time"
)

// ---------- llama-server side ----------

// Server wraps a llama-server (b12086) endpoint.
type Server struct {
	Base string
	HC   *http.Client
}

func NewServer(base string) *Server {
	return &Server{
		Base: strings.TrimRight(base, "/"),
		HC:   &http.Client{Timeout: 30 * time.Minute},
	}
}

func (s *Server) getJSON(path string, out any) error {
	resp, err := s.HC.Get(s.Base + path)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	b, err := io.ReadAll(resp.Body)
	if err != nil {
		return err
	}
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("GET %s status %d: %s", path, resp.StatusCode, string(b))
	}
	return json.Unmarshal(b, out)
}

// SlotInfo is the subset of GET /slots fields we rely on.
type SlotInfo struct {
	ID                     int   `json:"id"`
	NContext               int   `json:"n_ctx"`
	IsProcessing           bool  `json:"is_processing"`
	IDTask                 int64 `json:"id_task"`
	NPromptTokens          int   `json:"n_prompt_tokens"`
	NPromptTokensProcessed int   `json:"n_prompt_tokens_processed"`
	NPromptTokensCache     int   `json:"n_prompt_tokens_cache"`
	NextToken              []struct {
		HasNextToken bool  `json:"has_next_token"`
		HasNewLine   bool  `json:"has_new_line"`
		NRemain      int64 `json:"n_remain"`
		NDecoded     int   `json:"n_decoded"`
	} `json:"next_token"`
}

func (s *Server) Slots() ([]SlotInfo, error) {
	var out []SlotInfo
	if err := s.getJSON("/slots", &out); err != nil {
		return nil, err
	}
	return out, nil
}

// WaitSlotFree polls until the given slot stops processing.
func (s *Server) WaitSlotFree(slot int, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	for {
		slots, err := s.Slots()
		if err != nil {
			return err
		}
		for _, sl := range slots {
			if sl.ID == slot && !sl.IsProcessing {
				return nil
			}
		}
		if time.Now().After(deadline) {
			return fmt.Errorf("slot %d still busy after %s", slot, timeout)
		}
		time.Sleep(2 * time.Second)
	}
}

func (s *Server) SlotSnapshot(slot int) (*SlotInfo, error) {
	slots, err := s.Slots()
	if err != nil {
		return nil, err
	}
	for i := range slots {
		if slots[i].ID == slot {
			return &slots[i], nil
		}
	}
	return nil, fmt.Errorf("slot %d not present", slot)
}

// SlotAction issues POST /slots/{id}?action=... and returns the HTTP status
// and raw body (501 + explanatory body means the server was not started with
// --slot-save-path). The endpoint parses the request body as JSON and takes
// the filename from the body, not the query: an empty body answers 400 with
// json.exception.parse_error (empty input) and a body without "filename"
// answers 400 with json.exception.out_of_range (key not found).
func (s *Server) SlotAction(slot int, action, filename string) (int, string, error) {
	u := fmt.Sprintf("%s/slots/%d?action=%s", s.Base, slot, url.QueryEscape(action))
	body := map[string]any{}
	if filename != "" {
		body["filename"] = filename
	}
	b, _ := json.Marshal(body)
	req, err := http.NewRequest("POST", u, bytes.NewReader(b))
	if err != nil {
		return 0, "", err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := s.HC.Do(req)
	if err != nil {
		return 0, "", err
	}
	defer resp.Body.Close()
	rb, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, string(rb), nil
}

// CompletionRequest is the /completion body we send. id_slot pins the slot so
// acceptance runs are deterministic regardless of pool stickiness.
type CompletionRequest struct {
	Model       string  `json:"model"`
	Prompt      string  `json:"prompt"`
	IDSlot      int     `json:"id_slot"`
	MaxTokens   int     `json:"max_tokens"`
	Stream      bool    `json:"stream"`
	Temperature float64 `json:"temperature"`
}

// Timings mirrors the per-request timings object b12086 returns.
// prompt_n is the tokens actually processed (prefilled) this request;
// cache_n is the tokens served from the slot's existing KV.
type Timings struct {
	CacheN     int     `json:"cache_n"`
	PromptN    int     `json:"prompt_n"`
	PromptMS   float64 `json:"prompt_ms"`
	PredictedN int     `json:"predicted_n"`
}

// CompletionResult covers both the final streaming chunk and the
// non-streaming response; unknown fields are ignored.
type CompletionResult struct {
	Content                string  `json:"content"`
	Stop                   bool    `json:"stop"`
	StopType               string  `json:"stop_type"`
	Tokens                 []int   `json:"tokens"`
	TokensCached           int     `json:"tokens_cached"`
	IDSlot                 int     `json:"id_slot"`
	Timings                Timings `json:"timings"`
	NPromptTokens          int     `json:"n_prompt_tokens"`
	NPromptTokensProcessed int     `json:"n_prompt_tokens_processed"`
	NPromptTokensCache     int     `json:"n_prompt_tokens_cache"`
}

// ProcessedTokens returns the tokens prefilled this request.
func (r *CompletionResult) ProcessedTokens() int {
	if r.Timings.PromptN > 0 || r.Timings.CacheN > 0 {
		return r.Timings.PromptN
	}
	return r.NPromptTokensProcessed
}

// CachedTokens returns the tokens served from existing slot KV.
func (r *CompletionResult) CachedTokens() int {
	if r.Timings.PromptN > 0 || r.Timings.CacheN > 0 {
		return r.Timings.CacheN
	}
	return r.NPromptTokensCache
}

// TotalPromptTokens is processed+cached, falling back to the reported total.
func (r *CompletionResult) TotalPromptTokens() int {
	if t := r.ProcessedTokens() + r.CachedTokens(); t > 0 {
		return t
	}
	return r.NPromptTokens
}

// RunStream sends a streaming completion and returns after either the final
// stop chunk or stopAfter generated tokens (whichever comes first). When
// stopAfter is hit the connection is torn down, which aborts the slot's
// generation server-side. Returns tokens generated before close, and the
// final result when a stop chunk arrived (nil on abort).
func (s *Server) RunStream(ctx context.Context, req CompletionRequest, stopAfter int) (int, *CompletionResult, error) {
	req.Stream = true
	body, err := json.Marshal(req)
	if err != nil {
		return 0, nil, err
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	httpReq, err := http.NewRequestWithContext(ctx, "POST", s.Base+"/completion", bytes.NewReader(body))
	if err != nil {
		return 0, nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := s.HC.Do(httpReq)
	if err != nil {
		return 0, nil, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		return 0, nil, fmt.Errorf("completion status %d: %s", resp.StatusCode, string(b))
	}
	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 64*1024), 16*1024*1024)
	generated := 0
	aborted := false
	var final *CompletionResult
	for sc.Scan() {
		line := strings.TrimSpace(sc.Text())
		line = strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if line == "" || line == "[DONE]" {
			continue
		}
		var cr CompletionResult
		if err := json.Unmarshal([]byte(line), &cr); err != nil {
			continue
		}
		if len(cr.Tokens) > 0 {
			generated++
		}
		if cr.Stop {
			final = &cr
			break
		}
		if stopAfter > 0 && generated >= stopAfter {
			aborted = true
			cancel() // client disconnect -> server aborts the slot
			break
		}
	}
	if err := sc.Err(); err != nil && !aborted && final == nil {
		return generated, nil, err
	}
	if aborted {
		return generated, nil, nil
	}
	return generated, final, nil
}

// RunOnce sends a non-streaming completion and returns the full result.
func (s *Server) RunOnce(ctx context.Context, req CompletionRequest) (*CompletionResult, error) {
	req.Stream = false
	body, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	httpReq, err := http.NewRequestWithContext(ctx, "POST", s.Base+"/completion", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := s.HC.Do(httpReq)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("completion status %d: %s", resp.StatusCode, string(b))
	}
	var cr CompletionResult
	if err := json.Unmarshal(b, &cr); err != nil {
		return nil, fmt.Errorf("bad completion JSON: %w: %.200s", err, string(b))
	}
	return &cr, nil
}

// ---------- prompt construction ----------

const fillerSentence = "The quick brown fox jumps over the lazy dog while the cache sentinel watches the slot. "

// BuildPrompt returns a deterministic prompt for (label, targetTokens).
// The same inputs always produce the same bytes, which is what lets a
// resume request hit the prefix cache of a fill request (and of a
// restored slot). targetTokens is approximate; the server reports the
// real count.
func BuildPrompt(label string, targetTokens int) string {
	marker := "SCO675KVPROBE-" + label + " "
	reps := targetTokens / 16
	if reps < 1 {
		reps = 1
	}
	var b strings.Builder
	b.WriteString(marker)
	for i := 0; i < reps; i++ {
		b.WriteString(fillerSentence)
	}
	b.WriteString("In one sentence, confirm the marker above.")
	return b.String()
}

// LongTaskPrompt makes the model generate for a long time so an abort can
// land mid-generation (needed to demonstrate a true interrupt, not a
// natural EOS).
func LongTaskPrompt(base string) string {
	return base + " Before confirming, first write a very long detailed story of at least 5000 words with many scenes and dialogue, starting immediately."
}

// ---------- acceptance math ----------

// PauseResumePass: resumed request prefills less than 5% of the slot context.
func PauseResumePass(processed, slotCtx int) bool {
	if slotCtx <= 0 {
		return false
	}
	return float64(processed) < 0.05*float64(slotCtx)
}

// SaveRestorePass: first resumed request after save->restart->restore
// reprefills less than 10% of the prompt tokens.
func SaveRestorePass(processed, totalPrompt int) bool {
	if totalPrompt <= 0 {
		return false
	}
	return float64(processed) < 0.10*float64(totalPrompt)
}

// ---------- OpenCode side ----------

// OpenCode wraps the OpenCode HTTP API (session interrupt + metadata).
type OpenCode struct {
	Base string
	User string
	Pass string
	HC   *http.Client
}

func NewOpenCode(base, user, pass string) *OpenCode {
	return &OpenCode{
		Base: strings.TrimRight(base, "/"),
		User: user,
		Pass: pass,
		HC:   &http.Client{Timeout: 60 * time.Second},
	}
}

// Interrupt posts to /api/session/{id}/interrupt.
func (o *OpenCode) Interrupt(ctx context.Context, session string) (int, string, error) {
	req, err := http.NewRequestWithContext(ctx, "POST", o.Base+"/api/session/"+url.PathEscape(session)+"/interrupt", nil)
	if err != nil {
		return 0, "", err
	}
	req.SetBasicAuth(o.User, o.Pass)
	resp, err := o.HC.Do(req)
	if err != nil {
		return 0, "", err
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	return resp.StatusCode, string(b), nil
}

// Session returns the raw session object.
func (o *OpenCode) Session(ctx context.Context, id string) (json.RawMessage, error) {
	req, err := http.NewRequestWithContext(ctx, "GET", o.Base+"/api/session/"+url.PathEscape(id), nil)
	if err != nil {
		return nil, err
	}
	req.SetBasicAuth(o.User, o.Pass)
	resp, err := o.HC.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("session status %d: %s", resp.StatusCode, string(b))
	}
	return b, nil
}

// ModelString extracts "provider/model" from a raw session object when
// present; best-effort.
func ModelString(raw json.RawMessage) string {
	var s struct {
		Model struct {
			ProviderID string `json:"providerID"`
			ID         string `json:"id"`
			ModelID    string `json:"modelID"`
		} `json:"model"`
	}
	if err := json.Unmarshal(raw, &s); err != nil {
		return ""
	}
	id := s.Model.ID
	if id == "" {
		id = s.Model.ModelID
	}
	if id == "" {
		return ""
	}
	if s.Model.ProviderID != "" {
		return s.Model.ProviderID + "/" + id
	}
	return id
}

// Messages returns the raw message list for a session.
func (o *OpenCode) Messages(ctx context.Context, id string) (json.RawMessage, error) {
	req, err := http.NewRequestWithContext(ctx, "GET", o.Base+"/api/session/"+url.PathEscape(id)+"/message", nil)
	if err != nil {
		return nil, err
	}
	req.SetBasicAuth(o.User, o.Pass)
	resp, err := o.HC.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	b, _ := io.ReadAll(resp.Body)
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("messages status %d: %s", resp.StatusCode, string(b))
	}
	return b, nil
}

// ModelFromMessages walks the message list newest-first and returns the
// first model it sees; OpenCode records the serving model on messages while
// session objects often lack one.
func ModelFromMessages(raw json.RawMessage) string {
	var wrap struct {
		Data []struct {
			Model struct {
				ProviderID string `json:"providerID"`
				ID         string `json:"id"`
				ModelID    string `json:"modelID"`
			} `json:"model"`
		} `json:"data"`
	}
	if err := json.Unmarshal(raw, &wrap); err != nil {
		return ""
	}
	for i := len(wrap.Data) - 1; i >= 0; i-- {
		m := wrap.Data[i].Model
		id := m.ID
		if id == "" {
			id = m.ModelID
		}
		if id == "" {
			continue
		}
		if m.ProviderID != "" {
			return m.ProviderID + "/" + id
		}
		return id
	}
	return ""
}

// ---------- state (session -> slot record) ----------

// SessionRecord is what the interrupt verb must persist: which session, on
// which model, was served by which slot on which card.
type SessionRecord struct {
	Session     string    `json:"session"`
	Model       string    `json:"model"`
	Card        string    `json:"card"`
	Slot        int       `json:"slot"`
	Interrupted time.Time `json:"interrupted"`
	Note        string    `json:"note,omitempty"`
}

// State is the JSON state file.
type State struct {
	Records map[string]SessionRecord `json:"records"`
}

func LoadState(path string) (*State, error) {
	st := &State{Records: map[string]SessionRecord{}}
	b, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return st, nil
		}
		return nil, err
	}
	if err := json.Unmarshal(b, st); err != nil {
		return nil, fmt.Errorf("state file %s: %w", path, err)
	}
	if st.Records == nil {
		st.Records = map[string]SessionRecord{}
	}
	return st, nil
}

func (st *State) Upsert(r SessionRecord) {
	st.Records[r.Session] = r
}

func (st *State) Save(path string) error {
	b, err := json.MarshalIndent(st, "", "  ")
	if err != nil {
		return err
	}
	tmp := filepath.Join(filepath.Dir(path), "."+filepath.Base(path)+".tmp")
	if err := os.WriteFile(tmp, b, 0o644); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

// ---------- probe orchestration ----------

// RunReport captures one measured request.
type RunReport struct {
	Aborted         bool      `json:"aborted"`
	GeneratedTok    int       `json:"generated_tok"`
	StopType        string    `json:"stop_type,omitempty"`
	ProcessedTok    int       `json:"processed_tok"`
	CachedTok       int       `json:"cached_tok"`
	TotalPromptTok  int       `json:"total_prompt_tok"`
	FracOfSlotCtx   float64   `json:"frac_of_slot_ctx"`
	FracOfPromptTok float64   `json:"frac_of_prompt_tok"`
	SlotAfter       *SlotInfo `json:"slot_after,omitempty"`
	Err             string    `json:"err,omitempty"`
}

// ProbeReport is the full pause/resume (or resume-after-restore) report.
type ProbeReport struct {
	Label       string     `json:"label"`
	Slot        int        `json:"slot"`
	Server      string     `json:"server"`
	SlotCtx     int        `json:"slot_ctx"`
	PromptBytes int        `json:"prompt_bytes"`
	Mode        string     `json:"mode"` // "pause_resume" or "save_restore"
	Run1        *RunReport `json:"run1,omitempty"`
	Run2        *RunReport `json:"run2,omitempty"`
	Pass        bool       `json:"pass"`
	PassDetail  string     `json:"pass_detail"`
}

// FillAndResume performs the pause/resume probe: fill the slot (aborting the
// generation after StreamStop tokens), then resend the identical prompt and
// measure how much is reprefilled.
func (s *Server) FillAndResume(ctx context.Context, slot int, label string, targetTokens, streamStop, maxGen, slotCtx int, task string) (*ProbeReport, error) {
	prompt := BuildPrompt(label, targetTokens)
	if task == "long" {
		prompt = LongTaskPrompt(prompt)
	}
	rep := &ProbeReport{Label: label, Slot: slot, Server: s.Base, SlotCtx: slotCtx, PromptBytes: len(prompt), Mode: "pause_resume"}

	req1 := CompletionRequest{Model: "qwen", Prompt: prompt, IDSlot: slot, MaxTokens: maxGen, Temperature: 0.7}
	generated, final, err := s.RunStream(ctx, req1, streamStop)
	r1 := &RunReport{Aborted: final == nil && err == nil, GeneratedTok: generated}
	if final != nil {
		r1.StopType = final.StopType
		r1.ProcessedTok = final.ProcessedTokens()
		r1.CachedTok = final.CachedTokens()
		r1.TotalPromptTok = final.TotalPromptTokens()
	}
	if err != nil {
		r1.Err = err.Error()
	}
	if sa, e := s.SlotSnapshot(slot); e == nil {
		r1.SlotAfter = sa
		if r1.TotalPromptTok == 0 {
			r1.TotalPromptTok = sa.NPromptTokens
		}
		if rep.SlotCtx == 0 {
			rep.SlotCtx = sa.NContext
			slotCtx = sa.NContext
		}
	}
	r1.FracOfSlotCtx = frac(r1.ProcessedTok, slotCtx)
	rep.Run1 = r1

	req2 := CompletionRequest{Model: "qwen", Prompt: prompt, IDSlot: slot, MaxTokens: 1, Temperature: 0.7}
	res, err := s.RunOnce(ctx, req2)
	r2 := &RunReport{}
	if err != nil {
		r2.Err = err.Error()
	} else {
		r2.ProcessedTok = res.ProcessedTokens()
		r2.CachedTok = res.CachedTokens()
		r2.TotalPromptTok = res.TotalPromptTokens()
		r2.StopType = res.StopType
	}
	if sa, e := s.SlotSnapshot(slot); e == nil {
		r2.SlotAfter = sa
		if r2.TotalPromptTok == 0 {
			r2.TotalPromptTok = sa.NPromptTokens
		}
	}
	r2.FracOfSlotCtx = frac(r2.ProcessedTok, slotCtx)
	r2.FracOfPromptTok = frac(r2.ProcessedTok, r2.TotalPromptTok)
	rep.Run2 = r2

	rep.Pass = PauseResumePass(r2.ProcessedTok, slotCtx)
	rep.PassDetail = fmt.Sprintf("resumed processed=%d cached=%d total=%d slot_ctx=%d threshold=5%% (%.0f tok)",
		r2.ProcessedTok, r2.CachedTok, r2.TotalPromptTok, slotCtx, 0.05*float64(slotCtx))
	return rep, nil
}

// Resume measures a single resend of a previously filled (and possibly
// saved/restored) prompt: the save/restore acceptance run.
func (s *Server) Resume(ctx context.Context, slot int, label string, targetTokens, maxGen, slotCtx int, task string) (*ProbeReport, error) {
	prompt := BuildPrompt(label, targetTokens)
	if task == "long" {
		prompt = LongTaskPrompt(prompt)
	}
	rep := &ProbeReport{Label: label, Slot: slot, Server: s.Base, SlotCtx: slotCtx, PromptBytes: len(prompt), Mode: "save_restore"}
	req := CompletionRequest{Model: "qwen", Prompt: prompt, IDSlot: slot, MaxTokens: maxGen, Temperature: 0.7}
	res, err := s.RunOnce(ctx, req)
	r2 := &RunReport{}
	if err != nil {
		r2.Err = err.Error()
	} else {
		r2.ProcessedTok = res.ProcessedTokens()
		r2.CachedTok = res.CachedTokens()
		r2.TotalPromptTok = res.TotalPromptTokens()
		r2.StopType = res.StopType
	}
	if sa, e := s.SlotSnapshot(slot); e == nil {
		r2.SlotAfter = sa
		if r2.TotalPromptTok == 0 {
			r2.TotalPromptTok = sa.NPromptTokens
		}
	}
	r2.FracOfSlotCtx = frac(r2.ProcessedTok, slotCtx)
	r2.FracOfPromptTok = frac(r2.ProcessedTok, r2.TotalPromptTok)
	rep.Run2 = r2
	rep.Pass = SaveRestorePass(r2.ProcessedTok, r2.TotalPromptTok)
	rep.PassDetail = fmt.Sprintf("resumed processed=%d cached=%d total=%d threshold=10%% of prompt tokens (%.0f tok)",
		r2.ProcessedTok, r2.CachedTok, r2.TotalPromptTok, 0.10*float64(r2.TotalPromptTok))
	return rep, nil
}

func frac(a, b int) float64 {
	if b <= 0 {
		return 0
	}
	return float64(a) / float64(b)
}
