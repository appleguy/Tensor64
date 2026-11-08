package factory

import (
	"bufio"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
)

// ClassifyNARAttempt treats only a complete journal with an explicit terminal
// error and no start request as a known no-effect refusal. Missing, truncated,
// malformed, nonterminal or started journals stay unknown. Raw artifacts are
// never moved or edited.
func ClassifyNARAttempt(callDir string) (string, error) {
	if _, err := os.Stat(filepath.Join(callDir, "receipt.json")); err == nil {
		return "completed", nil
	} else if !errors.Is(err, os.ErrNotExist) {
		return "", err
	}
	if held, err := knownLocalHeld(callDir); err != nil {
		return "", err
	} else if held {
		return "local_retry_held", nil
	}
	f, err := os.Open(filepath.Join(callDir, "nar-receipt", "receipt.jsonl"))
	if errors.Is(err, os.ErrNotExist) {
		return "unknown_effect", nil
	}
	if err != nil {
		return "", err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return "", err
	}
	if info.Size() == 0 {
		return "unknown_effect", nil
	}
	tail := make([]byte, 1)
	if _, err = f.ReadAt(tail, info.Size()-1); err != nil {
		return "", err
	}
	if tail[0] != '\n' {
		return "unknown_effect", nil
	}
	scan := bufio.NewScanner(f)
	scan.Buffer(make([]byte, 4096), 16<<20)
	rows := 0
	firstManifest := false
	started := false
	lastPhase := ""
	lastMessage := ""
	lastThreadID := json.RawMessage(nil)
	lastReplayed := false
	for scan.Scan() {
		var row struct {
			Phase    string          `json:"phase"`
			Method   string          `json:"method"`
			Message  string          `json:"message"`
			ThreadID json.RawMessage `json:"threadId"`
			Replayed bool            `json:"replayed"`
			Event    struct {
				EventType string `json:"eventType"`
			} `json:"event"`
		}
		if json.Unmarshal(scan.Bytes(), &row) != nil {
			return "unknown_effect", nil
		}
		if rows == 0 {
			firstManifest = row.Phase == "manifest"
		}
		rows++
		if strings.HasPrefix(row.Method, "thread/") || strings.HasPrefix(row.Method, "turn/") || strings.HasPrefix(row.Phase, "turn/start") || strings.HasPrefix(row.Phase, "thread/start") || strings.HasPrefix(row.Event.EventType, "turn.") || strings.HasPrefix(row.Event.EventType, "thread.") {
			started = true
		}
		lastPhase, lastMessage, lastThreadID, lastReplayed = row.Phase, row.Message, row.ThreadID, row.Replayed
	}
	if err := scan.Err(); err != nil {
		return "", err
	}
	if firstManifest && rows > 1 && !started && !lastReplayed && lastPhase == "error" && strings.TrimSpace(lastMessage) != "" && (len(lastThreadID) == 0 || string(lastThreadID) == "null" || string(lastThreadID) == `""`) {
		return "refused_before_start", nil
	}
	return "unknown_effect", nil
}
