package factory

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestNARReceiptFinalOnly(t *testing.T) {
	path := filepath.Join(t.TempDir(), "receipt.jsonl")
	body := `{"phase":"event","event":{"eventType":"item.delta","payload":{"kind":"agentMessage","channel":"final","text":"partial"}}}
{"phase":"event","event":{"eventType":"item.completed","payload":{"kind":"agentMessage","channel":"analysis","text":"secret reasoning"}}}
{"phase":"event","event":{"eventType":"item.completed","payload":{"kind":"agentMessage","channel":"final","text":"{\"records\":[]}"}}}
`
	if err := os.WriteFile(path, []byte(body), 0600); err != nil {
		t.Fatal(err)
	}
	got, err := narFinal(path)
	if err != nil || got != `{"records":[]}` {
		t.Fatalf("final %q: %v", got, err)
	}
	if err := os.WriteFile(path, []byte(body+strings.Split(body, "\n")[2]+"\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := narFinal(path); err == nil {
		t.Fatal("multiple completed finals accepted")
	}
}
func TestNARRejectsUnavailableQwenBeforeCall(t *testing.T) {
	req := ModelRequest{Model: "native-fleet/qwen@qwen3.8-27b-3090", Route: "native-fleet/qwen", Family: "qwen", Role: "author", AuthorFamily: "qwen", Prompt: "p", WorkingDirectory: "/tmp/untrusted", SchemaPath: "/tmp/s", ResponsePath: "/tmp/r", FreshContext: true, DynamicToolsDisabled: true, WebSearchDisabled: true, ReadOnlySandbox: true}
	_, err := (StandaloneNAR{}).Invoke(t.Context(), req)
	if err == nil || !strings.Contains(err.Error(), "Qwen transport unavailable") {
		t.Fatalf("%v", err)
	}
}

func TestClassifyNARAttemptRequiresTerminalRefusalBeforeStart(t *testing.T) {
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "nar-receipt"), 0700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "nar-receipt", "receipt.jsonl")
	manifest := `{"phase":"manifest"}` + "\n"
	errorRow := `{"phase":"error","message":"Remote Control not connected; standalone start refused","threadId":null}` + "\n"
	tests := []struct{ name, body, want string }{
		{"refused", manifest + `{"phase":"send-attempt","method":"initialize"}` + "\n" + errorRow, "refused_before_start"},
		{"turn started", manifest + `{"phase":"send-attempt","method":"turn/start"}` + "\n" + errorRow, "unknown_effect"},
		{"thread started", manifest + `{"phase":"send-attempt","method":"thread/start"}` + "\n" + errorRow, "unknown_effect"},
		{"truncated", manifest + strings.TrimSpace(errorRow), "unknown_effect"},
		{"nonterminal", manifest + `{"phase":"send-attempt","method":"initialize"}` + "\n", "unknown_effect"},
		{"replayed", manifest + `{"phase":"error","message":"refused","replayed":true}` + "\n", "unknown_effect"},
		{"event-started", manifest + `{"phase":"event","event":{"eventType":"turn.started"}}` + "\n" + errorRow, "unknown_effect"},
		{"malformed", manifest + "{broken\n" + errorRow, "unknown_effect"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := os.WriteFile(path, []byte(tt.body), 0600); err != nil {
				t.Fatal(err)
			}
			got, err := ClassifyNARAttempt(dir)
			if err != nil || got != tt.want {
				t.Fatalf("got %q %v want %q", got, err, tt.want)
			}
		})
	}
}

func TestRefusedRetryUsesDistinctBoundedSiblings(t *testing.T) {
	p, err := nextRefusedAttempt("/x/calls/critic-v1")
	if err != nil || p != "/x/calls/critic-v1-refused-retry-001" {
		t.Fatal(p, err)
	}
	p, err = nextRefusedAttempt(p)
	if err != nil || p != "/x/calls/critic-v1-refused-retry-002" {
		t.Fatal(p, err)
	}
	if _, err = nextRefusedAttempt("/x/calls/critic-v1-refused-retry-999"); err == nil {
		t.Fatal("missing retry cap")
	}
}
func TestUnknownIntentsExcludeOnlyProvenRefusals(t *testing.T) {
	root := t.TempDir()
	for _, name := range []string{"refused", "started"} {
		dir := filepath.Join(root, name)
		if err := os.MkdirAll(filepath.Join(dir, "nar-receipt"), 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "intent.json"), []byte("{}"), 0600); err != nil {
			t.Fatal(err)
		}
		body := `{"phase":"manifest"}` + "\n"
		if name == "started" {
			body += `{"phase":"send-attempt","method":"turn/start"}` + "\n"
		}
		body += `{"phase":"error","message":"refused","threadId":null}` + "\n"
		if err := os.WriteFile(filepath.Join(dir, "nar-receipt", "receipt.jsonl"), []byte(body), 0600); err != nil {
			t.Fatal(err)
		}
	}
	rows, err := unknownCallIntents(root)
	if err != nil || len(rows) != 1 || rows[0] != filepath.Join(root, "started", "intent.json") {
		t.Fatal(rows, err)
	}
}
