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
