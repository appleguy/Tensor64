// SC64 runner MCP bridge. The single tool accepts no arguments.
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
)

type request struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params"`
}
type call struct {
	Name      string                     `json:"name"`
	Arguments map[string]json.RawMessage `json:"arguments"`
}

func main() {
	in := bufio.NewScanner(os.Stdin)
	in.Buffer(make([]byte, 4096), 1024*1024)
	out := bufio.NewWriter(os.Stdout)
	used := false
	for in.Scan() {
		var q request
		if json.Unmarshal(in.Bytes(), &q) != nil || len(q.ID) == 0 {
			continue
		}
		var result any
		switch q.Method {
		case "initialize":
			result = map[string]any{"protocolVersion": "2025-03-26", "capabilities": map[string]any{"tools": map[string]any{}}, "serverInfo": map[string]string{"name": "sc64", "version": "1"}}
		case "ping":
			result = map[string]any{}
		case "tools/list":
			result = map[string]any{"tools": []any{map[string]any{"name": "sc64-run", "description": "Run the pinned G3 SC64 pilot once, never retry on failure.", "inputSchema": map[string]any{"type": "object", "properties": map[string]any{}, "additionalProperties": false}}}}
		case "tools/call":
			var c call
			if json.Unmarshal(q.Params, &c) != nil || c.Name != "sc64-run" || len(c.Arguments) != 0 {
				result = map[string]any{"isError": true, "content": []any{map[string]string{"type": "text", "text": "Blocked: unknown tool or arguments"}}}
				break
			}
			if used {
				result = map[string]any{"isError": true, "content": []any{map[string]string{"type": "text", "text": "Blocked: trial already attempted; no automatic retry"}}}
				break
			}
			used = true
			cmd := exec.Command("/usr/bin/python3", "/Volumes/NVM/AI_Coding_Projects/Tensor64/scripts/sc64_run_g3_pilot.py")
			b, err := cmd.CombinedOutput()
			msg := string(b)
			if len(msg) > 8192 {
				msg = msg[:8192] + "\n[output truncated]"
			}
			result = map[string]any{"isError": err != nil, "content": []any{map[string]string{"type": "text", "text": msg}}}
		default:
			fmt.Fprintf(out, "{\"jsonrpc\":\"2.0\",\"id\":%s,\"error\":{\"code\":-32601,\"message\":\"method not found\"}}\n", q.ID)
			out.Flush()
			continue
		}
		b, err := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": q.ID, "result": result})
		if err == nil {
			fmt.Fprintln(out, string(b))
			out.Flush()
		}
	}
}
