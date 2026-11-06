// kvslot drives slot-level KV cache save/restore and OpenCode session
// interrupts for the SCO-675 pausable/resumable Qwen pool.
//
// Subcommands:
//
//	slots      dump /slots state (evidence capture)
//	probe      fill slot + abort + resend; measures pause/resume prefix reuse
//	fill       fill slot only (first half of a save/restore cycle)
//	resume     resend a previously filled prompt (second half after restore)
//	save       POST /slots/{id}?action=save&filename=...
//	restore    POST /slots/{id}?action=restore&filename=...
//	interrupt  OpenCode POST /api/session/{id}/interrupt + record mapping
//	state      show recorded session->slot mappings
//
// All measurement subcommands print a JSON report to stdout.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"time"
)

func main() {
	if len(os.Args) < 2 {
		usage()
		os.Exit(64)
	}
	var err error
	switch os.Args[1] {
	case "slots":
		err = cmdSlots(os.Args[2:])
	case "probe":
		err = cmdProbe(os.Args[2:])
	case "fill":
		err = cmdFill(os.Args[2:])
	case "resume":
		err = cmdResume(os.Args[2:])
	case "save":
		err = cmdSave(os.Args[2:])
	case "restore":
		err = cmdRestore(os.Args[2:])
	case "interrupt":
		err = cmdInterrupt(os.Args[2:])
	case "state":
		err = cmdState(os.Args[2:])
	case "help", "-h", "--help":
		usage()
	default:
		fmt.Fprintln(os.Stderr, "unknown subcommand:", os.Args[1])
		usage()
		os.Exit(64)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func usage() {
	fmt.Fprintln(os.Stderr, `usage: kvslot <subcommand> [flags]
  slots      --server URL
  probe      --server URL --slot N --label L --tokens N [--task long|short] [--stream-stop 8] [--max-gen 2000] [--ctx 102400] [--wait-free 300s]
  fill       --server URL --slot N --label L --tokens N [--task long|short] [--stream-stop 8] [--max-gen 2000] [--wait-free 300s]
  resume     --server URL --slot N --label L --tokens N [--task long|short] [--max-gen 1] [--ctx 102400]
  save       --server URL --slot N --filename NAME
  restore    --server URL --slot N --filename NAME
  interrupt  --opencode URL --password-file PATH --session ID [--card C --slot N] [--state FILE] [--note TEXT]
  state      [--state FILE] [--session ID]`)
}

func printJSON(v any) {
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	_ = enc.Encode(v)
}

func cmdSlots(args []string) error {
	fs := flag.NewFlagSet("slots", flag.ExitOnError)
	server := fs.String("server", "", "llama-server base URL")
	fs.Parse(args)
	if *server == "" {
		return fmt.Errorf("--server required")
	}
	s := NewServer(*server)
	slots, err := s.Slots()
	if err != nil {
		return err
	}
	printJSON(slots)
	return nil
}

func parseProbeFlags(name string, args []string, needWait bool) (server string, slot int, label string, tokens int, task string, streamStop, maxGen, ctx int, wait time.Duration, err error) {
	fs := flag.NewFlagSet(name, flag.ExitOnError)
	serverF := fs.String("server", "", "llama-server base URL")
	slotF := fs.Int("slot", -1, "slot id to pin via id_slot")
	labelF := fs.String("label", "", "prompt label (deterministic prompt; must match across fill/resume)")
	tokensF := fs.Int("tokens", 3000, "approximate prompt token target")
	taskF := fs.String("task", "short", "short|long (long generates for a long time so abort lands mid-generation)")
	streamStopF := fs.Int("stream-stop", 8, "abort after this many generated tokens (0 = run to natural stop)")
	maxGenF := fs.Int("max-gen", 2000, "max_tokens for the fill request")
	ctxF := fs.Int("ctx", 102400, "per-slot context size (for the 5%% threshold)")
	var waitF *string
	if needWait {
		waitF = fs.String("wait-free", "300s", "max wait for the slot to be free")
	}
	fs.Parse(args)
	server = *serverF
	slot = *slotF
	label = *labelF
	tokens = *tokensF
	task = *taskF
	streamStop = *streamStopF
	maxGen = *maxGenF
	ctx = *ctxF
	if server == "" {
		err = fmt.Errorf("--server required")
		return
	}
	if slot < 0 {
		err = fmt.Errorf("--slot required")
		return
	}
	if label == "" {
		err = fmt.Errorf("--label required")
		return
	}
	if needWait {
		wait, err = time.ParseDuration(*waitF)
		if err != nil {
			return
		}
	}
	return
}

func cmdProbe(args []string) error {
	server, slot, label, tokens, task, streamStop, maxGen, ctx, wait, err := parseProbeFlags("probe", args, true)
	if err != nil {
		return err
	}
	s := NewServer(server)
	if err := s.WaitSlotFree(slot, wait); err != nil {
		return err
	}
	rep, err := s.FillAndResume(context.Background(), slot, label, tokens, streamStop, maxGen, ctx, task)
	if err != nil {
		return err
	}
	printJSON(rep)
	if !rep.Pass {
		os.Exit(2)
	}
	return nil
}

func cmdFill(args []string) error {
	server, slot, label, tokens, task, streamStop, maxGen, _, wait, err := parseProbeFlags("fill", args, true)
	if err != nil {
		return err
	}
	s := NewServer(server)
	if err := s.WaitSlotFree(slot, wait); err != nil {
		return err
	}
	prompt := BuildPrompt(label, tokens)
	if task == "long" {
		prompt = LongTaskPrompt(prompt)
	}
	req := CompletionRequest{Model: "qwen", Prompt: prompt, IDSlot: slot, MaxTokens: maxGen, Temperature: 0.7}
	generated, final, err := s.RunStream(context.Background(), req, streamStop)
	r := RunReport{Aborted: final == nil && err == nil, GeneratedTok: generated}
	if final != nil {
		r.StopType = final.StopType
		r.ProcessedTok = final.ProcessedTokens()
		r.CachedTok = final.CachedTokens()
		r.TotalPromptTok = final.TotalPromptTokens()
	}
	if err != nil {
		r.Err = err.Error()
	}
	if sa, e := s.SlotSnapshot(slot); e == nil {
		r.SlotAfter = sa
		if r.TotalPromptTok == 0 {
			r.TotalPromptTok = sa.NPromptTokens
		}
	}
	printJSON(r)
	return nil
}

func cmdResume(args []string) error {
	server, slot, label, tokens, task, _, _, ctx, _, err := parseProbeFlags("resume", args, false)
	if err != nil {
		return err
	}
	s := NewServer(server)
	rep, err := s.Resume(context.Background(), slot, label, tokens, 1, ctx, task)
	if err != nil {
		return err
	}
	printJSON(rep)
	if !rep.Pass {
		os.Exit(2)
	}
	return nil
}

func cmdSave(args []string) error {
	return cmdSlotAction(args, "save")
}

func cmdRestore(args []string) error {
	return cmdSlotAction(args, "restore")
}

func cmdSlotAction(args []string, action string) error {
	fs := flag.NewFlagSet(action, flag.ExitOnError)
	server := fs.String("server", "", "llama-server base URL")
	slot := fs.Int("slot", -1, "slot id")
	filename := fs.String("filename", "", "save file name under --slot-save-path")
	fs.Parse(args)
	if *server == "" || *slot < 0 || *filename == "" {
		return fmt.Errorf("--server, --slot and --filename required")
	}
	s := NewServer(*server)
	status, body, err := s.SlotAction(*slot, action, *filename)
	if err != nil {
		return err
	}
	printJSON(map[string]any{"action": action, "slot": *slot, "filename": *filename, "status": status, "body": body})
	if status != 200 {
		os.Exit(2)
	}
	return nil
}

func cmdInterrupt(args []string) error {
	fs := flag.NewFlagSet("interrupt", flag.ExitOnError)
	opencode := fs.String("opencode", "http://127.0.0.1:19404", "OpenCode base URL")
	passwordFile := fs.String("password-file", "", "file containing the OpenCode API password")
	session := fs.String("session", "", "OpenCode session id (ses_...)")
	card := fs.String("card", "", "card name (e.g. 3090|4090)")
	slot := fs.Int("slot", -1, "llama slot that served the session")
	statePath := fs.String("state", "", "state file path (record written when set)")
	note := fs.String("note", "", "free-form note")
	modelFlag := fs.String("model", "", "explicit model string (overrides lookup)")
	fs.Parse(args)
	if *session == "" || *passwordFile == "" {
		return fmt.Errorf("--session and --password-file required")
	}
	passB, err := os.ReadFile(*passwordFile)
	if err != nil {
		return err
	}
	pass := string(passB)
	// trim trailing newline
	for len(pass) > 0 && (pass[len(pass)-1] == '\n' || pass[len(pass)-1] == '\r') {
		pass = pass[:len(pass)-1]
	}
	oc := NewOpenCode(*opencode, "opencode", pass)
	ctx := context.Background()
	status, body, err := oc.Interrupt(ctx, *session)
	if err != nil {
		return err
	}
	model := ""
	if raw, e := oc.Session(ctx, *session); e == nil {
		model = ModelString(raw)
	}
	if model == "" {
		if raw, e := oc.Messages(ctx, *session); e == nil {
			model = ModelFromMessages(raw)
		}
	}
	if *modelFlag != "" {
		model = *modelFlag
	}
	printJSON(map[string]any{"session": *session, "interrupt_status": status, "interrupt_body": body, "model": model})
	if *statePath != "" {
		st, err := LoadState(*statePath)
		if err != nil {
			return err
		}
		rec := SessionRecord{Session: *session, Model: model, Card: *card, Slot: *slot, Interrupted: time.Now().UTC(), Note: *note}
		st.Upsert(rec)
		if err := st.Save(*statePath); err != nil {
			return err
		}
		printJSON(map[string]any{"state": *statePath, "record": rec})
	}
	if status != 200 && status != 204 {
		os.Exit(2)
	}
	return nil
}

func cmdState(args []string) error {
	fs := flag.NewFlagSet("state", flag.ExitOnError)
	statePath := fs.String("state", "", "state file path")
	session := fs.String("session", "", "only this session")
	fs.Parse(args)
	if *statePath == "" {
		return fmt.Errorf("--state required")
	}
	st, err := LoadState(*statePath)
	if err != nil {
		return err
	}
	if *session != "" {
		rec, ok := st.Records[*session]
		if !ok {
			return fmt.Errorf("no record for %s", *session)
		}
		printJSON(rec)
		return nil
	}
	printJSON(st)
	return nil
}
