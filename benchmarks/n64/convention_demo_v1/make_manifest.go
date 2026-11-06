// Record the blocked candidate and its exact input bindings; never assert
// acceptance from a successful build or an unrelated/unbound emulator run.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"time"
)

func read(path string) []byte {
	b, err := os.ReadFile(path)
	if err != nil {
		panic(err)
	}
	return b
}
func hash(path string) string {
	h := sha256.Sum256(read(path))
	return hex.EncodeToString(h[:])
}
func write(path string, value any) {
	b, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		panic(err)
	}
	if err = os.WriteFile(path, append(b, '\n'), 0644); err != nil {
		panic(err)
	}
}
func main() {
	if len(os.Args) != 4 {
		panic("usage: make_manifest REPO EVIDENCE_DIR RUN_JSON")
	}
	repo, out := os.Args[1], os.Args[2]
	src := filepath.Join(repo, "benchmarks/n64/convention_demo_v1")
	var tokenizer struct {
		Menu  int  `json:"menu_matches"`
		ASCII int  `json:"extra_ascii_matches"`
		Bytes bool `json:"non_english_byte_roundtrip"`
	}
	if err := json.Unmarshal(read(filepath.Join(out, "tokenizer-proof.json")), &tokenizer); err != nil || tokenizer.Menu != 24 || tokenizer.ASCII != 5 || !tokenizer.Bytes {
		panic("missing tokenizer acceptance")
	}
	if !bytes.HasPrefix(read(filepath.Join(out, "host-test.txt")), []byte("PASS HOST:")) {
		panic("missing host acceptance")
	}
	var replay struct {
		Tokens string `json:"token_identity"`
		CRC    string `json:"crc_identity"`
	}
	if err := json.Unmarshal(read(filepath.Join(out, "assets/assets-proof.json")), &replay); err != nil || replay.Tokens != "PASS" || replay.CRC != "PASS" {
		panic("missing replay acceptance")
	}
	g1 := "/Volumes/NVM/Tensor64-Private/working/sco292_l110_historical_256_builds_native_20261101/build_1"
	var baseline struct {
		Source map[string]string `json:"source_sha256"`
	}
	if err := json.Unmarshal(read(filepath.Join(g1, "manifest.json")), &baseline); err != nil {
		panic(err)
	}
	identity := map[string]any{}
	for _, name := range []string{"e2e_core.o", "rsp_scaled_i4.o", "rsp_attention_kv.o", "fsroot/weights.bin"} {
		a, b := filepath.Join(g1, "build/obj", name), filepath.Join(out, "g1/build/obj", name)
		if !bytes.Equal(read(a), read(b)) {
			panic("G1 byte identity failed: " + name)
		}
		identity[name] = map[string]any{"comparison": "PASS", "sha256": hash(b)}
	}
	for _, name := range []string{"benchmarks/n64/e2e_decoder_v1/e2e_core.c", "benchmarks/n64/e2e_decoder_v1/e2e_core.h", "benchmarks/n64/e2e_decoder_v1/main.c"} {
		actual := hash(filepath.Join(repo, name))
		if actual != baseline.Source[name] {
			panic("G1 source identity failed: " + name)
		}
		identity[name] = map[string]any{"comparison": "PASS", "sha256": actual}
	}
	write(filepath.Join(out, "g1-identity.json"), identity)
	scripts := map[string]any{}
	for _, name := range []string{"controller.tsv", "controller_bm1.tsv", "controller_bm9.tsv", "controller_bm24.tsv", "controller_idle.tsv"} {
		scripts[name] = map[string]any{"path": filepath.Join(src, name), "sha256": hash(filepath.Join(src, name))}
	}
	rom := filepath.Join(out, "live/convention_demo.z64")
	info, err := os.Stat(rom)
	if err != nil {
		panic(err)
	}
	manifest := map[string]any{
		"schema": "t64.convention-physical-manifest.v1", "issue": "T-35", "status": "BLOCKED", "ready_for_physical": false,
		"data_status": "UNCLEAN", "residuals": []string{"Historical L110; not convention-trained", "No clean-data claim", "No lockbox training or scoring", "No host-timestamp timing acceptance claim", "Keyboard off; arbitrary-input Engram coverage unimplemented"},
		"rom":         map[string]any{"path": rom, "sha256": hash(rom), "bytes": info.Size(), "context_positions": 256, "backend": "G1 historical L110 / unchanged generation objects and weights"},
		"g1_identity": identity, "controller_scripts": scripts, "evidence_root": out,
		"replay":              map[string]any{"source_manifest": filepath.Join(src, "replay_manifest.json"), "source_manifest_sha256": hash(filepath.Join(src, "replay_manifest.json")), "capture_token_and_crc_identity": "PASS", "proof": filepath.Join(out, "assets/assets-proof.json"), "proof_sha256": hash(filepath.Join(out, "assets/assets-proof.json")), "physical_recorded_tokens": 160},
		"menu_engram_package": map[string]any{"path": filepath.Join(out, "menu_rows.bin"), "sha256": hash(filepath.Join(out, "menu_rows.bin")), "menu_questions": 24, "rows": 4915, "bytes": 432784, "row_bytes_unchanged": true, "console_parity": "BLOCKED"},
		"checks": map[string]any{
			"host_state_and_relay_sanitizers": "PASS", "menu24_tokenization": "PASS", "non_english_byte_roundtrip": "PASS", "generation_object_and_weights_byte_identity": "PASS",
			"all_states_scripted_input":            "PASS on earlier unbound shell only; final live ROM incomplete",
			"three_question_host_ares_token_match": "BLOCKED: first sparse pack mismatched; corrected pack resets before commits",
			"attract_30_emulated_minutes":          "NOT RUN; host simulated-clock check is not Ares acceptance",
			"final_rom_memory_high_water":          "UNACCEPTED; corrected candidate resets before backend memory sample",
			"screenshots_each_final_state":         "INCOMPLETE: title, intro, replay, menu, live entry captured; no accepted final return/live tokens",
		},
		"rdram_limit_bytes": 8357228, "historical_rejected_run_rdram_high_water_bytes": 7644256,
		"physical_actions_performed": false, "gpu_used": false, "keyboard_mode": "degraded / off",
		"blocker": "Two Ares attempts reset during live prefill with the complete fixed-menu Engram pack; zero commits. No CPU exception captured. Stop threshold reached; no further live retries in this run.",
		"resume":  "Capture the assertion/abort/RSP failure location before changing the adapter; preserve G1 core/RSP objects and weights. Then rerun BM-001 parity before BM-009/BM-024 and the Ares soak.",
	}
	write(filepath.Join(src, "PHYSICAL_MANIFEST.json"), manifest)
	write(filepath.Join(out, "PHYSICAL_MANIFEST.json"), manifest)
	var run struct {
		StartedAt time.Time `json:"startedAt"`
	}
	if err := json.Unmarshal(read(os.Args[3]), &run); err != nil || run.StartedAt.IsZero() {
		panic("invalid run start")
	}
	elapsed := time.Since(run.StartedAt).Seconds()
	write(filepath.Join(out, "wall-time.json"), map[string]any{"elapsed_seconds_at_receipt": elapsed, "source": "Paperclip run startedAt to manifest generation; includes active work and emulator waits"})
	fmt.Printf("Blocked candidate manifest saved; G1 object/weights/source identity PASS; ROM %d bytes; wall %.1f minutes\n", info.Size(), elapsed/60)
}
