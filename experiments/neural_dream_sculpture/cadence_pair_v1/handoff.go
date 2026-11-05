package main

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"time"
)

func verifyAndManifest() {
	for _, v := range variants {
		if hash(v.ROM) != v.SHA {
			must(fmt.Errorf("ROM hash changed: %s", v.Name))
		}
		a := rows(filepath.Join(out, v.Name, "ares.csv"))
		h := rows(filepath.Join(out, v.Name, "host.csv"))
		period := common["DREAM_UPLOAD_PERIOD"]
		if n, ok := v.Flags["DREAM_UPLOAD_PERIOD"]; ok {
			period = n
		}
		for f := 0; f < 256; f++ {
			want := 0.
			if f == 0 || (v.Name != "texture_disabled" && f%period == 0) {
				want = 1
			}
			if num(a[f][0]) != float64(f) || num(a[f][5]) != want || num(a[f][1]) <= 0 {
				must(fmt.Errorf("invalid telemetry %s frame %d", v.Name, f))
			}
			if f > 0 && (v.Name == "texture_disabled" || v.Name == "model_disabled") && num(h[f][7]) != 0 {
				must(fmt.Errorf("frozen texture changed: %s", v.Name))
			}
			if v.Name == "palette_static" && num(h[f][6]) != 0 {
				must(fmt.Errorf("static palette has nonzero cycle energy"))
			}
		}
	}
	ref := hash(filepath.Join(out, "cadence_1/frames.rgb"))
	for _, v := range []string{"legacy_2d", "baseline_3"} {
		if hash(filepath.Join(out, v, "frames.rgb")) != ref {
			must(fmt.Errorf("phase-matched NCA period3 render differs: %s", v))
		}
	}
	d := filepath.Join(out, "cadence_4")
	command(d, "host_replay", time.Minute, filepath.Join(d, "host"), filepath.Join(d, "host_replay.csv"), filepath.Join(d, "host_replay.rgb"))
	if hash(filepath.Join(d, "host_replay.rgb")) != hash(filepath.Join(d, "frames.rgb")) {
		must(fmt.Errorf("host replay pixels differ"))
	}
	b := command(d, "ares_replay", time.Minute, filepath.Join(out, "ares_cpu"), filepath.Join(d, "cadence_4.z64"), fmt.Sprintf("%d", variants[8].Address))
	start := bytes.Index(b, []byte("frame,frame_ticks,"))
	if start < 0 || string(b[start:]) != read(filepath.Join(d, "ares.csv")) {
		must(fmt.Errorf("Ares CP0 replay differs"))
	}
	command(out, "host_arch", time.Minute, "file", filepath.Join(d, "host"))
	command(out, "host_disassembly", time.Minute, "otool", "-tv", filepath.Join(d, "host"))
	command(out, "rom_disassembly", time.Minute, filepath.Join(os.Getenv("HOME"), ".local/share/n64-toolchain/bin/mips64-elf-objdump"), "-d", filepath.Join(d, "obj/cadence_4.elf"))
	var controls []map[string]any
	var pairs []map[string]any
	for _, v := range variants {
		full := map[string]int{}
		for k, n := range common {
			full[k] = n
		}
		for k, n := range v.Flags {
			full[k] = n
		}
		controls = append(controls, map[string]any{"id": v.Name, "rom": v.ROM, "sha256": v.SHA, "flags": full, "new_physical_fps": nil})
		if v.Name != "baseline_3" {
			pairs = append(pairs, map[string]any{"a": "baseline_3", "b": v.Name, "order": []string{"A", "B", "A", "B"}, "same_seed_phase": .23, "same_frame_timeline": true})
		}
	}
	manifest := map[string]any{"schema": "dream-cadence-physical/v1", "status": "PLANNED_ONLY", "run_permitted_by_this_issue": false, "console_access_performed": false, "evidence_directory": out, "source": "../main.c via run.go anchor-checked transformation", "controls": controls, "pairs": pairs, "frame_window": map[string]any{"first": 0, "last": 255, "after_window": "ROM holds with interrupts enabled; no sustained-rate claim", "usb_profile_markers": []int{120, 240}, "measurement": "compare matched marker interval 120 to 240; preserve raw capture"}, "future_session_requirements": []string{"Separate authorized physical session with fresh shared SC64 admission", "Read back and verify each exact ROM SHA before capture", "Use identical alternating pair timeline; keep failed runs", "Preserve raw USB capture privately and distinguish USB marker FPS from VI/HDMI", "No physical FPS assigned to these new ROMs"}}
	js(filepath.Join(sourceDir, "physical_manifest.json"), manifest)
	js(filepath.Join(out, "verification.json"), map[string]any{"roms_hashed": len(variants), "ares_frames_per_variant": 256, "host_frames_per_variant": 256, "upload_schedules_verified": true, "frozen_controls_verified": true, "palette_static_zero_energy": true, "legacy_baseline3_and_cadence1_host_pixels_identical": true, "cadence4_host_replay_pixels_identical": true, "cadence4_ares_replay_cp0_identical": true, "cadence4_rom_rebuild_identical": true, "rendered_ares_qualification": "NOT AVAILABLE: CPU-only RDP triangle handlers are empty"})
	write(filepath.Join(out, "EVIDENCE.md"), []byte("Durable T-32 evidence. Keep this group together. Each variant directory contains ROM/ELF, compiler commands and logs, 256-frame host RGB/video and CSVs, original Ares stdout/stderr, parsed CP0 counters, and paired perceptual CSV. Top-level hashes map the evidence. Raw RGB files and replay files are intentional reproducibility evidence, not scratch. The strip is a HOST approximation, not N64 or Ares video. Ares GPU acceleration was disabled; triangle rendering and asynchronous RDP upload execution are not measured. No physical-console session was run. Failures from SDK environment setup, missing drawtext and initial stdout parsing are retained with attempt-suffixed logs.\n"))
}
