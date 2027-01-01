#!/usr/bin/env python3
"""Run the checked Q8 entry point on the Mac Pro using existing files in place.

Use the same arguments as run_q8_capture.py with absolute Mac paths. The
operator owns capture and restore. Replay reads files and opens no hardware.
Keep the operator checkout, transport, hold, reservation and lock in place.
Use the same T64_Q8_REVISION for capture and restore to pin a reviewed commit
while other fixtures are developed. Compatible pins run their own launcher
from Git when the working tree has moved. Replay defaults to local sources.
"""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

LAUNCHER = "scripts/run_q8_mac.py"
ROOT = Path(__file__).resolve().parents[1]
OPERATOR = "/Users/tech/T64-build/scan32-v4"
MAC_SC64_LOCK = "/Volumes/NVM/agent-work/tensor64-sc64-supervisor.lock"
REUSE_LAYOUT = Path("/Volumes/sNVM/agent-work/t64-kernels/reuse-layout.json")
SOURCES = {
    "verify_q8_band": "benchmarks/n64/tinybrain/verify_q8_band.py",
    "sc64_trace": "codesign/event_sim/sc64_trace.py",
    "q8_pi_log": "scripts/q8_pi_log.py",
    "q8_sd_log": "scripts/q8_sd_log.py",
    "q8_sd_duo": "scripts/q8_sd_duo.py",
    "q8_sd_place": "scripts/q8_sd_place.py",
    "q8_sd_engine": "scripts/q8_sd_engine.py",
    "q8_sd_stream": "scripts/q8_sd_stream.py",
    "q8_sd_restart": "scripts/q8_sd_restart.py",
    "q8_pipe_log": "scripts/q8_pipe_log.py",
    "q8_scope_log": "scripts/q8_scope_log.py",
    "q8_projection_log": "scripts/q8_projection_log.py",
    "q8_mixed_log": "scripts/q8_mixed_log.py",
    "sc64_joint_log": "scripts/sc64_joint_log.py",
    "sc64_placement_log": "scripts/sc64_placement_log.py",
    "sc64_wide_log": "scripts/sc64_wide_log.py",
    "sc64_combine_log": "scripts/sc64_combine_log.py",
    "sc64_crossing_log": "scripts/sc64_crossing_log.py",
    "sc64_issue_log": "scripts/sc64_issue_log.py",
    "sol5_submit_log": "scripts/sol5_submit_log.py",
    "v6_attention_log": "scripts/v6_attention_log.py",
    "v6_attention_append_log": "scripts/v6_attention_append_log.py",
    "v6_position_append_log": "scripts/v6_position_append_log.py",
    "v6_consumer_log": "scripts/v6_consumer_log.py",
    "v6_consumer_pi_log": "scripts/v6_consumer_pi_log.py",
    "v6_consumer_stream_log": "scripts/v6_consumer_stream_log.py",
    "v6_bank_pi_log": "scripts/v6_bank_pi_log.py",
    "v6_scale_real_log": "scripts/v6_scale_real_log.py",
    "v6_prefill_pair_log": "scripts/v6_prefill_pair_log.py",
    "v6_signed_pi_log": "scripts/v6_signed_pi_log.py",
    "v6_head_pipeline_log": "scripts/v6_head_pipeline_log.py",
    "v6_body_scale_log": "scripts/v6_body_scale_log.py",
    "v6_value_q8_log": "scripts/v6_value_q8_log.py",
    "v6_value_pipeline_log": "scripts/v6_value_pipeline_log.py",
    "v6_value_rsp_log": "scripts/v6_value_rsp_log.py",
    "v6_activation_carry_log": "scripts/v6_activation_carry_log.py",
    "v6_split_checkpoint_log": "scripts/v6_split_checkpoint_log.py",
    "v6_gate48_log": "scripts/v6_gate48_log.py",
    "v6_k3_stripe_log": "scripts/v6_k3_stripe_log.py",
    "v6_qkv_train_log": "scripts/v6_qkv_train_log.py",
    "v6_qkv_owned_log": "scripts/v6_qkv_owned_log.py",
    "v6_qkv_layer_log": "scripts/v6_qkv_layer_log.py",
    "v6_qkv_context_log": "scripts/v6_qkv_context_log.py",
    "v6_logical_order_log": "scripts/v6_logical_order_log.py",
    "haidass_acc_log": "scripts/haidass_acc_log.py",
    "v6_early_router_log": "scripts/v6_early_router_log.py",
    "haidass_acc_family_log": "scripts/haidass_acc_family_log.py",
    "haidass_acc_active_log": "scripts/haidass_acc_active_log.py",
    "haidass_qkv_reuse_log": "scripts/haidass_qkv_reuse_log.py",
    "haidass_row_pair_log": "scripts/haidass_row_pair_log.py",
    "haidass_gate_sweep_log": "scripts/haidass_gate_sweep_log.py",
    "haidass_consecutive_gate_log": "scripts/haidass_consecutive_gate_log.py",
    "haidass_pi_reissue_log": "scripts/haidass_pi_reissue_log.py",
    "haidass_vocab_window_log": "scripts/haidass_vocab_window_log.py",
    "haidass_vocab_pipeline_log": "scripts/haidass_vocab_pipeline_log.py",
    "haidass_vocab_sum_log": "scripts/haidass_vocab_sum_log.py",
    "haidass_h6_window_log": "scripts/haidass_h6_window_log.py",
    "v6_head_stream_log": "scripts/v6_head_stream_log.py",
    "v6_head_signed_stream_log": "scripts/v6_head_signed_stream_log.py",
    "v6_head_sd_log": "scripts/v6_head_sd_log.py",
    "tinybrain_inventory_log": "scripts/tinybrain_inventory_log.py",
    "tinybrain_fast_close_log": "scripts/tinybrain_fast_close_log.py",
    "tinybrain_q4_bands_log": "scripts/tinybrain_q4_bands_log.py",
    "tinybrain_staging_log": "scripts/tinybrain_staging_log.py",
    "tinybrain_answer_log": "scripts/tinybrain_answer_log.py",
    "tinybrain_sd_trace_log": "scripts/tinybrain_sd_trace_log.py",
    "tinybrain_token_trace_log": "scripts/tinybrain_token_trace_log.py",
    "v6_grouped_checkpoint_log": "benchmarks/n64/v6_grouped_checkpoint/check_receipt.py",
    "v6_output_checkpoint_log": "benchmarks/n64/v6_grouped_checkpoint/output/v6_output_checkpoint_log.py",
    "tinybrain_pi_tight_log": "benchmarks/n64/tinybrain_pi_tight/check_receipt.py",
    "tinybrain_pi_packed_log": "benchmarks/n64/tinybrain_pi_tight/packed_receipt.py",
    "tinybrain_packed_timed_log": "benchmarks/n64/tinybrain_packed_timed/check_receipt.py",
    "tinybrain_q4_issue_log": "benchmarks/n64/tinybrain_packed_kernels/q4_issue_receipt.py",
    "tinybrain_staged_log": "benchmarks/n64/tinybrain_packed_timed/staged_receipt.py",
    "tinybrain_share_log": "benchmarks/n64/tinybrain_packed_timed/share_receipt.py",
    "tinybrain_pair_log": "benchmarks/n64/tinybrain_packed_timed/pair_receipt.py",
    "tinybrain_staged_native_log": "benchmarks/n64/tinybrain_staged_native/receipt.py",
    "tinybrain_staged_direct_log": "benchmarks/n64/tinybrain_staged_native/direct_receipt.py",
    "tinybrain_staged_mixed_log": "benchmarks/n64/tinybrain_staged_native/mixed_receipt.py",
    "tinybrain_staged_mixed_direct_log": "benchmarks/n64/tinybrain_staged_native/mixed_direct_receipt.py",
    "tinybrain_staged_mixed_trace_log": "benchmarks/n64/tinybrain_staged_native/mixed_trace_receipt.py",
    "tinybrain_staged_mixed_head_log": "benchmarks/n64/tinybrain_staged_native/projection_receipt.py",
    "tinybrain_staged_mixed_all_log": "benchmarks/n64/tinybrain_staged_native/all_receipt.py",
    "tinybrain_staged_three_log": "benchmarks/n64/tinybrain_staged_native/three_receipt.py",
    "tinybrain_staged_resident_log": "benchmarks/n64/tinybrain_staged_native/resident_receipt.py",
    "tinybrain_staged_resident_attention_log": "benchmarks/n64/tinybrain_staged_native/resident_attention_receipt.py",
    "tinybrain_live_slots_log": "benchmarks/n64/tinybrain_staged_native/live_slots_receipt.py",
    "tinybrain_fixed_slots_log": "benchmarks/n64/tinybrain_staged_native/fixed_slots_receipt.py",
    "tinybrain_joint_guest_log": "benchmarks/n64/tinybrain_staged_native/joint_receipt.py",
    "tinybrain_joint_placement_log": "benchmarks/n64/tinybrain_staged_native/joint_placement_receipt.py",
    "tinybrain_joint_attention_log": "benchmarks/n64/tinybrain_staged_native/joint_attention_receipt.py",
    "tinybrain_joint_ring_log": "benchmarks/n64/tinybrain_staged_native/joint_ring_receipt.py",
    "tinybrain_joint_mixed_issue_log": "benchmarks/n64/tinybrain_staged_native/mixed_issue_receipt.py",
    "tinybrain_joint_session_log": "benchmarks/n64/tinybrain_staged_native/joint_session_receipt.py",
    "tinybrain_joint_whole_v6_log": "benchmarks/n64/tinybrain_staged_native/joint_whole_v6_receipt.py",
    "tinybrain_activation_choice_log": "benchmarks/n64/tinybrain_packed_kernels/activation_choice.py",
    "tinybrain_qw_handoff_log": "benchmarks/n64/tinybrain_staged_native/qw_handoff_receipt.py",
    "tinybrain_cpu_profile_log": "benchmarks/n64/tinybrain_staged_native/cpu_profile_receipt.py",
    "tinybrain_cpu_window_log": "benchmarks/n64/tinybrain_staged_native/cpu_window_receipt.py",
    "down_request16_receipt": "benchmarks/n64/tinybrain_staged_native/down_request16_receipt.py",
    "q6d_resident": "benchmarks/n64/tinybrain_packed_kernels/q6d_resident.py",
    "q6d_observe": "benchmarks/n64/tinybrain_packed_kernels/q6d_observe.py",
    "tinybrain_plan_observation_log": "benchmarks/n64/tinybrain_staged_native/plan_observation.py",
    "tinybrain_ap_log": "benchmarks/n64/tinybrain_packed_kernels/ap_receipt.py",
    "tinybrain_whole_v6_events_log": "benchmarks/n64/tinybrain_staged_native/whole_v6_events_receipt.py",
    "tinybrain_ready_window_log": "benchmarks/n64/tinybrain_staged_native/ready_window_receipt.py",
    "tinybrain_ready_totals_log": "benchmarks/n64/tinybrain_staged_native/ready_totals_receipt.py",
    "tinybrain_whole_v6_cost_log": "benchmarks/n64/tinybrain_staged_native/whole_v6_cost_receipt.py",
    "tinybrain_joint_decision_log": "benchmarks/n64/tinybrain_staged_native/joint_decision_receipt.py",
    "tinybrain_sd_probe_log": "benchmarks/n64/tinybrain_staged_native/sd_probe_receipt.py",
    "tinybrain_sd_concurrent_log": "benchmarks/n64/tinybrain_staged_native/sd_concurrent_receipt.py",
    "tinybrain_sd_sizes_log": "benchmarks/n64/tinybrain_staged_native/sd_sizes_receipt.py",
    "tinybrain_sd_edges_log": "benchmarks/n64/tinybrain_staged_native/sd_edges_receipt.py",
    "tinybrain_sd_fresh_log": "benchmarks/n64/tinybrain_staged_native/sd_fresh_receipt.py",
    "tinybrain_expert_pi_log": "benchmarks/n64/tinybrain_staged_native/expert_pi_receipt.py",
    "tinybrain_expert_list_log": "benchmarks/n64/tinybrain_staged_native/expert_list_receipt.py",
    "tinybrain_joint_cache_log": "benchmarks/n64/tinybrain_staged_native/joint_cache_receipt.py",
    "tinybrain_joint_trace_log": "benchmarks/n64/tinybrain_staged_native/joint_trace_receipt.py",
    "tinybrain_joint_pages_log": "benchmarks/n64/tinybrain_staged_native/joint_pages_receipt.py",
    "tinybrain_down_pages_log": "benchmarks/n64/tinybrain_staged_native/down_pages_receipt.py",
    "tinybrain_down_cache_log": "benchmarks/n64/tinybrain_staged_native/down_cache_receipt.py",
    "tinybrain_scale_cache_log": "benchmarks/n64/tinybrain_staged_native/scale_cache_receipt.py",
    "tinybrain_rolling_cache_log": "benchmarks/n64/tinybrain_staged_native/rolling_cache_receipt.py",
    "tinybrain_joint_strip_log": "benchmarks/n64/tinybrain_staged_native/joint_strip_receipt.py",
    "tinybrain_joint_homes_log": "benchmarks/n64/tinybrain_staged_native/joint_homes_receipt.py",
    "tinybrain_joint_carry_log": "benchmarks/n64/tinybrain_staged_native/joint_carry_receipt.py",
    "tinybrain_joint_fill_log": "benchmarks/n64/tinybrain_staged_native/joint_fill_receipt.py",
    "tinybrain_joint_b10_log": "benchmarks/n64/tinybrain_staged_native/joint_b10_receipt.py",
    "tinybrain_ahead_log": "benchmarks/n64/tinybrain_staged_native/ahead_receipt.py",
    "tinybrain_down_ahead_log": "benchmarks/n64/tinybrain_staged_native/down_ahead_receipt.py",
    "tinybrain_head_pi_log": "benchmarks/n64/tinybrain_staged_native/head_pi_receipt.py",
    "tinybrain_live_resident_log": "benchmarks/n64/tinybrain_staged_native/live_resident_receipt.py",
    "tinybrain_live_cold_log": "benchmarks/n64/tinybrain_staged_native/live_cold_receipt.py",
    "tinybrain_compiled_resident_log": "benchmarks/n64/tinybrain_staged_native/compiled_resident_receipt.py",
    "tinybrain_staged_resident_expert_log": "benchmarks/n64/tinybrain_staged_native/resident_expert_receipt.py",
    "tinybrain_staged_resident_frequency_log": "benchmarks/n64/tinybrain_staged_native/resident_frequency_receipt.py",
    "tinybrain_staged_resident_sigmoid_log": "benchmarks/n64/tinybrain_staged_native/resident_sigmoid_receipt.py",
    "tinybrain_planned_resident_log": "benchmarks/n64/tinybrain_staged_native/planned_resident_receipt.py",
    "tinybrain_staged_resident_follow_log": "benchmarks/n64/tinybrain_staged_native/resident_follow_receipt.py",
    "tinybrain_staged_resident_b10_log": "benchmarks/n64/tinybrain_staged_native/resident_b10_receipt.py",
    "tinybrain_staged_route_log": "benchmarks/n64/tinybrain_staged_native/route_receipt.py",
    "tinybrain_packed_waits_log": "benchmarks/n64/tinybrain_packed_timed/wait_receipt.py",
    "tinybrain_packed_gate_log": "benchmarks/n64/tinybrain_packed_timed/gate_receipt.py",
    "tinybrain_packed_prepare_log": "benchmarks/n64/tinybrain_packed_timed/prepare_receipt.py",
    "tinybrain_packed_expert_log": "benchmarks/n64/tinybrain_packed_timed/expert_receipt.py",
    "tinybrain_sync_log": "benchmarks/n64/tinybrain_packed_timed/sync_receipt.py",
    "tinybrain_sync_expert_log": "benchmarks/n64/tinybrain_packed_timed/sync_expert_receipt.py",
    "tinybrain_fanout_log": "benchmarks/n64/tinybrain_packed_timed/fanout_receipt.py",
    "tinybrain_sync_profile_log": "benchmarks/n64/tinybrain_packed_timed/profile_receipt.py",
    "tinybrain_sync_order_log": "benchmarks/n64/tinybrain_packed_timed/order_receipt.py",
    "tinybrain_sync_pairs_log": "benchmarks/n64/tinybrain_packed_timed/pairs_receipt.py",
    "tinybrain_sync_fold_log": "benchmarks/n64/tinybrain_packed_timed/fold_receipt.py",
    "tinybrain_landing_log": "benchmarks/n64/tinybrain_packed_timed/landing_receipt.py",
    "tinybrain_bound_log": "benchmarks/n64/tinybrain_packed_timed/bound_receipt.py",
    "tinybrain_weights_log": "benchmarks/n64/tinybrain_packed_timed/weights_receipt.py",
    "tinybrain_direct_log": "benchmarks/n64/tinybrain_packed_timed/direct_receipt.py",
    "tinybrain_router_log": "benchmarks/n64/tinybrain_packed_timed/router_receipt.py",
    "tinybrain_swiglu_log": "benchmarks/n64/tinybrain_packed_timed/swiglu_receipt.py",
    "tinybrain_packed_max_log": "benchmarks/n64/tinybrain_packed_timed/max_receipt.py",
    "tinybrain_packed_attention_timed_log": "benchmarks/n64/tinybrain_packed_timed/attention_receipt.py",
    "tinybrain_packed_overlap_log": "benchmarks/n64/tinybrain_packed_timed/overlap_receipt.py",
    "tinybrain_packed_dependent_log": "benchmarks/n64/tinybrain_packed_timed/dependent_receipt.py",
    "tinybrain_packed_cache_log": "benchmarks/n64/tinybrain_packed_timed/cache_receipt.py",
    "tinybrain_packed_control_log": "benchmarks/n64/tinybrain_packed_timed/control_receipt.py",
    "tinybrain_packed_rate_log": "benchmarks/n64/tinybrain_packed_timed/rate_receipt.py",
    "tinybrain_cpu_donors_log": "benchmarks/n64/tinybrain_cpu_donors/check_receipt.py",
    "tinybrain_affine_usb_log": "benchmarks/n64/tinybrain_affine_usb/validate_receipt.py",
    "q8_window_log": "scripts/q8_window_log.py",
    "q8_handoff_log": "scripts/q8_handoff_log.py",
    "q8_issue_log": "scripts/q8_issue_log.py",
    "q8_capture_log": "scripts/q8_capture_log.py",
    "run_q8_capture": "scripts/run_q8_capture.py",
}


def module_program(revision, *, committed=True, extra_sources=None):
    # The console host already has the cart helpers and ROMs. Stream only
    # the Python source modules to the interpreter, with no install.
    sources = [(name, rel, subprocess.check_output(
        ["git", "show", f"{revision}:{rel}"], cwd=ROOT)
        if committed else (ROOT / rel).read_bytes())
        for name, rel in {**SOURCES, **(extra_sources or {})}.items()]
    return f"""import sys, types, pathlib
for name, rel, source in {sources!r}:
    module = sys.modules[name] = types.ModuleType(name)
    module.__file__ = str(pathlib.Path.cwd() / rel)
    exec(compile(source, module.__file__, 'exec'), module.__dict__)
""".encode()


def program(revision, *, committed=True, cold=False):
    extra = {"sc64_cold_idle": "scripts/sc64_cold_idle.py"} if cold else None
    return module_program(revision, committed=committed, extra_sources=extra) + (
        ("sys.modules['sc64_cold_idle'].main()\n" if cold else
         f"sys.modules['run_q8_capture'].main(source_revision={revision!r})\n").encode()
    )


def remote_command(args):
    # Keep the Mac hold path used by sc64/n1/run_console.sh. Carry only the
    # caller's own reservation name, never lock descriptors or lease state.
    env = [f"T64_SC64_HOLD_PATH={OPERATOR}/state/cdb3-hold.json",
           f"T64_SC64_LOCK_PATH={MAC_SC64_LOCK}"]
    name = os.environ.get("T64_SC64_RESERVATION_NAME")
    if name:
        env.append("T64_SC64_RESERVATION_NAME=" + name)
    return shlex.join(["env", *env, "python3", "-B", "-", *args])


def main(args):
    pin = os.environ.get("T64_Q8_REVISION")
    revision = subprocess.check_output(["git", "rev-parse", "--verify", "--end-of-options",
                                        (pin or "HEAD") + "^{commit}"], cwd=ROOT, text=True).strip()
    if pin:
        try:
            subprocess.run(["git", "diff", "--exit-code", "--quiet", revision, "--",
                            LAUNCHER], cwd=ROOT, check=True)
        except subprocess.CalledProcessError as error:
            if error.returncode != 1:
                raise
            source = subprocess.check_output(["git", "show", f"{revision}:{LAUNCHER}"], cwd=ROOT)
            namespace = {"__file__": str(ROOT / LAUNCHER), "__name__": "_q8_pinned_launcher"}
            exec(compile(source, namespace["__file__"], "exec"), namespace)
            pinned_launch = namespace.get("_launch")
            if pinned_launch is None:
                raise SystemExit("this older pin requires its exact working-tree launcher")
            namespace["remote_command"] = remote_command
            return pinned_launch(args, revision, committed=True)
    return _launch(args, revision, committed=bool(pin) or not args or args[0] != "replay")


def reuse_arguments(args, layout):
    keys = ("mark_address", "mark_bytes")
    if "--reuse-mailbox" not in args:
        return [*args, "--reuse-layout-data", json.dumps({key: layout[key] for key in keys})]
    if args[0] != "capture" or args.count("--reuse-mailbox") != 1:
        raise ValueError("--reuse-mailbox is only supported once with capture")
    index = args.index("--reuse-mailbox")
    address, encoded = json.loads(Path(args[index + 1]).read_text())["header"]
    keys += ("mailbox_address", "mailbox_bytes", "runtime_rom_bytes", "runtime_rom_zhash")
    if "runtime_roms" in layout:
        keys += ("runtime_roms",)
    mailbox_address, length = layout["mailbox_address"], layout["mailbox_bytes"]
    start = mailbox_address - address
    data = bytes.fromhex(encoded)
    if not 0 <= start < start + length <= len(data):
        raise ValueError("source header does not contain the entire Runtime2 mailbox")
    return [*args[:index], *args[index + 2:],
            "--reuse-layout-data", json.dumps({key: layout[key] for key in keys}),
            "--reuse-mailbox-data", data[start:start + length].hex()]


def _launch(args, revision, *, committed):
    if not args or args[0] not in ("replay", "capture", "restore", "cold-restore"):
        raise SystemExit("expected replay, capture, restore, or cold-restore")
    if args[0] == "capture" and len(args) > 1 and args[1] in {
        "tinybrain-paths", "tinybrain-inventory", "tinybrain-staging", "tinybrain-stage-fast", "tinybrain-fast-close",
        "tinybrain-q4-bands", "tinybrain-answer", "tinybrain-answer-fast", "tinybrain-answer-q4",
        "tinybrain-answer-serial", "tinybrain-answer-overlap", "tinybrain-sd-trace", "tinybrain-token-trace",
    }:
        raise SystemExit("capture refused: legacy SDK SD path is outside staged PWD0 admission")
    if args[0] == "capture" and len(args) > 1 and args[1] in {
        "tinybrain-packed-rate", "tinybrain-sync-profile",
        "tinybrain-packed-expert", "tinybrain-packed-expert-half",
        "tinybrain-packed-expert-cache", "tinybrain-packed-expert-half-cache",
    }:
        raise SystemExit("capture refused: fixture uses PWD4; project requires PWD0")
    if args[0] == "replay" and "-" in args:
        raise SystemExit("provide a log path on the Mac Pro")
    if committed and not os.environ.get("T64_Q8_REVISION"):
        # Unpinned capture and restore use HEAD, including its launcher.
        subprocess.run(["git", "diff", "--exit-code", "--quiet", revision, "--",
                        LAUNCHER], cwd=ROOT, check=True)
    cold = args[0] == "cold-restore"
    if (args[0] in ("capture", "restore")
            and os.environ.get("T64_SC64_RESERVATION_NAME") == "t64-gateware"):
        layout = json.loads(REUSE_LAYOUT.read_text())
        registry = REUSE_LAYOUT.with_name("reuse-roms.jsonl")
        if "--reuse-mailbox" in args and registry.is_file():
            pairs = []
            for line in registry.read_text().splitlines():
                length, digest, manifest = json.loads(line)
                entry = json.loads(registry.with_name(manifest).read_text())
                fields = ("layout", "mark_address", "mark_bytes", "mailbox_address", "mailbox_bytes")
                if any(entry[key] != layout[key] for key in fields):
                    raise ValueError("registered reuse ROM uses another mailbox or mark layout")
                if (length, digest) != (entry["runtime_rom_bytes"], entry["runtime_rom_zhash"]):
                    raise ValueError("registered reuse ROM disagrees with its manifest")
                pairs.append([length, digest])
            layout["runtime_roms"] = pairs
        args = reuse_arguments(args, layout)
    return subprocess.run(["fleet-ssh", "-C", OPERATOR, "mac.local", remote_command(args[1:] if cold else args)],
                          input=program(revision, committed=committed, cold=cold)).returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
