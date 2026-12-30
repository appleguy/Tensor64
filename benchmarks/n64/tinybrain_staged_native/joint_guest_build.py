"""Link the joint action consumer through the existing ordinary V8 build chain."""

import argparse
import os
from joint_pages_v8 import options as page_options
import json
from functools import partial
from pathlib import Path
import subprocess

import head_pi_resident_build as head
from resident_frequency_build import edit

build = head.build
HERE = Path(__file__).resolve().parent
TARGET = "tinybrain_joint_guest"


def variant(unit, data, *, abi, actions, grants, placement=None, placement_peer=None, selector=None, replay_phases=4, description=None, **cfg):
    if description is not None:
        cfg["head_policy"] = edit(cfg["head_policy"], "16137953u",
                                  f"{description['head'][0]['lba']}u")
    data = head.variant(unit, data, **cfg)
    if unit.name == "tinybrain.c":
        data = edit(data, "extern void da_begin(unsigned,unsigned,unsigned,unsigned,const void *);\n"
                    "extern void da_release(void);", """extern const void *jv_down(unsigned,unsigned,unsigned,unsigned,unsigned,
    const void *(*)(unsigned,unsigned,unsigned,unsigned,unsigned));
extern void jv_down_release(void);
static const void *jv_fetch_down(unsigned layer,unsigned expert,unsigned row,unsigned cols,unsigned format)
{
    return fetch_projection(layer,V8_DOWN,expert,row,64,cols,format);
}""")
        data = edit(data, """        const void *packet=fetch_projection(layer,role,expert_id,row,64,cols,format);
        if (!packet) goto fault;
        if (down) da_begin(layer,expert_id,row,bytes,packet);""", """        const void *packet=down ? jv_down(layer,expert_id,row,cols,format,jv_fetch_down) :
            fetch_projection(layer,role,expert_id,row,64,cols,format);
        if (!packet) goto fault;""")
        return edit(data, "            da_release();", "            jv_down_release();")
    if unit.name != "native.c":
        return data

    # Keep the ordinary backend and all upstream build transforms.
    data = edit(data, "#define DA_MODE 1u\n" + head.down.STATE + "\n", "")
    first = data.index("    if (da_landing || (da_pending")
    end = data.index("    hp_abort();", first)
    data = data[:first]+data[end:]
    first = data.index("        if ((owner!=(da_pending ? 7u : 5u))")
    end = data.index("        /* The split charges", first)
    data = data[:first]+"""        if ((owner!=5 && owner!=7) || head!=3 || hit || source!=V8C_CART)
            v8c_retain(c,232);
        if (v8c_ahead_join(c,lba,sectors)) v8c_retain(c,232);
"""+data[end:]
    data = edit(data, "    hp_abort();\n    v8c_hp_finish(c);\n    if (da_landing || da_pending) v8c_retain(c,180);",
                "    jv_finish();\n    v8c_hp_finish(c);")
    data = edit(data, "void hp_abort(void);\nstatic inline", "void hp_abort(void), jv_finish(void);\nstatic inline")
    first = data.index("#define AA_TAG ")
    end = data.index("extern enum v8x_result __real_v8x_execute(", first)
    data = data[:first]+"""static const struct v8x_callbacks *aa_original;
static bool aa_read(void *,const struct v8x_batch *,const struct v8x_op *,const void **);
static bool aa_release(void *,const struct v8x_op *);
"""+data[end:]
    data = data.replace("    if (aa_landing || aa_next_op || v8c_ahead_pending()) v8c_retain(&controller,180);",
                        "    jv_finish();")
    data = edit(data, "    if (da_landing || da_pending) v8c_retain(&controller,180);\n", "")
    first = data.index("#define HP_MODE ")
    end = data.index("static void report_ops(", first)
    consumer = (HERE/"joint_guest_consumer.h").read_text().replace('#include "joint_guest.h"', abi)
    runtime = (HERE/"joint_guest_v8.inc").read_text()
    runtime = edit(runtime, "static const struct v8x_callbacks *aa_original;\n", "")
    adapter = f"#define JV_HEAD_RAM {grants}u\n" + cfg["head_policy"] + cfg["down_policy"]
    data = data[:first]+consumer+"\n"+actions+"\n"+adapter+"\n"+runtime+"\n"+data[end:]
    data = edit(data, "        aa_report(end-1);\n        da_report(end-1);\n        hp_report(end-1);",
                "        jv_report(end-1);")
    data = (data.replace("TBPH,", "TBJG,").replace('"TBPH"', '"TBJG"')
            .replace('"tbph28"', '"tbjg28"')
            .replace('"tinybrain_head_pi_active"', f'"{TARGET}"'))

    if placement is not None:
        from joint_placement_v8 import apply
        data = apply(data, placement, selector, replay_phases=replay_phases, peer=placement_peer)
    if description is not None:
        from joint_description_v8 import bind
        data = bind(data, description)
    return data


def configuration(args, *, dense_lbas=None):
    args.head_mode = "active"
    cfg = dict(head.configuration(args), abi=args.abi.read_text(), actions=args.actions.read_text(),
               grants=args.head_grants)
    if bool(args.placement) != bool(args.placement_policy):
        raise ValueError("placement and placement-policy must be supplied together")
    if getattr(args, "checked_lookup", False):
        from mixed_build import deployed_lookup
        build.EXTRA["v8_lookup_generated.h"] = deployed_lookup(checked=True)
    from planned_resident_build import PACKED_HASH
    image = PACKED_HASH
    if getattr(args, "dense_backing", None):
        from dense_sd import binding
        image, dense_lbas = binding(args.dense_backing)
    if dense_lbas is not None:
        if not (args.checked_lookup and args.model_description and args.token_waves
                and args.cold_schedule):
            raise ValueError("dense LBA binding requires the checked lookup, model, cold and warm schedules")
        from description_v8 import bind_dense_lbas
        key = "v8_lookup_generated.h"
        build.EXTRA[key] = bind_dense_lbas(build.EXTRA[key], dense_lbas)
    description = None
    if getattr(args, "model_description", None):
        if not args.placement:
            raise ValueError("model-described resident layout needs checked placement")
        from joint_description_v8 import load as load_description
        description = load_description(args.model_description, build.EXTRA["v8_lookup_generated.h"], image=image)
    if getattr(args, "placement_grant", None) and not args.placement:
        raise ValueError("placement grant requires checked placement")
    if args.placement:
        from joint_placement_v8 import load
        selector = args.placement_policy.read_text()
        if "static inline void mr_choose(" not in selector:
            raise ValueError("placement-policy lacks the producer selector")
        full_peer = getattr(args, "whole_slot_peer", None)
        peer = full_peer or getattr(args, "placement_peer", None)
        bounds = dict(description=description, grant_path=getattr(args, "placement_grant", None),
                      paired=peer is not None)
        cfg.update(placement=load(args.placement, **bounds), selector=selector, description=description)
        if peer is not None:
            cfg["placement_peer"] = load(peer, **bounds)
            if full_peer and any(s.resident_packets for key in ("placement", "placement_peer")
                                 for s in cfg[key].slots):
                raise ValueError("whole-slot peers require complete expert packets")
    return cfg


def options(parser):
    parser.add_argument("--text-placement", type=Path, help="producer-selected exec_down slot")
    parser.add_argument("--kernel-choices", type=Path, help="linked mixed-v6 kernel decisions")
    parser.add_argument("--router-prefill", choices=("control","active","selected"))
    parser.add_argument("--router-prices", type=Path)
    parser.add_argument("--router-confidence", type=Path)
    parser.add_argument("--router-linked", type=Path)
    parser.add_argument("--router-grant", nargs=2, type=lambda s: int(s,0))
    parser.add_argument("--dense-backing", type=Path)
    parser.add_argument("--operator-costs", action="store_true")
    parser.add_argument("--route-cpu", choices=("paired",),
                        help="select an unmeasured ordered CPU router implementation")
    parser.add_argument("--controller-costs", action="store_true")
    parser.add_argument("--sd-exposure", action="store_true")
    parser.add_argument("--observe", action="store_true")
    parser.add_argument("--observe-transition", action="store_true",
                        help="calibrate first warm live bypass pair and first resident head pair")
    parser.add_argument("--cross-chunk", type=Path, default=os.environ.get("T64_CROSS_CHUNK"),
                        help="first-down SD issue edges for b18 OP6")
    parser.add_argument("--q6h-observe", choices=("ordinary", "resident"),
                        default=os.environ.get("T64_Q6H_OBSERVE"),
                        help="compare matched b18 HALF-down activation lifetimes")
    parser.add_argument("--op6-observe", action="store_true",
                        default=os.environ.get("T64_OP6_OBSERVE") == "1",
                        help="observe b18 layer-zero activation and first down transfer")
    parser.add_argument("--observe-ranks", action="store_true",
                        help="record ordered CPU routes during first collection")
    parser.add_argument("--sdk-selection", type=json.loads, help=argparse.SUPPRESS)
    parser.add_argument("--reference-rom", help="report if this build reproduces a measured ROM")
    parser.add_argument("--section-slot", type=json.loads)
    parser.add_argument("--data-slot", type=json.loads, help="unpriced CPU BSS placement")
    parser.add_argument("--whole-run-symbols", help="require this measured final map and ROM")
    parser.add_argument("--b10-exec-offset", type=int, choices=(0, 1024))
    parser.add_argument("--lifecycle", type=Path)
    parser.add_argument("--history-plan", type=Path)
    parser.add_argument("--scout-map", type=Path, help="fresh provisional symbols for a subsequent solve")
    parser.add_argument("--final-map", type=Path, help="symbols after the selected placements have been linked")
    head.options(parser)
    parser.add_argument("--abi", type=Path, required=True)
    parser.add_argument("--model-bounds", action="store_true")
    parser.add_argument("--model-description", type=Path)
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--precision-plan", type=Path)
    precision.add_argument("--precision-scout", action="store_true")
    parser.add_argument("--checked-lookup", action="store_true",
                        help="use the checked deployed manifest row pin")
    parser.add_argument("--scout-head-strip", choices=("stock", "scheduled", "stock-padded"))
    parser.add_argument("--scout-handoffs", action="store_true",
                        help="size the cross-matrix controller before selecting its rows")
    parser.add_argument("--scout-output", action="store_true")
    parser.add_argument("--queue-envelope", type=Path, help="common solver export with eight guarded rolling pages")
    parser.add_argument("--scout-pages", type=Path, help="size controller with the search domain")
    parser.add_argument("--imem-plan", type=Path,
                        help="lower the joint planner's checked linked program visits")
    parser.add_argument("--token-waves", type=Path,
                        help="complete placed resident Q/K/V/O and head schedule")
    parser.add_argument("--rolling-cache-strip", action="store_true",
                        help="opt in to FPGA rolling cache and Q4 strip hooks")
    parser.add_argument("--actions", type=Path, required=True)
    parser.add_argument("--head-grants", type=int, choices=(1, 2), required=True)
    parser.add_argument("--placement", type=Path)
    parser.add_argument("--placement-grant", type=Path)
    parser.add_argument("--whole-slot-peer", type=Path,
                        help="share table capacity with another full placement without prefix lowering")
    parser.add_argument("--placement-peer", type=Path,
                        help="size a common ranked prefix descriptor against another checked placement")
    parser.add_argument("--placement-policy", type=Path)
    parser.add_argument("--homes", type=Path)
    parser.add_argument("--carry-policy", type=Path)
    parser.add_argument("--carry-actions", type=Path)
    parser.add_argument("--fill-mode", choices=("serial","early"))
    parser.add_argument("--fill-schedule", type=Path)
    parser.add_argument("--b10-arm", choices=("fixed","early"))
    parser.add_argument("--attention-arm", choices=("serial","early"))
    parser.add_argument("--attention-actions", type=Path)
    parser.add_argument("--attention-witness", type=Path)
    parser.add_argument("--expert-actions", type=Path,
                        help="checked planner resident expert action tables")
    parser.add_argument("--expert-arm", choices=("serial","early"))
    parser.add_argument("--session-plan", type=Path)
    parser.add_argument("--mixed-issue-plan", type=Path)
    parser.add_argument("--split-schedule",type=Path,
                        help="checked split or compound cold dense chunks")
    parser.add_argument("--strict-tickets",action="store_true",
                        help="require controller tickets for generated native and cold singleton reads")
    parser.add_argument("--cold-schedule",type=Path,
                        help="checked producer cold fills for handback LIST")
    parser.add_argument("--whole-schedule", type=Path,
                        help="checked native and live packed producer groups")
    parser.add_argument("--mixed-issue-choice", choices=("selected", "control"), default="selected")
    parser.add_argument("--mixed-link-scout", action="store_true",
                        help="link a mixed plan to locate its final symbols, without an admission witness")
    parser.add_argument("--roll-pi-arm",choices=("fallback","control","early"))
    parser.add_argument("--roll-pi-actions",type=Path)
    parser.add_argument("--roll-arm",choices=("serial","rolling"))
    parser.add_argument("--roll-actions",type=Path)
    parser.add_argument("--roll-controller",type=Path)
    page_options(parser)
    parser.add_argument("--timed-pages", action="store_true",
                        help="TBW2/TBY2 ordinary command-only SD accounting")


def sdk_outcome(context, status, target):
    """Only a reproduced, priced selection can transfer its reference timing."""
    selected = context["selected"]
    built = dict(context["recipe"], rom=status["linked_rom"], symbols=status["final_symbols"],
                 file=target+".z64")
    expected = selected["rom"]
    matched = bool(expected and built["rom"] == expected and
                   (not selected["symbols"] or built["symbols"] == selected["symbols"]))
    fallback = context["fallback"]
    applicable = matched and not fallback
    reason = context["reason"]
    if expected and not matched and not fallback:
        reason = "linked image differs from selected reference"
    return dict(status, selected=selected, built=built, output=context["output"],
                reason=reason, fallback=fallback, timing_applicable=applicable,
                timing_scope=status["timing_scope"] if applicable else None,
                measurement_status=("fallback" if fallback else "matched" if matched else
                                    "stale" if expected else "unpriced"))


def main(*, source_passes=(), link_checks=(), dense_lbas=None, tile_observer=None,
         tile_observer_name="ready"):
    """Apply caller-supplied passes after joint lowering, in caller order.

    A source pass receives the translation unit Path and source text and
    returns the next source text. Untargeted units should pass through.
    A link check receives the final sized nm text and raises on mismatch.
    The optional tile observer sees the fully lowered Q6D word schedule.
    Dense LBA overrides require matching prepared SD backing and plan inputs.
    """
    source_passes = tuple(source_passes)
    link_checks = tuple(link_checks)
    parser = argparse.ArgumentParser(description=__doc__)
    options(parser)
    parser.add_argument("--workload", type=Path, help="apply a rolling guest prompt after all controller passes")
    parser.add_argument("--tile-cut-word", action="store_true",
                        help="read the planned initial tile length from a checked data word")
    parser.add_argument("--planned-split-cache", action="store_true",
                        help="emit cache actions for verified split reader transfers")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.observe_transition and not args.observe_ranks:
        parser.error("transition observation requires live rank collection")
    if args.observe_ranks and (not args.workload or not args.observe or
                               args.route_cpu != "paired" or args.router_prefill):
        parser.error("rank observation needs an ordinary paired CPU workload")
    if args.data_slot is not None:
        from whole_run_link import data_slot, data_link, verify_data_slot
        if args.reference_rom or args.whole_run_symbols or args.text_placement:
            parser.error("data slots are unpriced controls only")
        data_slot(args.data_slot)
    if args.whole_run_symbols is not None and (not args.reference_rom or args.mixed_link_scout):
        parser.error("whole-run replay requires a final link and reference ROM")
    choices = prep = None
    if args.text_placement and not args.imem_plan:
        parser.error("text placement requires the linked IMEM plan")
    if args.kernel_choices:
        import joint_kernel_choices as kernels
        choices = kernels.configure(args)
    if args.queue_envelope and (args.scout_pages or not (args.mixed_issue_plan and args.whole_schedule
            and args.split_schedule and args.session_plan and args.strict_tickets and args.observe)):
        parser.error("queue comparison requires the observed strict split session")
    if args.placement_peer and args.whole_slot_peer:
        parser.error("choose one placement peer")
    if (args.placement_peer or args.whole_slot_peer) and not (args.placement and args.model_description and args.observe):
        parser.error("paired placement requires an observed model-described placement")
    if args.workload and args.b10_arm:
        parser.error("choose a rolling workload or the legacy b10 comparison")
    if args.scout_handoffs and not (args.mixed_link_scout and args.whole_schedule):
        parser.error("handoff sizing requires a provisional whole schedule")
    if args.scout_output and not args.mixed_link_scout:
        parser.error("output sizing requires a provisional link")
    if args.scout_head_strip and not (args.mixed_link_scout and args.imem_plan):
        parser.error("only the provisional scout may override the plan's head strip")
    if args.observe and not (args.lifecycle and args.split_schedule and args.strict_tickets):
        parser.error("observations require the strict split lifecycle")
    if args.controller_costs:
        args.operator_costs = True
    if args.sd_exposure and (not args.observe or args.operator_costs):
        parser.error("SD exposure requires a separate observed session")
    if args.scout_map and (not args.mixed_link_scout or args.scout_map.exists()):
        parser.error("scout output must be a fresh map from a provisional mixed link")
    if args.final_map and (args.mixed_link_scout or args.final_map.exists()):
        parser.error("final output must be a fresh map from the selected link")
    if args.output.parent != Path(head.down.ahead.BASE):
        parser.error("build requires a fresh --output directly under " + head.down.ahead.BASE)
    try:
        if args.strict_tickets and not (args.whole_schedule and args.cold_schedule):
            parser.error("strict tickets require whole and cold schedule inputs")
        if args.split_schedule and not args.strict_tickets:
            parser.error("split schedule requires strict tickets")
        if args.planned_split_cache and not (args.split_schedule and
                args.rolling_cache_strip and args.mixed_issue_plan):
            parser.error("planned split cache requires a bound mixed split reader with rolling cache")
        cfg = configuration(args, dense_lbas=dense_lbas)
        target = TARGET
        precision_mode = args.precision_plan or args.precision_scout
        if precision_mode:
            if args.head_grants!=2 or args.homes:
                parser.error("precision requires two landing slots and a fresh linked envelope")
            import joint_precision_v8 as precision
            attention_source = (args.attention_actions.read_text()
                                if args.attention_arm=="early" and args.attention_actions else None)
            position = (precision.load(args.precision_plan,cfg["actions"],attention_source,
                                       image=(cfg.get("description") or {}).get("image", precision.PACKED_HASH))
                        if args.precision_plan else None)
            if position:
                cfg["actions"] = precision.action_source(cfg["actions"],position.actions)
        mixed_doc = json.loads(args.mixed_issue_plan.read_text()) if args.mixed_issue_plan else None
        if args.token_waves:
            if not args.precision_plan or args.attention_arm != "early":
                parser.error("placed token requires checked precision homes and active attention")
            import joint_token_v8 as token
            token_plan = token.load(args.token_waves, cfg["description"], position,
                                    cfg["actions"], attention_source,
                                    memory=mixed_doc.get("memory") if mixed_doc else None)
            if token_plan.memory is not None and mixed_doc is None:
                parser.error("explicit decision memory requires the mixed reader")
            cfg["actions"] = token.head_source(cfg["actions"], token_plan)
        if args.precision_plan and position.memory is not None and not args.token_waves:
            parser.error("explicit decision memory requires checked dense waves")
        adapt = partial(variant, **cfg)
        state = ()
        if args.placement:
            from joint_placement_v8 import TARGET as target
        if args.homes:
            import joint_homes_v8 as homes
            import joint_state_v8 as state_homes
            state = state_homes.load(json.loads(args.homes.read_text()))
            if state and args.b10_arm!="fixed":
                parser.error("state homes require the fixed b10 arm")
            context = {}
            if args.carry_policy:
                from joint_carry_v8 import homes_context
                context = homes_context(args.homes)
            plan = homes.load(args.homes, args.head_grants, **context)
            base = adapt
            def adapt(unit, data):
                return homes.apply(unit, base(unit, data), plan)
            target = homes.TARGET
        if bool(args.carry_policy)!=bool(args.carry_actions):
            parser.error("carry-policy and carry-actions must be supplied together")
        if args.carry_policy:
            if not args.placement:
                parser.error("carry-policy requires checked placement")
            from joint_carry_v8 import TARGET as target, apply, load
            policy = load(args.carry_policy, args.carry_actions)
            base_carry = adapt
            def adapt(unit, data):
                emitted = base_carry(unit, data)
                return apply(emitted, policy) if unit.name == "native.c" else emitted
        if bool(args.fill_mode) != bool(args.fill_schedule):
            parser.error("fill-mode and fill-schedule must be supplied together")
        if args.fill_mode:
            if not args.carry_policy:
                parser.error("replacement fill requires the checked carry policy")
            from joint_fill_v8 import TARGET as target, apply as apply_fill, load as load_fill
            schedule = load_fill(args.fill_schedule)
            base_fill = adapt
            def adapt(unit, data):
                emitted = base_fill(unit, data)
                return apply_fill(emitted, schedule, args.fill_mode) if unit.name == "native.c" else emitted
        if args.b10_arm:
            if args.fill_mode!="early":
                parser.error("both b10 arms require the same early fill schedule")
            import joint_prompt_v8 as prompt
            prompt.check_selector(args.carry_policy, args.b10_arm)
            base_prompt = adapt
            def adapt(unit, data):
                emitted = base_prompt(unit, data)
                return prompt.apply(emitted, prompt.B10, args.b10_arm) if unit.name=="native.c" else emitted
            target = prompt.TARGET
        if state:
            base_state = adapt
            def adapt(unit, data):
                emitted = base_state(unit, data)
                return state_homes.apply(emitted, state) if unit.name=="native.c" else emitted
            if state_homes.moved(state):
                target = state_homes.TARGET
        if bool(args.attention_arm)!=bool(args.attention_actions) or (
                args.attention_witness and not args.attention_arm):
            parser.error("attention needs an arm and action tables")
        if args.attention_arm:
            if not args.placement or args.head_grants!=2 or args.carry_policy or args.b10_arm or args.homes:
                parser.error("attention pair requires the b18 fixed placement and two shared head landings")
            import joint_attention_v8 as attention
            actions = args.attention_actions.read_text()
            if precision_mode and position:
                actions = precision.attention_source(actions,position)
            base_attention = adapt
            def adapt(unit, data, *, tables=actions):
                return attention.apply(unit, base_attention(unit, data), tables, args.attention_arm)
            target = attention.ARMS[args.attention_arm][2]
        if args.token_waves:
            base_token = adapt
            def adapt(unit, data):
                return token.apply(unit, base_token(unit, data), token_plan,
                                   planned_sd=args.dense_backing is not None or dense_lbas is not None)
            target += "_token"
        page_args = (args.pages_arm, args.pages_actions, args.pages_controller, args.pages_witness)
        if args.timed_pages and not all(page_args):
            parser.error("--timed-pages requires a page schedule")
        if any(page_args):
            if not all(page_args) or args.attention_arm!="early":
                parser.error("detached pages need all four page options on the fixed b18 early-attention base")
            import joint_pages_v8 as pages
            shape = pages.load(args.pages_witness, cfg["placement"])
            page_actions = args.pages_actions.read_text()
            control = args.pages_controller.read_text()
            base_pages = adapt
            def adapt(unit, data):
                return pages.apply(unit, base_pages(unit, data), page_actions, control, shape, args.pages_arm)
            target = pages.TARGET[args.pages_arm]
            if args.timed_pages:
                from joint_clock import timed_pages
                untimed = adapt
                def adapt(unit, data):
                    emitted = untimed(unit, data)
                    return timed_pages(emitted,args.pages_arm) if unit.name=="native.c" else emitted
                target = target.replace("_joint_pages_", "_pages_")
        build.MAC, build.NAME = str(args.output), target
        if args.model_bounds:
            from joint_model_bounds import bind_v8
            base_model = adapt
            def adapt(unit, data):
                return bind_v8(unit, base_model(unit, data))
        if precision_mode:
            base_precision = adapt
            def adapt(unit, data):
                return precision.apply(unit,base_precision(unit,data),position)
            target += "_precision"
        if bool(args.expert_actions)!=bool(args.expert_arm):
            parser.error("expert PI requires an arm and checked planner tables")
        if args.expert_arm:
            if (not args.precision_plan or not args.model_description or
                args.attention_arm!="early" or args.pages_arm):
                parser.error("expert PI requires checked precision homes, fixed V8 description,"
                             " dual landings and active attention without detached pages")
            import joint_horizon_expert as expert
            expert_rows = expert.load(args.expert_actions,args.expert_arm,precision)
            base_expert = adapt
            def adapt(unit, data, *, rows=expert_rows):
                return expert.apply(unit,base_expert(unit,data),rows,args.expert_arm)
            target += "_expert"
        if args.mixed_link_scout and not args.mixed_issue_plan:
            parser.error("a mixed link scout requires a mixed plan")
        if args.whole_schedule and not args.mixed_issue_plan:
            parser.error("whole schedule requires the linked mixed issue envelope")
        if args.mixed_issue_plan:
            if (not args.token_waves or not args.roll_controller or not args.imem_plan or
                not args.checked_lookup or not args.rolling_cache_strip or
                any((args.expert_arm, args.roll_pi_arm, args.roll_pi_actions, args.roll_arm,
                     args.roll_actions, args.pages_arm))):
                parser.error("mixed issue needs placed token, checked IMEM, scale cache and one LIST controller")
            import mixed_issue_v8
            import ring_pi_v8 as roll_pi
            import joint_ring_v8 as roll
            import joint_horizon_expert as expert
            program = json.loads(args.imem_plan.read_text())
            controller = args.roll_controller.read_text()
            if args.split_schedule:
                import joint_split_schedule as split
                if "v8c_roll_split_submit(" not in controller:
                    parser.error("split schedule requires the split LIST controller")
                controller = split.controller(controller)
            schedule = json.loads(args.whole_schedule.read_text()) if args.whole_schedule else {}
            addresses = schedule.get("rolling_pages")
            domain = schedule.get("rolling_domain", {})
            if args.scout_pages:
                if not args.mixed_link_scout:
                    parser.error("page sizing requires a scout")
                from cart_pages_v6 import bounds, candidates, place_requests
                spec = json.loads(args.scout_pages.read_text())["rolling_domain"]
                domain = bounds(spec)
                _,addresses = candidates(cfg["placement"],spec,(),addresses)
                place_requests({g["id"]:g for g in schedule.get("groups",())},addresses)
            reserved = addresses
            if args.queue_envelope:
                import joint_queue_v8
                reserved = joint_queue_v8.envelope(schedule, json.loads(args.queue_envelope.read_text()))
            controller, pages, descriptors = roll.lower_pages(controller, cfg["placement"], reserved, **domain)
            rolling_credits = len(addresses) if args.queue_envelope else len(pages)
            if rolling_credits == 8 and not (args.session_plan and args.strict_tickets and args.split_schedule):
                parser.error("eight rolling pages need a planned split session")
            print("LIST PI link candidates", (pages, descriptors))
            if args.whole_schedule:
                import joint_whole_schedule as whole
                native_rows, mixed_doc, native_scratch, native_capacity = whole.load(
                    schedule, mixed_doc, cfg["description"], pages)
            mixed = mixed_issue_v8.load(mixed_doc,
                                        cfg["description"], token_plan, args.mixed_issue_choice,
                                        program.get("program",program)["q4s_mask"], credits=rolling_credits)
            base_mixed = adapt
            def adapt(unit, data, *, control=controller):
                emitted = expert.apply(unit, base_mixed(unit, data), mixed.expert, "early", mixed=True)
                memory = token_plan.memory
                emitted = roll_pi.apply(unit, emitted, "early", mixed.bypass, control, mixed=True,
                                        rams=memory.count if memory else None)
                if memory is not None:
                    import joint_decision_v8 as decision
                    emitted = decision.apply(unit, emitted, memory)
                return emitted
            target = "tinybrain_joint_mixed_issue"
        if args.roll_pi_arm or args.roll_pi_actions:
            if (not args.roll_pi_arm or not args.roll_pi_actions or not args.roll_controller or
                args.roll_arm or args.roll_actions or args.expert_arm or args.pages_arm or
                not precision_mode or not cfg["description"] or args.attention_arm!="early"):
                parser.error("rolling PI requires a fixed V8 precision/attention base and checked PI actions")
            import ring_pi_v8 as roll_pi
            import joint_ring_v8 as roll
            tables=roll_pi.load(args.roll_pi_actions.read_text(),args.roll_pi_arm,cfg["description"])
            controller=args.roll_controller.read_text()
            print("LIST PI link candidates",roll.check_cart(controller,cfg["placement"]))
            base_roll_pi=adapt
            def adapt(unit, data, *, rows=tables, control=controller):
                return roll_pi.apply(unit,base_roll_pi(unit,data),args.roll_pi_arm,rows,control)
            target="tinybrain_joint_ring_pi_"+args.roll_pi_arm
        roll_args=(args.roll_arm,args.roll_actions,args.roll_controller if not (args.roll_pi_arm or args.mixed_issue_plan) else None)
        if any(roll_args):
            if (not all(roll_args) or not cfg["description"] or args.attention_arm!="early" or
                args.pages_arm or args.expert_arm=="serial" or args.homes or args.b10_arm):
                parser.error("rolling LIST requires matched actions, controller and fixed V8 b18 early base")
            import joint_ring_v8 as roll
            tables=roll.load(args.roll_actions.read_text(),args.roll_arm,cfg["description"])
            controller=args.roll_controller.read_text()
            print("LIST link candidates",roll.check_cart(controller,cfg["placement"]))
            base_roll=adapt
            def adapt(unit, data, *, rows=tables, control=controller):
                return roll.apply(unit,base_roll(unit,data),args.roll_arm,rows,control)
            target += "_roll"
        if args.rolling_cache_strip:
            if not (args.roll_arm or args.roll_pi_arm or args.mixed_issue_plan):
                parser.error("rolling cache/strip hooks require a rolling controller")
            import joint_ring_cache
            base_cache = adapt
            def adapt(unit, data):
                return joint_ring_cache.apply(unit, base_cache(unit, data),
                    lookup=build.EXTRA["v8_lookup_generated.h"], phases=5, scale=True, strip=True)
            target += "_cache_strip"
        if args.imem_plan:
            if not args.checked_lookup or not cfg["description"] or args.attention_arm!="early":
                parser.error("IMEM plan requires the checked lookup and deployed attention description")
            import joint_imem_v8 as imem
            imem_plan = imem.load(args.imem_plan, cfg["description"])
            from dataclasses import replace
            imem_plan = imem.bind_value_arena(
                imem_plan, token_plan.memory if args.mixed_issue_plan else None,
                scout=args.mixed_link_scout)
            if args.scout_head_strip:
                imem_plan = replace(imem_plan, strip_backing=args.scout_head_strip)
            base_imem = adapt
            def adapt(unit, data):
                from joint_payload_v8 import apply as bind_payload
                emitted = imem.apply(unit, base_imem(unit, data), imem_plan,
                                     strip_linked=args.rolling_cache_strip)
                return bind_payload(unit, emitted, imem_plan)
            target += "_imem"
            if imem_plan.q4s_backing!="q":
                target += "_" + imem_plan.q4s_backing
            if imem_plan.strip_backing == "scheduled":
                target += "_q6sched"
            elif imem_plan.strip_backing == "stock-padded":
                target += "_q6pad"
        if args.rolling_cache_strip or args.imem_plan:
            if not args.checked_lookup:
                parser.error("new rolling cache and IMEM guests require --checked-lookup")
            base_identity = adapt
            def adapt(unit, data):
                from joint_imem_v8 import identity
                emitted = base_identity(unit, data)
                if args.mixed_issue_plan:
                    # Both matched arms have the same dispatch and phase receipt.
                    if unit.name == "native.c":
                        # TBMX belongs to tinybrain-packed-max.
                        tag = "TBMS" if args.mixed_issue_choice == "selected" else "TBMC"
                        emitted = emitted.replace("TBR1", tag).replace("tbr129", tag.lower()+"29")
                        emitted = emitted.replace("54425250", tag.encode().hex())
                    return emitted
                return identity(unit, emitted, args.roll_pi_arm or args.roll_arm, bool(args.imem_plan))
        handback = False
        if args.session_plan:
            if not args.mixed_issue_plan or args.mixed_issue_choice != "selected":
                parser.error("long LIST requires the checked selected mixed issue")
            import joint_session_v8 as session
            lifecycle = session.load(args.session_plan, cfg["description"])
            if lifecycle["credits"] != rolling_credits:
                parser.error("selected session credit count differs from the explicit rolling pages")
            handback = lifecycle["lifetime"] == "handback"
        if handback:
            base_session = adapt
            def adapt(unit, data):
                return session.apply(unit, base_session(unit, data), lifecycle)
            target += "_session"
            if lifecycle.get("sd_receive") == session.FAST_SD:
                target += "_phase4"
        if args.mixed_issue_plan and token_plan.memory is not None:
            import joint_decision_v8 as decision
            base_decision = adapt
            def adapt(unit, data):
                return decision.identity(unit, base_decision(unit, data), handback)
            target += "_decision"
        if args.whole_schedule:
            base_whole = adapt
            def adapt(unit, data):
                return whole.apply(unit, base_whole(unit, data), native_rows)
            target += "_whole"
        if args.cold_schedule:
            if not (args.whole_schedule and handback and token_plan.memory):
                parser.error("cold schedule requires whole groups and explicit handback LIST")
            import joint_cold_schedule as cold
            cold_tables = cold.load(args.cold_schedule,cfg["description"],token_plan)
            base_cold = adapt
            def adapt(unit, data):
                return cold.apply(unit,base_cold(unit,data),cold_tables)
            target += "_cold"
        if args.strict_tickets:
            import joint_strict_tickets as strict
            base_strict = adapt
            def adapt(unit, data):
                return strict.apply(unit,base_strict(unit,data))
            target += "_strict"
        if args.split_schedule:
            split_tables = split.load(args.split_schedule,args.cold_schedule,token_plan)
            lo, hi = token_plan.layout[0]
            base_split = adapt
            def adapt(unit, data):
                return split.apply(unit,base_split(unit,data),split_tables,hi-lo)
            target += "_split"
            if args.planned_split_cache:
                import joint_split_cache
                source_passes += (joint_split_cache.bind(args.split_schedule,args.cold_schedule,token_plan),)
                target += "_jc"
        if args.lifecycle or args.history_plan:
            import planned_session
            passes, checks = planned_session.bind(args)
            source_passes += passes
            if not args.mixed_link_scout:
                link_checks += checks
        if args.observe:
            import joint_observe
            source_passes += (joint_observe.apply,)
            target += "_observed"
            if args.sd_exposure:
                source_passes += (joint_observe.sd_exposure,)
                target += "_sdwait"
        if args.operator_costs:
            if not args.observe or not args.imem_plan:
                parser.error("operator costs require observations and an IMEM plan")
            import joint_operator_cost
            source_passes += (joint_operator_cost.apply,)
            target += "_cost"
            if args.controller_costs:
                import joint_controller_cost
                source_passes += (joint_controller_cost.apply,)
                target += "_cpu"
        if args.route_cpu == "paired":
            import joint_route_cpu
            source_passes += (joint_route_cpu.apply,)
            target += "_rpair"
        if args.whole_schedule:
            schedule = json.loads(args.whole_schedule.read_text())
            handoffs = schedule.get("matrix_handoffs")
            has_output = args.scout_output or schedule.get("matrix_output",False)
            if args.scout_handoffs and handoffs is None:
                handoffs = []
            if handoffs is not None:
                import joint_handoff_v6, resident_cuts_v6
                if not args.strict_tickets or not args.token_waves or not args.observe:
                    parser.error("resident handoff requires the observed strict controller")
                resident_cuts_v6.validate(json.loads(args.token_waves.read_text()),handoffs)
                def handoff(unit, data):
                    return joint_handoff_v6.apply(unit,data,handoffs,output=has_output)
                source_passes += (handoff,)
                target += "_xh"
        if args.workload:
            import joint_workload_v6
            active = (args.split_schedule is not None and
                      json.loads(args.split_schedule.read_text()).get("active_demand") is True)
            workload = joint_workload_v6.load(args.workload, active_demand=active)
            source_passes += (workload.apply,)
            target += workload.suffix
        if args.dense_backing and "physical_packed_lba" in json.loads(
                args.dense_backing.read_text())["dense_backing"]:
            from dense_sd import physical_pass
            source_passes += (physical_pass(args.dense_backing),)
        if args.placement_peer or (cfg.get("placement") and any(s.resident_packets for s in cfg["placement"].slots)):
            if not (args.split_schedule and args.mixed_issue_plan and args.strict_tickets and
                    args.whole_schedule and not args.carry_policy):
                parser.error("partial experts need the fixed V6 split and rolling session")
            import joint_prefix_v8
            source_passes += (partial(joint_prefix_v8.apply, placement=cfg["placement"], credits=rolling_credits),)
            target += "_prefix"
        if args.queue_envelope:
            prefix = target.endswith("_prefix")
            if not (handback and lifecycle.get("sd_receive") == session.FAST_SD and
                    (prefix or (args.imem_plan and imem_plan.pages[7] == "strip" and
                                imem_plan.q4s_backing == "qw" and not args.carry_policy))):
                parser.error("queue comparison needs partial experts or signed Q6D and fast handback")
            source_passes += (partial(joint_queue_v8.apply, credits=rolling_credits, prefix=prefix),)
            target = "tinybrain_joint_whole_v6_queue_pair"
        if args.split_schedule and json.loads(args.split_schedule.read_text()).get("active_demand") is True:
            if not (args.planned_split_cache and args.strict_tickets and args.lifecycle):
                parser.error("active demand requires planned split cache and strict lifecycle")
            source_passes += (split.bind_active(args.split_schedule,
                                                workload.position if args.workload else None,
                                                cut_word=args.tile_cut_word),)
            target += "_active"
        elif args.tile_cut_word:
            parser.error("tile cut word requires active demand")
        q6d_pair = (args.imem_plan and imem_plan.pages[7] == "strip") or os.environ.get("T64_Q6D_PAIR") == "1"
        if q6d_pair:
            if not (args.observe and args.whole_schedule and args.imem_plan):
                parser.error("Q6D needs an observed whole-token IMEM plan")
            import joint_q6_down
            source_passes += (partial(joint_q6_down.apply, binding=imem_plan),)
            target = "tinybrain_joint_whole_v6_q6d"
        if choices and choices.get("q6h") is not None:
            if not (q6d_pair and mixed_doc and imem_plan.pages[7] == "strip"):
                parser.error("planned Q6H requires the mixed HALF down strip")
            apply_q6h, verify_q6h = kernels.q6h_pass(args, choices["q6h"], cfg["description"], mixed_doc)
            source_passes += (apply_q6h,)
            if verify_q6h:
                link_checks += (verify_q6h,)
        if os.environ.get("T64_Q4W_EVENTS") == "1":
            if not (args.observe and args.whole_schedule and args.imem_plan and
                    imem_plan.q4s_backing == "qw" and not args.operator_costs):
                parser.error("events require the observed Q4W whole-token guest")
            if args.queue_envelope:
                if not prefix:
                    parser.error("queue events require a prefix and a suffix table")
                import joint_queue_events as observer
            else:
                import joint_events as observer
            source_passes += (observer.apply,)
            target = target + "_events" if q6d_pair else "tinybrain_joint_whole_v6_events"
        if choices:
            from linked_pages_v8 import V_STOCK
            if choices["v_kernel"] != (imem_plan.v_kernel or V_STOCK):
                raise ValueError("selected V kernel changed before emission")
        if args.router_prefill:
            selected = args.router_prefill=="selected"
            if not (q6d_pair and args.route_cpu=="paired" and args.router_confidence
                    and args.imem_plan and args.split_schedule and args.cold_schedule
                    and args.queue_envelope and (selected or not args.workload) and not args.operator_costs
                    and selected==bool(args.router_prices)
                    and target=="tinybrain_joint_whole_v6_q6d"):
                parser.error("prefill routing requires Q6D paired CPU and prices only for selected mode")
            import joint_router_v6 as router
            mode = 0
            router_tiles = None
            if selected:
                router_workload = workload if args.workload else None
                router_tiles,mode = router.choice(args,token_plan.memory,router_workload)
                if choices and not args.mixed_link_scout and kernels.router_mask(choices, router_tiles) != mode:
                    raise ValueError("selected router changed before emission")
                print("router tiles",router_tiles,"selection",hex(mode))
            elif args.router_prefill=="active":
                router_plan = router.plan(args,token_plan.memory)
                mode = 1 if router_plan["mode"]=="validate" else 2
                print("router workspace",router_plan["mode"],router_plan["reason"],router_plan["parts"])
            source_passes += (partial(router.apply,mode=mode,tiles=router_tiles,
                                      confidence=router.certificate(args.router_confidence)),)
            target = "tinybrain_router_choice" if selected else "tinybrain_router_prefill"
        if choices and choices.get("ap"):
            from router_choice_v6 import default_workload
            prep = kernels.preparation(args, choices, workload if args.workload else default_workload())
            if prep:
                adapter, action_plan, verify_preparation = prep
                source_passes += (partial(adapter.apply, plan=action_plan),)
                if verify_preparation:
                    link_checks += (verify_preparation,)
                print("attention preparation", adapter.compact(action_plan))
        warm = None
        if choices and "warm_router" in choices:
            if not (args.router_prefill == "selected" and args.strict_tickets and
                    args.whole_schedule and args.observe and args.head_grants == 2):
                parser.error("warm router requires the observed two-landing selected router")
            import joint_warm_router as wr
            from router_choice_v6 import default_workload
            warm = wr.bind(choices["warm_router"], cap=(router_workload or default_workload()).cap,
                           sizing=args.mixed_link_scout,
                           nm=None if args.mixed_link_scout else args.router_linked.read_text())
            source_passes += (warm.apply,)
            link_checks += (warm.verify,)
        if args.q6h_observe and args.op6_observe:
            parser.error("Q6H and OP6 require independent links")
        if args.op6_observe or args.q6h_observe:
            if not (args.router_prefill == "selected" and not args.workload and
                    args.observe and choices and choices.get("ap") and prep and
                    (args.mixed_link_scout or adapter.compact(action_plan)["mode"] == 1) and not warm):
                parser.error("OP6 or Q6H observation requires ordinary b18 selected router and preparation")
        if args.q6h_observe:
            import sys
            sys.path.insert(0, str(HERE.parent / "tinybrain_packed_kernels"))
            import q6d_observe
            source_passes += (partial(q6d_observe.apply, hot=args.q6h_observe=="resident"),)
            if not args.mixed_link_scout:
                def check_epochs(nm):
                    program=json.loads(args.imem_plan.read_text())
                    offers=q6d_observe.verify(program=program.get("program", program),
                                             description=cfg["description"], nm=nm)
                    print("Q6H linked epochs", len(offers))
                link_checks += (check_epochs,)
        if args.op6_observe:
            import op6_observe
            source_passes += (op6_observe.apply,)
        if args.cross_chunk:
            if not args.op6_observe or not args.split_schedule or not args.cold_schedule:
                parser.error("cross-chunk edges require OP6 split observation")
            import joint_cross
            source_passes += (joint_cross.bind(args,cfg),)
        if args.observe_ranks:
            if workload.position > 32 or target != "tinybrain_joint_whole_v6_q6d":
                parser.error("ordinary rank observation requires one Q6D prompt tile")
            import joint_observe_ranks
            source_passes += (partial(joint_observe_ranks.apply, workload=workload),)
            if args.observe_transition:
                import joint_transition
                source_passes += (joint_transition.apply,)
        if tile_observer is not None:
            if not (args.tile_cut_word and args.observe and args.planned_split_cache and
                    args.workload and target == "tinybrain_joint_whole_v6_q6d"):
                parser.error("tile observer requires an observed Q6D word pair")
            source_passes += (tile_observer,)
            if tile_observer_name not in ("ready", "totals"):
                parser.error("unknown prompt33 observer")
            target = "tinybrain_prompt33_" + tile_observer_name
        if choices and "rdram_dense" in choices:
            if (warm or args.route_cpu != "paired" or not args.strict_tickets or
                    not args.whole_schedule or not args.observe or args.head_grants != 2):
                parser.error("dense views require the paired two-landing strict reader without warm_router")
            import joint_rdram_dense as wr
            warm = wr.bind(choices["rdram_dense"], description=cfg["description"], whole=schedule,
                           sizing=args.mixed_link_scout, nm=None if args.mixed_link_scout else
                           (args.mixed_issue_plan.parent/mixed_doc["linked"]).read_text())
            source_passes += (warm.apply,)
            link_checks += (warm.verify,)
        if source_passes:
            lowered = adapt
            def adapt(unit, data):
                if warm:
                    data = wr.trace_input(unit, data)
                data = lowered(unit, data)
                for source_pass in source_passes:
                    data = source_pass(unit, data)
                    if not isinstance(data, str):
                        raise TypeError(f"source pass for {unit.name} must return source text")
                return data
        build.NAME = target
        link_inputs = None
        bank = os.environ.get("T64_STEP5_BANK")
        fixed = os.environ.get("T64_STEP5_OFFSET")
        if bank or fixed is not None:
            if not handback or lifecycle.get("sd_receive") != session.FAST_SD or not args.imem_plan:
                parser.error("step5r2 placement requires the fast SD handback link")
        if fixed is not None:
            if (bank or not args.precision_plan or not args.observe
                    or args.operator_costs or not args.whole_schedule):
                parser.error("fixed step5r2 offset requires an observed, unspliced whole link")
            if position.offset != int(fixed, 0):
                parser.error("fixed step5r2 offset differs from plan")
            from bank_link import verify_offset
            link_checks += (partial(verify_offset, offset=position.offset),)
        if bank:
            # Only the section splice uses the original stock input map.
            if imem_plan.strip_backing != "stock":
                parser.error("step5r2 bank splice requires the stock head")
            if (bank not in ("2","3") or not args.observe or args.operator_costs
                    or not args.precision_plan or not args.whole_schedule):
                parser.error("bank splice requires observed step5r2, bank 2 or 3")
            from bank_link import splice, redirect, verify
            proposal, lines = splice(int(bank))
            link_inputs = partial(redirect, lines=lines)
            link_checks += (partial(verify, layout=proposal, offset=position.offset),)
        if args.imem_plan and imem_plan.arena:
            if link_inputs is not None:
                parser.error("the V constant arena and bank splice need different linker scripts")
            link_inputs = partial(imem.arena_link, arena=imem_plan.arena)
        import sys
        sys.path.insert(0, str(HERE.parent / "tinybrain_packed_kernels"))
        import swiglu_slot
        if args.text_placement:
            from joint_kernel_choices import text_placement
            if not imem_plan.arena:
                parser.error("exec-down-v1 needs the V-fold arena")
            selection = text_placement(args.text_placement)
            offset = selection["offset"]
            link_inputs = partial(swiglu_slot.link, arena=imem_plan.arena, offset=offset)

            def check_text(nm):
                print("Linked text placement", json.dumps(swiglu_slot.verify(nm, offset=offset)))

            link_checks += (check_text,)
        if args.section_slot is not None:
            from whole_run_link import section_slot, slot_link, verify_slot
            if args.text_placement or args.b10_exec_offset is not None:
                parser.error("conflicting text placements")
            slot = section_slot(args.section_slot)
            link_inputs = partial(slot_link, spec=slot, base=link_inputs)
        if args.b10_exec_offset is not None:
            from whole_run_link import b10_link
            if link_inputs is not None or not args.workload or workload.position != 25:
                parser.error("b10 replay requires the ordinary b10 linker layout")
            link_inputs = partial(b10_link, offset=args.b10_exec_offset)
        if args.data_slot is not None:
            if link_inputs is None:
                from bank_link import redirect
                link_inputs = partial(redirect, lines=[], before_ctors=True)
            inspect_sections = partial(build.remote, directory=args.output, capture=True)
            link_inputs = partial(data_link, spec=args.data_slot, base=link_inputs, inspect=inspect_sections)
        prepare = None
        if args.imem_plan:
            def prepare(remote, folder, sdk):
                imem.assemble_q4s(remote, folder, sdk, imem_plan)
                imem.assemble_value(remote, folder, sdk, imem_plan)
                if args.router_prefill:
                    router.assemble(remote,folder,sdk)
                if imem_plan.strip_backing == "scheduled":
                    imem.assemble_strip(remote, folder, sdk, binding=imem_plan)
                else:
                    imem.assemble_stock_strip(remote, folder, sdk, imem_plan)
                if prep:
                    adapter.prepare(remote, folder, sdk)
        transport = build.TRANSPORT
        try:
            if warm:
                build.TRANSPORT = wr.TRANSPORT
            build.build(mixed=True, adapt=adapt, link_inputs=link_inputs, prepare_embed=prepare)
        finally:
            build.TRANSPORT = transport
        nm = build.remote("cat", f"build/{target}.nm", directory=args.output, capture=True)
        print("SwiGLU static", json.dumps(swiglu_slot.diagnose(nm)))
        if args.whole_run_symbols is not None:
            print("CPU router", args.route_cpu or "stock", flush=True)
            from joint_kernel_choices import text_link_mismatch
            from whole_run_link import STALE_WHOLE_LINK
            # Detect a changed image before any selected address is reused.
            actual = build.remote("zhash", target+".z64", directory=args.output, capture=True).split()[0]
            reference = dict(rom=args.reference_rom, symbols=args.whole_run_symbols)
            drift = text_link_mismatch(reference, nm, actual)
            if drift:
                parser.exit(STALE_WHOLE_LINK, "Stale whole-run executable " + json.dumps(drift) + "\n")
        if args.section_slot is not None:
            print("Linked section slot", json.dumps(verify_slot(nm, slot)), flush=True)
        if args.data_slot is not None:
            print("Linked data slot", json.dumps(verify_data_slot(nm, args.data_slot)), flush=True)
        if args.imem_plan or args.rolling_cache_strip:
            from joint_imem_v8 import verify_symbols
            if args.text_placement and selection["priced"] and not args.mixed_link_scout:
                from joint_kernel_choices import STALE_TEXT_LINK, text_link_mismatch
                rom = build.remote("zhash", target+".z64", directory=args.output, capture=True).split()[0]
                drift = text_link_mismatch(selection, nm, rom)
                if drift:
                    parser.exit(STALE_TEXT_LINK, "Stale text placement " + json.dumps(drift) + "\n")
                print("Matched text ROM and symbols", rom, selection["symbols"], flush=True)
            strip = imem_plan.strip_backing if args.imem_plan else "stock"
            q4s = imem_plan.q4s_backing if args.imem_plan else "q"
            backings = {page: list(row) for page, row in verify_symbols(nm, strip, q4s).items()}
            if args.router_prefill:
                if selected and router.choice(args,token_plan.memory,router_workload,nm)!=(router_tiles,mode):
                    raise ValueError("router selection changed after binding")
                if not selected and mode==1 and router.plan(args,token_plan.memory,nm)!=router_plan:
                    raise ValueError("router allocation changed after binding")
            if args.imem_plan and not args.mixed_link_scout and imem_plan.link is not None and imem_plan.link != backings:
                raise ValueError("the linked IMEM backings differ from the bound plan")
            print("linked program backings", backings)
            if args.imem_plan:
                imem.verify_backing(imem_plan, build.remote, args.output, target)
                if imem_plan.arena:
                    print("verified V reservation", imem.verify_arena(
                        imem_plan, build.remote, args.output, target, mixed_doc["memory"]))
        if precision_mode:
            linked = precision.verify_link(nm,None if args.mixed_link_scout else position,
                                           scout_offset=position.offset if args.mixed_link_scout and position else 0)
            if args.token_waves and not args.mixed_link_scout:
                token_plan.verify_link(linked)
            print("precision linked spans", linked)
        if args.whole_schedule and not args.mixed_link_scout:
            whole.verify_link(nm, native_scratch, native_capacity)
        if args.attention_arm:
            spans = attention.verify_link(nm, args.attention_witness)
            if args.whole_schedule and not args.mixed_link_scout:
                if spans != mixed_doc["layout"]:
                    raise ValueError("attention landings differ from selected mixed plan")
            elif not args.attention_witness:
                print("attention scout only, linked landings:", spans)
        if args.pages_arm:
            pages.verify_link(nm, shape)
        if args.homes:
            homes.verify_link(nm, plan, **context)
            if state:
                state_homes.verify_link(nm, state)
        if link_checks:
            for check in link_checks:
                check(nm)
        if args.reference_rom or args.sdk_selection:
            from plan_measurements import _identity, linked_status
            if args.whole_run_symbols is None:
                actual = build.remote("zhash", target+".z64", directory=args.output, capture=True).split()[0]
            status = linked_status(args.reference_rom, actual)
            if args.whole_run_symbols is not None or args.sdk_selection:
                status.update(final_symbols=_identity(nm), route_cpu=args.route_cpu or "stock",
                              b10_exec_offset=args.b10_exec_offset)
                if args.section_slot is not None:
                    status["section_slot"] = slot
                if args.data_slot is not None:
                    status["data_slot"] = args.data_slot
            if args.sdk_selection:
                status = sdk_outcome(args.sdk_selection, status, target)
            build.remote("tee", "build/measurement.json", data=json.dumps(status)+"\n",
                         directory=args.output, capture=True)
            if not args.sdk_selection:
                print(json.dumps(status), flush=True)
        if args.scout_map:
            with args.scout_map.open("x") as f:
                f.write(nm)
            print("Provisional map only. Replan and link against the new map before use.")
        if args.final_map:
            # A landing can move inside the same arena with every other symbol fixed.
            with args.final_map.open("x") as f:
                f.write(nm)
            print("Final linked symbols", args.final_map)
        if args.sdk_selection and not args.sdk_selection["staged"]:
            print(json.dumps(dict(sdk_outcome=status)), flush=True)
    except (OSError, KeyError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"joint guest: {error}")


if __name__=="__main__":
    main()

# Author · packed-lowering · Codex GPT-6 · 01a2c091-1523-7861-bdc8-8104ecd2c174 · trial-r79
