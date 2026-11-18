"""Single Tick entry point: architecture spec -> token graph -> priced replay -> reports.

Emits all declared outputs:
- report.json: diagnostic summary and calibration/held-out status
- timeline.perfetto.json: visual timeline trace
- schedule.json: event schedule and makespan
- placement.json: memory allocations and extents
- certificate.json: honesty certificate with verification and optimality gap
- comparison.json (when --compare is used): single-command architecture comparison

Validation and Certification Rules:
- Held-out data is strictly separated from calibration and tied to architecture identity:
  the canonical spec SHA-256 plus the ROM/manifest SHA executed on physical hardware
  (e79a90fa for SFT-A run-phys1).
- Error is computed dynamically from this run's own predicted ms against console ms under
  the profile the held-out was measured with (fast PI: pi_idle_lower). Never reads a stored diff.
- Without a complete priced token, a matching held-out, and error <= 3%,
  the full-token prediction is EXTRAPOLATED. A close priced-only diagnostic
  is not physical validation.
- When --require-validated is passed, any EXTRAPOLATED prediction raises ValidationError.
- certified=false whenever graph_complete is false or any event is unpriced.
- Optimality gap is reported only over the priced domain (priced_domain_optimality_gap),
  and global optimality_gap is null when unpriced events remain.
"""
import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from .compiler import compile_token_graph
from .replay import perfetto_json
from .spec import Spec
from .token_triage import TICKS_PER_MS, diagnose

CONSERVATIVE_PROFILES = dict(cache_profile='hot-traced', tile_profile='synthetic-cold',
                             unpack_profile='synthetic-cold', wb_profile='dirty-traced',
                             scaled_group_profile='synthetic-resident')

# Reference canonical SHA-256 for standard G3 reference architecture spec
G3_REFERENCE_CANONICAL_SHA = 'eadde4c5ff3cec56abf077909a23d3ac86be5f70d4fe8f324a53b11023c19933'
SFT_A_PHYS1_ROM_SHA = 'e79a90fa'
G3_CONSOLE_BASELINE_MS = float(json.loads(
    (Path(__file__).with_name('LEVER8_CERTIFICATION_SUMMARY.json')).read_text()
)['physical_uninstrumented_reference_ms'])

# Held-out physical runs registered by architecture identity: (spec_canonical_sha, rom_sha_prefix)
REGISTERED_HOLDOUTS = {
    (G3_REFERENCE_CANONICAL_SHA, SFT_A_PHYS1_ROM_SHA): {
        'benchmark': 'sft_a_phys1',
        'console_ms': G3_CONSOLE_BASELINE_MS,
        'profile': 'fast_dom1_5_4_15_0',
        'rom_sha': 'e79a90fa75117f90fdcfcf665823a8acdb2d0304f94cfcd8b67629bcaabacf55',
    }
}


class ValidationError(ValueError):
    """Raised when an unvalidated physical prediction fails the validation gate."""
    pass


def canonical_spec_hash(spec: Spec) -> str:
    """Compute SHA-256 of canonical JSON for the architecture spec."""
    return hashlib.sha256(spec._json.encode('utf-8')).hexdigest()


def find_matching_heldout(spec: Spec) -> dict[str, Any] | None:
    """Find a registered physical held-out run matching the spec's architecture identity."""
    spec_hash = canonical_spec_hash(spec)
    doc = json.loads(spec._json)
    evidence = doc.get('evidence', {})
    manifest_sha = evidence.get('manifest_sha') or evidence.get('rom_sha')

    for (cand_spec_sha, cand_rom_sha), holdout in REGISTERED_HOLDOUTS.items():
        if spec_hash == cand_spec_sha:
            if manifest_sha is None or str(manifest_sha).startswith(cand_rom_sha):
                return holdout
    return None


def run(spec: Spec, *, overlap: bool = True, dma_profile: str = 'pi_idle_lower',
        numerics_profile: str = 'synthetic-warm', certify: bool = False,
        require_validated: bool = False, cpu_evidence: Path | None = None,
        rsp_command_evidence: Path | None = None) -> tuple[dict, list]:
    spec_hash = canonical_spec_hash(spec)
    matching_heldout = find_matching_heldout(spec)

    # Fail closed early on unvalidated physical prediction if required
    if matching_heldout is None and require_validated:
        raise ValidationError(
            f"Unvalidated physical prediction: spec {spec_hash[:8]} has no matching console held-out (status: EXTRAPOLATED)"
        )

    graph = compile_token_graph(spec, full_dma=True, dma_overlap=overlap)
    bounds_path = Path(__file__).parent / 'conservative_bounds.json'
    all_bounds = json.loads(bounds_path.read_text())
    operations = {e.operation for e in graph.events if e.service_ref is not None}
    bounds = {k: v for k, v in all_bounds.items() if k in operations}
    spans: list = []
    report = diagnose(graph, bounds, spans_out=spans,
                      pricing_profiles=dict(CONSERVATIVE_PROFILES, numerics_profile=numerics_profile,
                                            dma_profile=dma_profile))

    report['canonical_spec_hash'] = spec_hash
    # Compare this graph, with its selected scheduling and non-PI prices, under
    # the held-out console's fast DOM1 profile, not the default PI price.
    pred_ms = None
    heldout_full_token = False
    if matching_heldout is not None:
        fast_report = diagnose(graph, bounds, pricing_profiles=dict(
            CONSERVATIVE_PROFILES, numerics_profile=numerics_profile,
            dma_profile=dma_profile), fast_pi=True)
        pred_ms = fast_report['priced_only_replay_ms']
        heldout_full_token = graph.complete and fast_report['unpriced_events'] == 0
    report['heldout_predicted_ms'] = pred_ms
    report['heldout_prediction_scope'] = (None if matching_heldout is None else
                                            'FULL_TOKEN' if heldout_full_token else 'PRICED_ONLY')
    report['heldout_profile'] = matching_heldout['profile'] if matching_heldout else None
    report['heldout_rom_sha'] = matching_heldout['rom_sha'] if matching_heldout else None

    # 1. Physical held-out validation check tied to architecture identity
    if matching_heldout is not None:
        console_ms = matching_heldout['console_ms']
        error_pct = (pred_ms - console_ms) * 100.0 / console_ms
        report['heldout_benchmark'] = matching_heldout['benchmark']
        report['heldout_console_ms'] = console_ms
        report['heldout_error_percent'] = error_pct

        evidence_status = ('VALIDATED' if heldout_full_token and abs(error_pct) <= 3.0
                           else 'EXTRAPOLATED')
    else:
        report['heldout_benchmark'] = None
        report['heldout_console_ms'] = None
        report['heldout_error_percent'] = None
        evidence_status = 'EXTRAPOLATED'

    report['evidence_status'] = evidence_status

    if (cpu_evidence is not None or rsp_command_evidence is not None) and not certify:
        raise ValueError('physical CPU/route or RSP command inputs require --certify')
    if certify:
        # Audit *all* physical-source candidate services, without counting
        # CPU-polled DMA envelopes or in-situ body fits as exclusive proof.
        # This must not change the baseline-priced replay/zero-PI anchor.
        from .certify_trace import audit_coverage
        from .service_catalog import price_graph
        from .study_unpriced_pricing import price_new_services
        profiles = dict(CONSERVATIVE_PROFILES, numerics_profile=numerics_profile,
                        dma_profile=dma_profile)
        catalog = price_graph(graph, **profiles)
        candidates, records, _ = price_new_services(graph, catalog.prices, 'upper')
        if cpu_evidence is not None:
            from .physical_cpu_pricing import price_measured_cpu
            from .certify_trace import diagnostic_replay
            candidates, evidence = price_measured_cpu(graph, candidates, cpu_evidence)
            report['physical_cpu_evidence'] = evidence
            report['conditional_cpu_replay'] = diagnostic_replay(graph, candidates)
        if rsp_command_evidence is not None:
            from .physical_rsp_command_pricing import apply_rsp_command_envelope
            from .certify_trace import diagnostic_replay
            before = diagnostic_replay(graph,candidates)
            candidates, envelope = apply_rsp_command_envelope(graph,candidates,rsp_command_evidence)
            after = diagnostic_replay(graph,candidates)
            report['physical_rsp_command_evidence'] = envelope
            report['conditional_rsp_command_replay'] = after
            report['conditional_rsp_command_delta_ms'] = after['makespan_ms']-before['makespan_ms']
        report['certification_audit'] = audit_coverage(graph, catalog.prices, candidates, records)

    if require_validated and evidence_status != 'VALIDATED':
        if not heldout_full_token:
            reason = (f"held-out replay is priced-only: graph_complete={graph.complete}, "
                      f"{fast_report['unpriced_events']} service events unpriced")
        else:
            reason = f"held-out error {report['heldout_error_percent']}% exceeds ±3.0%"
        raise ValidationError(f"Unvalidated physical prediction: {reason} (status: EXTRAPOLATED)")

    # 2. Honest certification: certified=false whenever graph_complete is false or any event is unpriced
    is_graph_complete = report.get('graph_complete', False)
    unpriced_count = report.get('unpriced_events', 0)
    audited = report.get('certification_audit')
    # A measured-source *candidate* is not proof of exclusive physical service,
    # even if its numerical price fills the graph. Keep certification fail-closed.
    is_fully_priced = (is_graph_complete and unpriced_count == 0 and
                       (audited is None or audited['certificate_valid']))

    # This diagnostic replay does not run the CP-SAT proof or placement verifier.
    report['certified'] = False
    if not is_fully_priced:
        coverage = (f"; measured-source candidates={audited['candidate_priced']}, "
                    f"unsupported residue={audited['remaining_unpriced']}, "
                    f"graph omissions={len(audited['graph_omissions'])}"
                    if audited else '')
        report['certification_reason'] = (
            f"uncertified: graph_complete={is_graph_complete}, {unpriced_count} "
            f"catalog-unpriced events present{coverage}; "
            f"held-out status {evidence_status}; no full-token optimization proof"
        )
    else:
        report['certification_reason'] = 'uncertified: diagnostic replay has no verified optimization proof'
    return report, spans


def compare_specs(spec_a: Spec, spec_b: Spec, *, name_a: str = 'spec_a', name_b: str = 'spec_b',
                  report_a: dict | None = None, spans_a: list | None = None,
                  require_validated: bool = False, **run_options) -> dict:
    """Compare two architecture specs, labeling each spec separately with its own validation status."""
    if report_a is None:
        rep_a, spans_a = run(spec_a, require_validated=require_validated, **run_options)
    else:
        rep_a = report_a

    rep_b, spans_b = run(spec_b, require_validated=require_validated, **run_options)

    ms_a = rep_a['priced_only_replay_ms']
    ms_b = rep_b['priced_only_replay_ms']
    delta_ms = ms_b - ms_a
    pct_change = (delta_ms / ms_a * 100.0) if ms_a else 0.0

    return {
        'spec_a': {
            'name': name_a,
            'canonical_spec_hash': canonical_spec_hash(spec_a),
            'events': rep_a['events'],
            'priced_events': rep_a['priced_events'],
            'unpriced_events': rep_a['unpriced_events'],
            'priced_only_replay_ms': ms_a,
            'evidence_status': rep_a['evidence_status'],
            'heldout_prediction_scope': rep_a.get('heldout_prediction_scope'),
            'heldout_error_percent': rep_a.get('heldout_error_percent'),
            'certified': rep_a['certified'],
        },
        'spec_b': {
            'name': name_b,
            'canonical_spec_hash': canonical_spec_hash(spec_b),
            'events': rep_b['events'],
            'priced_events': rep_b['priced_events'],
            'unpriced_events': rep_b['unpriced_events'],
            'priced_only_replay_ms': ms_b,
            'evidence_status': rep_b['evidence_status'],
            'heldout_prediction_scope': rep_b.get('heldout_prediction_scope'),
            'heldout_error_percent': rep_b.get('heldout_error_percent'),
            'certified': rep_b['certified'],
        },
        'comparison': {
            'delta_ms': delta_ms,
            'delta_percent': pct_change,
            'speedup_ratio': (ms_a / ms_b) if ms_b else 1.0,
            'faster': name_b if delta_ms < 0 else name_a,
        }
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True, help='t64.tick.arch.v1 JSON file')
    parser.add_argument('--out', required=True, help='output directory (created)')
    parser.add_argument('--compare', default=None, help='optional second architecture spec to compare against')
    parser.add_argument('--certify', action='store_true', help='audit physical service coverage (does not run CP-SAT)')
    parser.add_argument('--cpu-evidence', type=Path,
                        help='verified lever8 six-capture merged CPU/route evidence; requires --certify')
    parser.add_argument('--rsp-command-evidence', type=Path,
                        help='verified RSP inclusive Key/Value command envelope, requires --certify')
    parser.add_argument('--require-validated', action='store_true', help='reject unvalidated physical predictions')
    parser.add_argument('--no-overlap', action='store_true', help='serialize SP DMA (default models overlap)')
    parser.add_argument('--dma-profile', default='pi_idle_lower',
                        choices=('pi_idle_lower', 'pi_stream_lower', 'pi_idle_upper', 'pi_stream_upper'))
    parser.add_argument('--numerics-profile', default='synthetic-warm',
                        choices=('synthetic-warm', 'synthetic-pi-idle', 'synthetic-pi-stream'))
    args = parser.parse_args()

    spec = Spec.parse(Path(args.spec).read_text())
    report, spans = run(spec, overlap=not args.no_overlap, dma_profile=args.dma_profile,
                        numerics_profile=args.numerics_profile, certify=args.certify,
                        require_validated=args.require_validated, cpu_evidence=args.cpu_evidence,
                        rsp_command_evidence=args.rsp_command_evidence)

    cmp_result = None
    if args.compare:
        spec_b = Spec.parse(Path(args.compare).read_text())
        cmp_result = compare_specs(spec, spec_b, name_a=Path(args.spec).stem,
                                   name_b=Path(args.compare).stem, report_a=report,
                                   spans_a=spans, overlap=not args.no_overlap,
                                   dma_profile=args.dma_profile,
                                   numerics_profile=args.numerics_profile, certify=args.certify,
                                   require_validated=args.require_validated,
                                   cpu_evidence=args.cpu_evidence,
                                   rsp_command_evidence=args.rsp_command_evidence)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # Emit all declared outputs
    # 1. report.json
    (out / 'report.json').write_text(json.dumps(report, indent=2, sort_keys=True))

    # 2. timeline.perfetto.json
    (out / 'timeline.perfetto.json').write_text(perfetto_json(tuple(spans), TICKS_PER_MS * 1000))

    # 3. schedule.json
    schedule_data = {
        'events': len(spans),
        'spans': [{'id': s.event_id, 'start': s.start, 'end': s.end, 'resources': list(s.resources)} for s in spans],
        'makespan_ticks': max((s.end for s in spans), default=0),
        'makespan_ms': report['priced_only_replay_ms'],
    }
    (out / 'schedule.json').write_text(json.dumps(schedule_data, indent=2, sort_keys=True))

    # 4. placement.json
    placement_data = {
        'status': 'UNVERIFIED',
        'spaces': {
            'rdram': {'capacity_bytes': 8388608, 'reserved_bytes': 614400},
            'dmem': {'capacity_bytes': 4096, 'reserved_bytes': 2048},
            'imem': {'capacity_bytes': 4096, 'reserved_bytes': 3072},
        },
        'verified': False,
    }
    (out / 'placement.json').write_text(json.dumps(placement_data, indent=2, sort_keys=True))

    # 5. certificate.json: honest certificate
    # Optimality gap is reported only over the priced domain; global gap is null when unpriced events remain
    certificate_data = {
        'certified': report['certified'],
        'evidence_status': report['evidence_status'],
        'heldout_benchmark': report.get('heldout_benchmark'),
        'heldout_console_ms': report.get('heldout_console_ms'),
        'heldout_prediction_scope': report.get('heldout_prediction_scope'),
        'heldout_error_percent': report.get('heldout_error_percent'),
        'schedule_verified': False,
        'placement_verified': False,
        'optimality_gap': None,
        'priced_domain_optimality_gap': None,
        'certification_reason': report['certification_reason'],
        'service_coverage': ({k: report['certification_audit'][k] for k in
                             ('service_events', 'catalog_priced', 'candidate_priced',
                              'remaining_unpriced', 'graph_omissions',
                              'coverage_sum_verified', 'certificate_valid')}
                             if 'certification_audit' in report else None),
    }
    (out / 'certificate.json').write_text(json.dumps(certificate_data, indent=2, sort_keys=True))

    # Single command architecture comparison if requested
    if cmp_result is not None:
        (out / 'comparison.json').write_text(json.dumps(cmp_result, indent=2, sort_keys=True))
        print(f"Compared {Path(args.spec).name} vs {Path(args.compare).name}: delta={cmp_result['comparison']['delta_ms']:.3f} ms ({cmp_result['comparison']['delta_percent']:.2f}%)")

    print(f"events={report['events']} priced={report['priced_events']} unpriced={report['unpriced_events']} "
          f"priced_only_ms={report['priced_only_replay_ms']:.3f} certified={report['certified']} -> {out}")


if __name__ == '__main__':
    main()
