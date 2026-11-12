"""Single Tick entry point: architecture spec -> token graph -> priced replay -> reports.

Only the G3 reference geometry compiles today (compiler.py fails closed on any
other spec). Output is a diagnostic, never a certified prediction: the report
repeats the graph completeness, unpriced-service count and evidence labels.
"""
import argparse
import json
from pathlib import Path

from .compiler import compile_token_graph
from .replay import perfetto_json
from .spec import Spec
from .token_triage import TICKS_PER_MS, diagnose

CONSERVATIVE_PROFILES = dict(cache_profile='hot-traced', tile_profile='synthetic-cold',
                             unpack_profile='synthetic-cold', wb_profile='dirty-traced',
                             scaled_group_profile='synthetic-resident')


def run(spec: Spec, *, overlap: bool = True, dma_profile: str = 'pi_idle_lower',
        numerics_profile: str = 'synthetic-warm') -> tuple[dict, list]:
    graph = compile_token_graph(spec, full_dma=True, dma_overlap=overlap)
    bounds_path = Path(__file__).parent / 'conservative_bounds.json'
    all_bounds = json.loads(bounds_path.read_text())
    operations = {e.operation for e in graph.events if e.service_ref is not None}
    bounds = {k: v for k, v in all_bounds.items() if k in operations}
    spans: list = []
    report = diagnose(graph, bounds, spans_out=spans,
                      pricing_profiles=dict(CONSERVATIVE_PROFILES, numerics_profile=numerics_profile,
                                            dma_profile=dma_profile))
    report['certified'] = False
    report['certification_reason'] = ('graph incomplete or fitted prices; G3 held-out stays EXTRAPOLATED '
                                      'until within 3% on console runs')
    return report, spans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True, help='t64.tick.arch.v1 JSON file')
    parser.add_argument('--out', required=True, help='output directory (created)')
    parser.add_argument('--no-overlap', action='store_true', help='serialize SP DMA (default models overlap)')
    parser.add_argument('--dma-profile', default='pi_idle_lower',
                        choices=('pi_idle_lower', 'pi_stream_lower', 'pi_idle_upper', 'pi_stream_upper'))
    parser.add_argument('--numerics-profile', default='synthetic-warm',
                        choices=('synthetic-warm', 'synthetic-pi-idle', 'synthetic-pi-stream'))
    args = parser.parse_args()
    spec = Spec.parse(Path(args.spec).read_text())
    report, spans = run(spec, overlap=not args.no_overlap, dma_profile=args.dma_profile,
                        numerics_profile=args.numerics_profile)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'report.json').write_text(json.dumps(report, indent=2, sort_keys=True))
    (out / 'timeline.perfetto.json').write_text(perfetto_json(tuple(spans), TICKS_PER_MS * 1000))
    print(f"events={report['events']} priced={report['priced_events']} unpriced={report['unpriced_events']} "
          f"priced_only_ms={report['priced_only_replay_ms']:.3f} certified={report['certified']} -> {out}")


if __name__ == '__main__':
    main()
