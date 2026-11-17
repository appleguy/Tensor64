"""Per-source epochs for a planned token budget, failing on any source over its cap.

A manifest gives unique tokens per source, an epoch cap per source, tokens per
update, and a piecewise mix (phases, each ending at a step; the last has no end).
Epoch = tokens drawn from a source / unique tokens of that source.

  python3 tools/corpus_exposure.py MANIFEST.json --budget 6.5e9 --budget 13e9
Exit 1 if any source exceeds its cap at any budget. Default caps: retro 4, others 2.
"""
import argparse
import json
import sys

DEFAULT_CAPS = {'retro': 4.0}
OTHER_CAP = 2.0


def epochs(manifest, budget_tokens):
    """{source: epochs} after budget_tokens, walking the phases in order."""
    per = manifest['tokens_per_step']
    drawn = {s: 0.0 for s in manifest['sources']}
    done = 0.0
    for ph in manifest['phases']:
        end = ph.get('until_step')
        room = budget_tokens - done
        if end is not None:
            room = min(room, end * per - done)
        if room <= 0:
            continue
        if abs(sum(ph['mix'].values()) - 1) > 1e-6:
            raise ValueError(f"phase mix does not sum to 1: {ph['mix']}")
        for s, share in ph['mix'].items():
            drawn[s] += room * share
        done += room
    if done < budget_tokens:
        raise ValueError('last phase must have no until_step')
    return {s: drawn[s] / manifest['sources'][s]['unique_tokens'] for s in drawn}


def cap_of(manifest, source):
    c = manifest['sources'][source].get('cap')
    return c if c is not None else DEFAULT_CAPS.get(source, OTHER_CAP)


def check(manifest, budget_tokens):
    """(rows, ok); rows are (source, epochs, cap, over)."""
    e = epochs(manifest, budget_tokens)
    rows = [(s, e[s], cap_of(manifest, s), e[s] > cap_of(manifest, s)) for s in e]
    return rows, not any(r[3] for r in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('manifest')
    ap.add_argument('--budget', type=float, action='append', required=True, help='tokens (repeatable)')
    a = ap.parse_args()
    manifest = json.load(open(a.manifest))
    ok = True
    for b in a.budget:
        rows, good = check(manifest, b)
        ok &= good
        print(f'budget {b / 1e9:.4g}B tokens ({b / manifest["tokens_per_step"]:.0f} steps)')
        for s, e, cap, over in rows:
            print(f'  {s:12s} {e:7.3f} epochs  cap {cap:g}  {"OVER" if over else "ok"}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
