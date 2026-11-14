#!/usr/bin/env python3
"""Efficiency check for steered Tensor64 research lanes (docs/RESEARCH_LANE_STEERING.md).

Reads LEDGER.tsv / ATTEMPTS.tsv / RESULT.md in each lane dir that has a STEERED marker,
appends a digest row per lane, mails tensor64-lead once per lane+flag per 12 h, writes STOP
on a hard overrun and drops PACE-EXEMPT from lanes that keep no ledger.
"""
import argparse, hashlib, json, os, re, subprocess, time

LANES = '/Volumes/NVM/Paperclip/workspaces/platform-lead-outside/lanes'
STATE = '/Volumes/NVM/AI_Agent_Runtime/state/t64-research'
DEDUPE_S = 12 * 3600


def lines(path):
    try:
        with open(path, errors='replace') as f:
            return [l.rstrip('\n') for l in f if l.strip()]
    except OSError:
        return []


def check(d, base):
    kind = 'decision'
    card = '\n'.join(lines(os.path.join(d, 'TASK.md'))[:60]).lower()
    if 'type: survey' in card or 'type survey' in card:
        kind = 'survey'
    budget_l = lines(os.path.join(d, 'PASS_BUDGET'))
    budget = int(budget_l[0]) if budget_l and budget_l[0].strip().isdigit() else (40 if kind == 'survey' else 12)
    # ATTEMPTS.tsv logs launches, not passes; passes come from the fleet RESULT line
    # "Incomplete: pass <k>, ..." relative to the k seen when steering began, or from RESULT changes.
    result = (lines(os.path.join(d, 'RESULT.md')) or [''])[0]
    m = re.search(r'\bpass (\d+)', result)
    k = int(m.group(1)) if m else None
    h = hashlib.sha1(result.encode()).hexdigest()[:12]
    b = base.setdefault(os.path.basename(d), {'k0': k, 'hash': h, 'changes': 0})
    if b['k0'] is None and k is not None:
        b['k0'] = k - 1
    if h != b['hash']:
        b['hash'], b['changes'] = h, b['changes'] + 1
    passes = max(b['changes'], (k - b['k0']) if k is not None and b['k0'] is not None else 0)
    led = [r.split('\t') for r in lines(os.path.join(d, 'LEDGER.tsv'))[1:]]
    deltas = [r[4].strip() if len(r) > 4 else '' for r in led]
    dry = 0
    for x in reversed(deltas):
        if x != 'none':
            break
        dry += 1
    flags = []
    if passes - len(led) >= 2:
        flags.append('no-ledger')
    if kind == 'decision' and dry >= 3:
        flags.append('dry')
    if passes >= budget:
        flags.append('budget')
    if deltas and deltas[-1] == 'resolved' and result.startswith('Incomplete'):
        flags.append('resolved-open')
    hard = passes >= 1.5 * budget or (kind == 'decision' and dry >= 5)
    last = led[-1] if led else []
    return dict(kind=kind, budget=budget, passes=passes, rows=len(led), dry=dry, flags=flags, hard=hard,
                fact=(last[5] if len(last) > 5 else '')[:160], result=result[:120])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', default=LANES)
    ap.add_argument('--state', default=STATE)
    ap.add_argument('--dry-run', action='store_true', help='print only: no mail, STOP or marker changes')
    a = ap.parse_args()
    os.makedirs(a.state, exist_ok=True)
    seen_p = os.path.join(a.state, 'mailed.json')
    try:
        seen = json.load(open(seen_p))
    except (OSError, ValueError):
        seen = {}
    base = seen.setdefault('_base', {})
    now = time.time()
    utc = time.strftime('%Y-%m-%dT%H:%MZ', time.gmtime(now))
    digest, mail = [], []
    for name in sorted(os.listdir(a.lanes)):
        d = os.path.join(a.lanes, name)
        if not os.path.isfile(os.path.join(d, 'STEERED')):
            continue
        r = check(d, base)
        digest.append('\t'.join([utc, name, r['kind'], str(r['passes']), str(r['budget']), str(r['rows']),
                                 str(r['dry']), ','.join(r['flags']) or 'ok', r['fact'], r['result']]))
        if a.dry_run:
            print(digest[-1])
            continue
        if 'no-ledger' in r['flags'] and os.path.exists(os.path.join(d, 'PACE-EXEMPT')):
            os.replace(os.path.join(d, 'PACE-EXEMPT'), os.path.join(d, 'PACE-EXEMPT.lapsed'))
        if r['hard'] and not os.path.exists(os.path.join(d, 'STOP')):
            with open(os.path.join(d, 'STOP'), 'w') as f:
                f.write(f"Stopped by t64_research_check {utc}: passes {r['passes']}/{r['budget']}, "
                        f"{r['dry']} dry ledger rows. Lead re-briefs or closes (docs/RESEARCH_LANE_STEERING.md).\n")
            r['flags'].append('stopped')
        for fl in r['flags']:
            k = f'{name}:{fl}'
            if now - seen.get(k, 0) >= DEDUPE_S:
                seen[k] = now
                mail.append(f"{name} {fl}: passes {r['passes']}/{r['budget']}, ledger rows {r['rows']}, "
                            f"dry {r['dry']}. Last fact: {r['fact'] or '-'}")
    if a.dry_run:
        return
    if digest:
        with open(os.path.join(a.state, 'digest.tsv'), 'a') as f:
            f.write('\n'.join(digest) + '\n')
    if mail:
        body = 't64-research-check → tensor64-lead: steered research lanes flagged\n' + '\n'.join(mail) + \
               '\nFix per docs/RESEARCH_LANE_STEERING.md (re-brief, experiment, or close).\n'
        p = subprocess.run(['peer-mail', 'send', '--role', 'tensor64-lead', '--sender', 't64-research-check'],
                           input=body, text=True, capture_output=True, timeout=60)
        if p.returncode != 0:
            print(f'peer-mail failed: {p.stderr.strip()[:200]}')
            return
    with open(seen_p + '.new', 'w') as f:
        json.dump(seen, f)
    os.replace(seen_p + '.new', seen_p)


if __name__ == '__main__':
    main()
