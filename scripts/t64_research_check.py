#!/usr/bin/env python3
"""Efficiency check for steered Tensor64 research lanes (docs/RESEARCH_LANE_STEERING.md).

Reads LEDGER.tsv / ATTEMPTS.tsv / RESULT.md in each lane dir that has a STEERED marker,
appends a digest row per lane, mails tensor64-lead once per lane+flag per 12 h, writes STOP
on a hard overrun and drops PACE-EXEMPT from lanes that keep no ledger.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, time

LANES = '/Volumes/NVM/AI_Agent_Runtime/state/t64-lanes'
STATE = '/Volumes/NVM/AI_Agent_Runtime/state/t64-research'
CITY = '/Volumes/NVM/GasCity'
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
    # A re-scaffolded lane (new STEERED marker) is a new question: reset its counters so a
    # fresh lane is not flagged from the previous lane's history under the same name.
    try:
        marker = os.stat(os.path.join(d, 'STEERED')).st_mtime
    except OSError:
        marker = 0
    name = os.path.basename(d)
    b = base.get(name)
    if b is None or b.get('steered_mtime') != marker:
        b = base[name] = {'k0': k, 'hash': h, 'changes': 0, 'steered_mtime': marker}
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


def send_mail(city, body):
    """Send the flag digest to tensor64-lead over the native Gas City mail transport.

    `gc mail` is the fleet's inter-agent transport (peer-mail is retired). The job runs
    from ztick outside the city, so pass the city explicitly and verify its binary first.
    """
    gc = shutil.which('gc') or '/Volumes/NVM/AI/Ops/bin/gc'
    if not os.path.exists(gc):
        print('gc mail unavailable: no gc binary on PATH')
        return False
    try:
        p = subprocess.run([gc, 'mail', 'send', '--city', city, '-s',
                            't64-research-check: steered research lanes flagged',
                            'tensor64-lead', body],
                           text=True, capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        print('gc mail send timed out')
        return False
    if p.returncode != 0:
        print(f'gc mail send failed: {(p.stderr or p.stdout).strip()[:300]}')
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lanes', default=LANES)
    ap.add_argument('--state', default=STATE)
    ap.add_argument('--city', dest='mail_city', default=CITY, help='Gas City directory for gc mail')
    ap.add_argument('--dry-run', action='store_true', help='print only: no mail, STOP or marker changes')
    ap.add_argument('--no-mail', action='store_true', help='write digest and markers but send no mail')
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
    digest, mail, pending = [], [], []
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
                pending.append(k)
                mail.append(f"{name} {fl}: passes {r['passes']}/{r['budget']}, ledger rows {r['rows']}, "
                            f"dry {r['dry']}. Last fact: {r['fact'] or '-'}")
    if a.dry_run:
        return
    if digest:
        with open(os.path.join(a.state, 'digest.tsv'), 'a') as f:
            f.write('\n'.join(digest) + '\n')
    if mail and not a.no_mail:
        body = 't64-research-check → tensor64-lead: steered research lanes flagged\n' + '\n'.join(mail) + \
               '\nFix per docs/RESEARCH_LANE_STEERING.md (re-brief, experiment, or close).\n'
        if not send_mail(a.mail_city, body):
            return
        # Only a delivered flag starts the 12 h dedupe window, so a suppressed or
        # failed send cannot silence the next real notification.
        for k in pending:
            seen[k] = now
    with open(seen_p + '.new', 'w') as f:
        json.dump(seen, f)
    os.replace(seen_p + '.new', seen_p)


if __name__ == '__main__':
    main()
