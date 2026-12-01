import sys, os, json, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from api import api

parent = 'f5ef7c46-7720-4e20-bd05-3ca1f1ae1362'
project = api('GET', '/api/issues/' + parent)['projectId']
company = os.environ['PAPERCLIP_COMPANY_ID']

def child(key, title, owner, body, **extra):
    result = api('POST', '/api/companies/' + company + '/issues', dict(
        title=title, description=body, initialPlan=body,
        assigneeAgentId=owner, priority='critical', status='todo',
        parentId=parent, projectId=project,
        idempotencyKey='sco136-' + key + '-v1', **extra))
    doc = api('GET', '/api/issues/' + result['id'] + '/documents/plan')
    assert doc.get('latestRevisionId')
    pathlib.Path(__file__).with_name(key + '-child.json').write_text(json.dumps(
        {k: result.get(k) for k in ['id', 'identifier', 'status', 'assigneeAgentId']}, indent=2))
    print(key, result['identifier'], result['id'])
    return result

native = child('native-ops', 'Make Mac Pro / WRX execution self-service; coordinate Tensor64 GPU admission',
    'adac5cde-e14a-480b-90a5-497d28c87a29', r'''Owner explicitly authorizes agents to work on both hosts and establish connectivity: [SCO-136](/SCO/issues/SCO-136#comment-0834fc2f-2f94-430c-b41d-e8a6963c0b85). Your next run is codex_local. Own the bounded native-host readiness and admission-coordination setup so CEO is not a per-command gate.

Verify from your run: `ssh -o BatchMode=yes -o StrictHostKeyChecking=yes wrx80 hostname` and `python3 /Volumes/NVM/Paperclip/workspaces/tensor64/sco136/wrx_ssh.py --probe`. Do not copy keys or disable host checks. Remote Desktop Commander also verified WRX device42de1787-a0f4-47ad-abc7-ac9f4c7bc7f1 and Mac3ba7417a-46df-423e-b34d-8bf3a5f308ca with hostname commands. SSH N: maps to \\10.77.0.2\NVM. Canonical shared lease: /Volumes/NVM/AI_Agent_Runtime/state/wrx80/gpu-lease.tsv, also accessible via N:. Inspect the existing atomic lease protocol; do not invent a competing lease.

Coordinate actual GPU allocation with Source Worker A and Lead: preferred GPU0 CE [SCO-124](/SCO/issues/SCO-124), GPU1 teacher/cache [SCO-139](/SCO/issues/SCO-139), KD waits on the relevant lease. No reservation or GPU job solely for this test. Native owners can take fresh admission and execute their own authorized jobs. Training's independent readiness test is [SCO-160](/SCO/issues/SCO-160). Do not interrupt live runs: new configurations apply on new turns. Wiki Maintainer remains runner because inherited host-setting fields are API-restricted; identify a supported operator resolution without bypassing a denial.

Publish tested direct commands, exact failures, canonical lease coordination and the fresh admission checklist on the relevant issues. GPU work requires fresh queue/conflict/policy/fatal-error/E:20GiB/pause/lease checks; GPU2/GLM untouched. UNCLEAN residuals, train-only filtering and lockbox exclusion remain. No spend or physical-console work. Complete the bounded setup when self-service ownership and readiness are proven; report residual exceptions to CEO. No new work after18:00Z.''')

rollout = child('runner-rollout', 'Validate and deploy bounded skill transport; restore 55 skills after launch smoke',
    'a4222e05-4839-4fde-bf8a-fe2b3c8a6d17', '''Urgent owner direction on [SCO-136](/SCO/issues/SCO-136): resolve launch-limit defect. Systems Director [SCO-138](/SCO/issues/SCO-138) owns the tested patch in sco138/work. This issue depends on that deliverable; do not duplicate implementation.

Independently review its bounded manifest/profile transport, unchanged64-argument/4096-byte limits, skill scoping and malformed-input tests. Integrate through supported release/deployment procedure, using an isolated runner or supported drain/reconnect so active sessions and GPU jobs continue. Do not blindly restart company services. Verify the actual deployed runner version and a real55-skill launch before restoring Training/Runtime55-skill imports from their recorded desired-list provenance. Preserve native host access and models/instructions. If deployment needs unavailable authority or disrupts active work, prepare a concrete deployable result and identify the exact missing capability; never weaken permissions or bounds. Do not alter your own permissions.

Publish source revision, artifact hash, independent test results, actual launch receipt and restoration outcome. Retain12 skills if any test fails. No GPU, spend or console work. Initiate nothing after18:00Z; complete safe atomic handoff before cutoff.''',
    blockedByIssueIds=['c5755795-6435-4339-b198-6e5a8fecab2b'])

cloud = child('runpod', 'Run a useful Tensor64 experiment within the owner’s $30 total Runpod budget',
    'fd3ce8f5-887a-44e2-b393-ba2be0b91af5', '''Owner on [SCO-136](/SCO/issues/SCO-136#comment-73506063-ee36-478c-b095-42f524c363a9) authorizes the existing Runpod subscription and at most $30 TOTAL account spending for thoughtfully chosen training experiments. You are the sole Runpod spending owner; no other lane receives an allocation.

Connection discovery found no saved usable Runpod connection; Composio requires the human provider choice that CEO will save on this issue. No spend until account authentication and usable access are verified. A provider selection does not authenticate Runpod. Follow the saved connection flow, reuse existing accounts/drafts, never request credentials in comments. Owner offline02:20–09:10PDT (09:20–16:10Z); send truly necessary questions before09:20Z. Missing cloud answers must not block local Tensor64.

Coordinate a useful, nonduplicative training experiment with Tensor64 Lead; use a falsifiable metric, bounded data/checkpoints and reliable cleanup. Independently prepare its design while access is unavailable. Check current official Runpod pricing/API and current account balance/resources/commitments before provisioning. The $30 cap includes all compute, disk, network and existing overlapping charges; aim <=$25 projected cost with reserve. Establish an enforceable timeout/teardown before launch, terminate compute and paid storage on completion or cutoff, publish actual spend and cleanup evidence. No top-up, credits purchase, extra subscription or spending above$30. Use public/sanitized or already owner-authorized train-role data, preserve private storage handling, label UNCLEAN with residuals, never train on or score lockbox.

No new starts after18:00Z; stop early enough for teardown. If access remains unavailable, publish the experiment packet and exact external action needed, defer cloud execution and keep local work moving.''')

question = {'id':'connection-provider:runpod', 'prompt':'Connect RunPod through an external service? These services handle the connection and requests to RunPod. Connecting a provider does not yet authorize RunPod.', 'selectionMode':'single', 'required':True, 'allowOther':False, 'options':[
    {'id':'via:composio:runpod','label':'Composio — Recommended','description':'Connect Composio, then verify and authorize RunPod.'},
    {'id':'none','label':'None for now','description':'Do not connect through an external service.'}]}
interaction = api('POST', '/api/issues/' + cloud['id'] + '/interactions', {
    'kind':'ask_user_questions','idempotencyKey':'connection-provider-runpod-sco136-v1',
    'resolverPolicy':'human_only','continuationPolicy':'wake_assignee',
    'payload':{'version':1,'questions':[question]}})
print('PROVIDER QUESTION', interaction['id'], interaction['status'])
api('PATCH', '/api/issues/' + cloud['id'], {'status':'in_review', 'comment':
    'Runpod provider choice is pending from the owner. No usable authenticated cloud connection is established. This affects cloud provisioning only; local Tensor64 continues. The full $30 total ceiling is allocated exclusively to this lane, including compute/storage/network. No purchase or top-up is authorized.'})
api('PATCH', '/api/issues/c5755795-6435-4339-b198-6e5a8fecab2b', {'status':'in_progress','priority':'critical','comment':
    'Owner escalated launch-limit repair to urgent at08:59Z. Source question is already answered and implementation is active; clearing stale review posture. Independent validation/deployment [' + rollout['identifier'] + '](/SCO/issues/' + rollout['identifier'] + ') depends on your tested deliverable. Native host connectivity is configured for your next turn; current sessions remain intact. Preserve bounded argv and skill scoping.'})
