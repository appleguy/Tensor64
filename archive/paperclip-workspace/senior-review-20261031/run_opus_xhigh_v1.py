#!/usr/bin/env python3
"""One exact read-only subscription AGY senior review. Never repeats ambiguous sends."""
import datetime,hashlib,json,os,pathlib,subprocess
root=pathlib.Path('/Volumes/NVM/Paperclip/workspaces/tensor64/senior-review-20261031')
packet=root/'EVIDENCE_PACKET_v1.md'
manifest=json.loads((root/'SOURCE_MANIFEST_v1.json').read_text())
p_sha=hashlib.sha256(packet.read_bytes()).hexdigest()
assert p_sha==manifest['packetSha256']
out=root/'OPUS_XHIGH_v1.raw.json'
err=root/'OPUS_XHIGH_v1.stderr.txt'
receipt=root/'OPUS_XHIGH_v1.receipt.json'
assert not any(p.exists() for p in (out,err,receipt)), 'Existing result or ambiguous send: refuse replay'
prompt="""You are the independent Claude Opus 5.5 xhigh senior reviewer for a physical N64 language-model project. Work in READ-ONLY plan mode. Read ONLY the local file EVIDENCE_PACKET_v1.md in the current directory, no other sources, browsing, private transcripts or unrelated project files. It contains 9 hash-pinned sources, historic Sol/Astra advice and current status. Produce your own 1-3 page technical recommendation using its requested five headings and PHYS/HOST/SIM/ANALYTIC/ADVICE evidence labels. For each top recommendation give one falsifiable experiment, expected directional signal, time/byte/quality stop bound and exact source pointer. Focus on real >=1.0 committed useful token/s N64 and strict 7,597,480 B memory and data integrity, not benchmark vanity. You are permitted to read the packet only. Do not edit files, call providers, run models, submit GitHub/Paperclip work, use locked data or deploy code. No background tasks. Return the full review in this response, not another plan to produce it."""
args=['/opt/homebrew/bin/agy','--model','claude-opus-5-5-high','--effort','xhigh',
      '--mode','plan','--sandbox','--output-format','json','--print-timeout','600s','--print',prompt]
env={k:v for k,v in os.environ.items() if not k.startswith(('PAPERCLIP_','OPENAI_API_KEY','ANTHROPIC_API_KEY','GEMINI_API_KEY'))}
start=datetime.datetime.now(datetime.timezone.utc).isoformat()
with open(out,'xb') as stdout,open(err,'xb') as stderr:
    os.chmod(out,0o600);os.chmod(err,0o600)
    try:
        r=subprocess.run(args,cwd=root,env=env,stdout=stdout,stderr=stderr,timeout=630,check=False)
        code=r.returncode; timeout=False
    except subprocess.TimeoutExpired:
        code=124;timeout=True
rec={'createdUtc':start,'finishUtc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
     'model':'claude-opus-5-5-high','effort':'xhigh','execution':'agy plan sandbox print',
     'packetSha256':p_sha,'exitCode':code,'timedOut':timeout,
     'rawSha256':hashlib.sha256(out.read_bytes()).hexdigest(),
     'rawBytes':out.stat().st_size,'stderrBytes':err.stat().st_size,
     'providerSendUncertain':bool(timeout or code)}
with receipt.open('xb') as f:f.write((json.dumps(rec,indent=2)+'\n').encode())
os.chmod(receipt,0o600)
print(json.dumps({'exit':code,'timedOut':timeout,'bytes':rec['rawBytes'],
                  'rawSha256':rec['rawSha256'],'stderrBytes':rec['stderrBytes'],
                  'receipt':str(receipt),'result':str(out),'replayProhibited':rec['providerSendUncertain']}))
