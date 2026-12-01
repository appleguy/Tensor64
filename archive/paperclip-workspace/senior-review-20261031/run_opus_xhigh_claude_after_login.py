#!/usr/bin/env python3
"""One-use Claude Code subscription Opus xhigh review after explicit auth is restored.

No API fallback; fails before model if not signed in. Original result never overwritten.
"""
import datetime,hashlib,json,os,pathlib,subprocess,sys
P=pathlib.Path(__file__).resolve().parent
packet=P/'EVIDENCE_PACKET_v1.md'
prompt=P/'OPUS_XHIGH_v1.review_prompt.txt'
manifest=json.loads((P/'SOURCE_MANIFEST_v1.json').read_text())
source_hash=hashlib.sha256(packet.read_bytes()).hexdigest()
if source_hash!=manifest['packetSha256']:
    sys.exit('Frozen source hash changed, no model request')
if not prompt.is_file():sys.exit('Prompt file missing')
claude='/opt/homebrew/bin/claude'
config='/Volumes/NVM/Paperclip/backends/claude'
env={k:v for k,v in os.environ.items() if not k.startswith(('PAPERCLIP_','ANTHROPIC_API_KEY','OPENAI_API_KEY','GEMINI_API_KEY','AWS_','GOOGLE_'))}
env['CLAUDE_CONFIG_DIR']=config
status=subprocess.run([claude,'auth','status'],capture_output=True,text=True,timeout=12,env=env)
try: authorized=status.returncode==0 and json.loads(status.stdout)['loggedIn'] is True
except Exception:authorized=False
if not authorized:
    print(json.dumps({'status':'blocked_no_subscription_oauth','model':'claude-opus-5-5','effort':'xhigh','providerSend':False}))
    sys.exit(2)
raw=P/'OPUS_XHIGH_CLAUDE_v1.raw.json'
stderr=P/'OPUS_XHIGH_CLAUDE_v1.stderr.txt'
receipt=P/'OPUS_XHIGH_CLAUDE_v1.receipt.json'
if any(x.exists() for x in (raw,stderr,receipt)):
    sys.exit('prior result/ambiguous launch detected; refuse replay')
args=[claude,'--print','--model','claude-opus-5-5','--effort','xhigh','--permission-mode','plan',
      '--output-format','json','--max-turns','12',prompt.read_text()]
beg=datetime.datetime.now(datetime.timezone.utc).isoformat()
with raw.open('xb') as out, stderr.open('xb') as err:
    os.chmod(raw,0o600);os.chmod(stderr,0o600)
    try:
        r=subprocess.run(args,cwd=P,env=env,stdout=out,stderr=err,timeout=1650,check=False)
        code=r.returncode;timed_out=False
    except subprocess.TimeoutExpired:
        code=124;timed_out=True
source={'startUtc':beg,'endUtc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'modelRequested':'claude-opus-5-5','effortRequested':'xhigh','route':'claude_code_subscription_cli',
        'packetSha256':source_hash,'exitCode':code,'timedOut':timed_out,
        'rawSha256':hashlib.sha256(raw.read_bytes()).hexdigest(),'rawBytes':raw.stat().st_size,
        'stderrBytes':stderr.stat().st_size,'sendAmbiguousOrFailed':bool(code or timed_out)}
with receipt.open('xb') as f:f.write((json.dumps(source,indent=2)+'\n').encode())
receipt.chmod(0o600)
print(json.dumps({'status':'finished' if code==0 else 'not_accepted','receipt':str(receipt),
                  'rawSha256':source['rawSha256'],'exitCode':code,'timedOut':timed_out}))
