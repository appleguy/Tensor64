#!/usr/bin/env python3
"""Single SSH tick: observe queue and optionally start one finite rescue job."""
import hashlib, importlib.util, json, os, pathlib, subprocess, sys
sys.dont_write_bytecode=True
R=pathlib.Path('/srv/wrx-windows/T/Tensor64/b-vi34-sqresume')
Q=R/'seeds/quality-queue-15-18'
D=pathlib.Path('/srv/wrx-windows/T/Tensor64/quality-queue-preservation-v1')
SCRIPT=D/'rescue-v3.py'
SCRIPT_SHA='5f4dbe66b9fd21976c81f3b0073b014f968a0b193a82f1dc6958b3862121e31c'
ITEMS=('sqce17','sqmix17','sqce18','sqmix18')

def live(pid):
    try: os.kill(pid,0); return True
    except ProcessLookupError: return False

def load_verifier():
    if hashlib.sha256(SCRIPT.read_bytes()).hexdigest()!=SCRIPT_SHA: raise ValueError('rescue script pin mismatch')
    spec=importlib.util.spec_from_file_location('queue_rescue',SCRIPT)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m

def tick(start):
    verifier=load_verifier(); result={'gpu':{},'items':{},'failures':{}}
    for gpu in (0,1):
        pid=int((Q/f'gpu{gpu}.pid').read_text().strip())
        p=subprocess.run(['ps','-p',str(pid),'-o','args='],text=True,capture_output=True,timeout=5)
        if p.returncode not in (0,1): raise ValueError('ps failed')
        running=p.returncode==0 and 'worker.sh' in p.stdout
        result['gpu'][str(gpu)]={'running':running,'status':(Q/f'gpu{gpu}.status').read_text()[-4096:]}
    running_job=False; attempts={}
    for item in ITEMS:
        root=D/('job-'+item); dirs=sorted(root.glob('attempt-*')) if root.is_dir() else []
        attempts[item]=len(dirs)
        if dirs:
            claim=dirs[-1]; exitfile=claim/'exit'; pidfile=claim/'pid'
            if not exitfile.is_file():
                if pidfile.is_file() and live(int(pidfile.read_text())):
                    result['items'][item]='COPYING'; running_job=True; continue
                result['items'][item]='FAILED missing live copy handle'; continue
            rc=exitfile.read_text().strip(); log=(claim/'log').read_text()[-1000:]
            if rc!='0': result['failures'][item]='attempt='+str(len(dirs))+' rc='+rc+' '+log.strip()
        receipts=sorted(D.glob(item+'-*/receipt.json'))
        if len(receipts)>1: raise ValueError('multiple receipts '+item)
        if receipts:
            try:
                receipt=verifier.verify_receipt(receipts[0].parent)
                if receipt['item']!=item: raise ValueError('receipt item mismatch')
                result['items'][item]='PRESERVED '+receipt['checkpoint_sha256']
            except Exception as e:
                result['items'][item]='FAILED invalid receipt '+str(e)
            continue
        if dirs and dirs[-1].joinpath('exit').is_file() and dirs[-1].joinpath('exit').read_text().strip()=='0':
            result['items'][item]='FAILED copy exited without receipt'; continue
        if len(dirs)>=3: result['items'][item]='FAILED retry limit'; continue
        ready=all(p.is_file() for p in (R/('out-'+item)/'final.pt',R/('out-'+item)/'final.sha',R/('exp-'+item)/'manifest.json',R/'seeds'/('panel-'+item+'t75')/'summary.json'))
        result['items'][item]='READY' if ready else 'NOT_READY'
    if start and not running_job:
        for item in ITEMS:
            if result['items'][item]!='READY': continue
            root=D/('job-'+item); root.mkdir(exist_ok=True)
            claim=root/('attempt-'+str(attempts[item]+1)); claim.mkdir()
            log=(claim/'log').open('xb')
            # One bounded copy process; KILL follows TERM if necessary; exit receipt is atomic.
            cmd='timeout --kill-after=10s 600s /home/tech/t64-venv/bin/python -u "$1" "$2"; s=$?; printf "%s\\n" "$s" > "$3/exit.tmp"; mv "$3/exit.tmp" "$3/exit"; exit "$s"'
            p=subprocess.Popen(['/bin/bash','-c',cmd,'rescue',str(SCRIPT),item,str(claim)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
            (claim/'pid').write_text(str(p.pid)+'\n'); log.close()
            result['items'][item]='COPYING'; break
    return result

if __name__=='__main__':
    if len(sys.argv)!=2 or sys.argv[1] not in ('check','tick'): raise SystemExit('usage: queue_control.py check|tick')
    print(json.dumps(tick(sys.argv[1]=='tick'),sort_keys=True))
