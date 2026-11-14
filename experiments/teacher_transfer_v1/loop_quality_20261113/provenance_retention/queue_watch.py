#!/usr/bin/env python3
"""One finite queue notifier with serialized, bounded artifact-rescue jobs."""
import json, pathlib, subprocess, sys, time
HERE=pathlib.Path(__file__).resolve().parent
MAIL='/Volumes/NVM/AI_Coding_Projects/zagent/bin/peer-mail'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5','-o','ServerAliveInterval=5','-o','ServerAliveCountMax=2','WRX80']

def notify(subject,body):
    p=subprocess.run([MAIL,'send','--role','tensor64-lead','--sender','t64-quality-queue'],input=subject+'\n'+body+'\n',text=True,capture_output=True,timeout=20)
    if p.returncode: raise RuntimeError('notification failed '+p.stderr[-500:])

def remote(mode):
    return json.loads(subprocess.run(SSH+['/home/tech/t64-venv/bin/python','-',mode],input=(HERE/'queue_control.py').read_bytes(),capture_output=True,timeout=20,check=True).stdout)

def run():
    if sys.argv[1:]==['--check']:
        print(json.dumps(remote('check'),sort_keys=True)); return
    if sys.argv[1:]: raise SystemExit('usage: queue_watch.py [--check]')
    deadline=time.monotonic()+43200; previous={}; failures={}; ended=set(); error=None
    while time.monotonic()<deadline:
        try:
            result=remote('tick'); error=None
            for item,detail in result['failures'].items():
                if failures.get(item)!=detail:
                    notify('15–18 rescue copy error '+item,detail); failures[item]=detail
            for item,status in result['items'].items():
                old=previous.get(item)
                if status!=old and (status.startswith('PRESERVED ') or status.startswith('FAILED ')):
                    notify('15–18 rescue '+item,status)
                previous[item]=status
            for gpu,data in result['gpu'].items():
                if not data['running'] and gpu not in ended:
                    notify('15–18 GPU'+gpu+' queue ended',data['status']); ended.add(gpu)
            if len(ended)==2 and all(s!='COPYING' and s!='READY' for s in result['items'].values()):
                for item,status in result['items'].items():
                    if status=='NOT_READY': notify('15–18 rescue missing '+item,'No finished source/receipt found after queue ended; inspect backups.')
                return
        except Exception as e:
            msg=type(e).__name__+': '+str(e)
            if msg!=error:
                try: notify('15–18 queue rescue/notification error',msg)
                except Exception as ne: print('notification failed',ne,flush=True)
                error=msg
        time.sleep(30)
    notify('15–18 queue notifier deadline exceeded','12h finite service expired; inspect queue and rescue jobs.')

if __name__=='__main__': run()
