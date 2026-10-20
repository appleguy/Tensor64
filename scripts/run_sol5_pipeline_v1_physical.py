#!/usr/bin/env python3
"""SOL5 upload+passive completion+strict capture, one SC64 lock, no staging."""
from __future__ import annotations
import argparse,contextlib,datetime as dt,hashlib,json,shutil,signal,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import sc64_live as live
from sc64_lock import sc64_session
from run_e2e_decoder_v1_physical import Tee,wait_for_guest_save
from experiments.t64_quality.verify_sol5_pipeline_sram_v1 import verify
from experiments.t64_quality.verify_sol5_stream_ffn_sram_v1 import verify as verify_stream


def validate_build(b:Path)->dict:
    """Reject corrupt or obsolete numerical-oracle bindings before touching SC64."""
    meta=json.loads((b/'manifest.json').read_text())
    schema=meta.get('schema');prefix={'tensor64-e2e-decoder-build-v1':'t64rom1:e2e','tensor64-sol5-stream-ffn-build-v1':'t64rom1:sol5kn'}.get(schema)
    if prefix is None:raise ValueError('unsupported SOL5 build schema')
    for name,key in [('e2e_decoder_v1.z64','rom_sha256'),('e2e_decoder_v1.elf','elf_sha256'),('expected.json','expected_sha256')]:
        if hashlib.sha256((b/name).read_bytes()).hexdigest()!=meta.get(key):raise ValueError('build file digest mismatch: '+name)
    if meta['source_sha256'].get('expected.json')!=meta['expected_sha256']:raise ValueError('oracle not bound to ROM source identity')
    fp=hashlib.sha256(json.dumps(meta['source_sha256'],sort_keys=True).encode()).hexdigest()
    if fp!=meta.get('source_fingerprint') or meta['rom_build_id']!=prefix+fp[:20]:raise ValueError('build source fingerprint mismatch')
    rom=(b/'e2e_decoder_v1.z64').read_bytes()
    if len(rom)!=meta['rom_bytes'] or rom[:4]!=bytes.fromhex('801f0705') or rom[0x3b:0x3e]!=b'NZL' or meta['rom_build_id'].encode() not in rom:raise ValueError('ROM identity/header mismatch')
    if meta.get('physical_upload_performed') is not False or meta.get('physical_measurement_taken') is not False:raise ValueError('not a build-only manifest')
    if schema=='tensor64-e2e-decoder-build-v1' and (meta.get('harness')!='sol5_full_context_v1' or meta.get('full_context')!=128):raise ValueError('not the full-context SOL5 probe')
    return meta

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--build',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--manual-reset-in-session',action='store_true',help='operator is present; upload without reboot, then Reset while this lock/listener remain active')
    p.add_argument('--wait-lock',type=float,default=300.0,help='seconds to wait for lock if held')
    a=p.parse_args();live.guard()
    b=a.build.resolve();out=a.output.resolve();meta=validate_build(b)
    if meta.get('video_heartbeat_hz')!=1 and not (meta.get('vi_mode_word') and meta.get('vi_mode_patch')):
        raise ValueError('Owner requested visible status: rebuild with the one-second video heartbeat before uploading')
    if out.exists():raise ValueError('evidence is create-only')
    with sc64_session(
        f"{b.name} ({meta.get('gemv_variant','sol5_baseline')}) upload/passive-capture; <=20min; no staged ROM",
        wait_timeout=a.wait_lock,
        hold_timeout=1200.0,
        preflight_ping=not a.manual_reset_in_session,
        teardown_reboot=not a.manual_reset_in_session,
    ) as session:
        proc=None;receipt={};start=time.monotonic()
        def expired(*_):
            if receipt.get('guest_fatal'):
                raise RuntimeError(receipt['guest_fatal']+'; USB dump retained, no SRAM scrape')
            raise TimeoutError('SOL5 session deadline: no staged continuation')
        old_handler=signal.signal(signal.SIGALRM,expired);signal.alarm(1180)
        try:
            out.mkdir(parents=True,exist_ok=False)
            for n in ['manifest.json','e2e_decoder_v1.z64','e2e_decoder_v1.elf','expected.json']:shutil.copyfile(b/n,out/n)
            receipt={'started_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'rom_sha256':meta['rom_sha256'],
                'physical_upload_performed':False,'physical_measurement_taken':False,'status':'starting',
                'SC64_lock':'/tmp/tensor64-sc64-supervisor.lock','staged_mode':False,'session_limit_seconds':1180,
                'manual_reset_in_same_locked_session':a.manual_reset_in_session,
                'AUX_or_SRAM_polled_during_execution':False}
            def save(): (out/'run_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
            save()
            # Do not replace SDRAM until the current guest proves warm-reboot control.
            device=live.choose_serial_device(None)
            with live.RawSC64Serial(device,2.0) as link:
                link.resync();ping=link.aux(live.AUX_PING)
            receipt['pre_upload_aux_ping']=ping;save()
            if (not ping['command_complete'] or ping['echo']!=live.AUX_PING) and not a.manual_reset_in_session:
                raise RuntimeError('current guest AUX unresponsive; no ROM uploaded')
            port=live.choose_port();receipt['port']=port;save()
            print('SC64 locked; '+('operator Reset arranged' if a.manual_reset_in_session else 'current guest AUX responds')+'. Uploading and capturing in this session.',flush=True)
            args=['upload']+([] if a.manual_reset_in_session else ['--reboot'])+['--save-type','sram','--no-shadow',str(b/'e2e_decoder_v1.z64')]
            cp=live.deployer_cmd(port,args,timeout=120)
            (out/'upload.log').write_text(cp.stdout+cp.stderr);live.print_cp(cp)
            receipt['physical_upload_performed']=cp.returncode==0;save()
            if cp.returncode:raise RuntimeError('upload failed')
            proc=live.debug_process(port)
            if a.manual_reset_in_session:print('SOL5_LISTENER_READY: operator may press N64 Reset now; upload and capture stay in this same locked session.',flush=True)
            budget=max(1,1120-(time.monotonic()-start))
            guest_tail=''
            def guest_output(chunk,**kwargs):
                nonlocal guest_tail
                print(chunk,**kwargs)
                guest_tail=(guest_tail+chunk)[-512:]
                if not receipt.get('guest_fatal') and ('ASSERTION FAILED:' in guest_tail or 'RSP CRASH |' in guest_tail or 'SOL5,GUEST_FAILED_IDLE,1' in guest_tail):
                    receipt['guest_fatal']='guest assertion/RSP crash/failed-idle observed';save()
                    # Drain the diagnostic register dump before ending the failed session.
                    signal.setitimer(signal.ITIMER_REAL,1.0)
            with (out/'guest_usb.log').open('w') as log:terminal,cancelled=wait_for_guest_save(proc,budget,None,log,emit=guest_output)
            live.terminate_child(proc);proc=None
            receipt['terminal_usb_line']=terminal;receipt['passive_completion_observed']=terminal is not None;save()
            if terminal is None:raise RuntimeError('guest did not complete: no SRAM scrape or staged continuation')
            with (out/'capture.log').open('w') as log:
                with contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
                    rc=live.capture(port,out/'capture',b/'e2e_decoder_v1.elf')
            if rc:raise RuntimeError('capture failed')
            verify_fn=verify_stream if meta['schema']=='tensor64-sol5-stream-ffn-build-v1' else verify
            report=verify_fn(out/'capture/telemetry.sav',out/'e2e_decoder_v1.z64',out/'manifest.json',out/'e2e_decoder_v1.elf',out/'expected.json')
            (out/'strict.json').write_text(json.dumps(report,indent=2,sort_keys=True)+'\n')
            receipt.update(status=report['status'],physical_measurement_taken=True,sram_sha256=report['sram_sha256'])
            print(json.dumps({'status':report['status'],'ms_per_token':report.get('mean_ms_per_decoded_token'),'tokens_per_s':report.get('tokens_per_s'),'streamed_ffn_cases':report.get('cases'),'evidence':str(out)},indent=2),flush=True)
        except BaseException as e:
            receipt.update(status='failed',error=f'{type(e).__name__}: {e}');raise
        finally:
            live.terminate_child(proc)
            receipt['completed_utc']=dt.datetime.now(dt.timezone.utc).isoformat();receipt['locked_session_seconds']=time.monotonic()-start
            if out.exists():(out/'run_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
            signal.alarm(0);signal.signal(signal.SIGALRM,old_handler)

if __name__=='__main__':main()
