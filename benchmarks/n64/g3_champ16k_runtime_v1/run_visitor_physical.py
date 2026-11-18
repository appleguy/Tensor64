#!/usr/bin/env python3
"""Run one synthetic visitor session. USB typing is AUX in the idle menu only.

The AUX IRQ resets PI, so never send typing commands after Enter or during
model steps. Each character waits for a guest application acknowledgement.
"""
import argparse, contextlib, hashlib, json, os, re, select, struct, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(ROOT/'scripts'))
import sc64_aux_control as aux
import sc64_live as live
from sc64_lock import sc64_session, require_rom_status
from t64_screens import ScreenPackets, write_screens
from run_sustained_physical import discover_ports, stop_debug_process, validate_extents
DEPLOYER=ROOT/'dist/summercart64_payload/host-tools/sc64deployer'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

class PacketReader:
    def __init__(self,fd,raw,log,screens=None):
        self.fd=fd; self.buf=b''; self.text=b''; self.raw=raw; self.log=log
        self.screens=screens; self.screen_errors=[]
    def wait(self,needle,timeout,start=0):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            if needle in self.text[start:]: return
            readable,_,_=select.select([self.fd],[],[],.25)
            if not readable: continue
            b=os.read(self.fd,65536)
            if not b: continue
            self.raw.write(b); self.raw.flush(); self.buf+=b
            while len(self.buf)>=8:
                indices=[i for tag in (b'CMP',b'ERR',b'PKT') if (i:=self.buf.find(tag))>=0]
                if not indices: self.buf=self.buf[-2:]; break
                i=min(indices); self.buf=self.buf[i:]
                if len(self.buf)<8: break
                n=struct.unpack('>I',self.buf[4:8])[0]
                if n>16*1024*1024: self.buf=self.buf[1:]; continue
                if len(self.buf)<8+n: break
                packet=self.buf[:8+n]; self.buf=self.buf[8+n:]
                if packet[:3]==b'ERR': raise RuntimeError('SC64 error packet: '+repr(packet))
                if packet[:4]==b'PKTU':
                    body=packet[8:]
                    if len(body)<4: raise RuntimeError('short SC64 debug packet')
                    header=struct.unpack('>I',body[:4])[0]
                    if (header & 0xffffff)!=len(body)-4: raise RuntimeError('SC64 debug packet length mismatch')
                    if self.screens is not None:
                        try: self.screens.packet(header>>24,body[4:])
                        except ValueError as exc: self.screen_errors.append(str(exc))
                    if header>>24 == 1:
                        self.text+=body[4:]
                        self.log.write(body[4:].decode('utf-8','replace')); self.log.flush()
        raise TimeoutError('missing '+repr(needle))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',type=Path,required=True); p.add_argument('--base',type=Path,required=True)
    p.add_argument('--verify-rom',type=Path,required=True); p.add_argument('--bank',type=Path,required=True)
    p.add_argument('--bank-sha256',required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prompt',required=True); p.add_argument('--verify-timeout',type=int,default=1200)
    p.add_argument('--wait-lock',type=float,default=3600)
    a=p.parse_args(); prompt=a.prompt.encode('ascii')
    if not prompt or len(prompt)>128 or any(c<32 or c>=127 for c in prompt): raise ValueError('ASCII printable prompt, 1..128 bytes required')
    identity=json.loads((a.build/'build_identity.json').read_text()); base=json.loads((a.base/'manifest.json').read_text())
    if identity.get('host_only') or identity.get('trained_export_manifest_sha256') or base['g3_runtime'].get('synthetic') is False:
        raise ValueError('trained visitor is host-only; this runner is synthetic only')
    rom=a.build/'build/e2e_decoder_v1.z64'; elf=a.build/'build/obj/e2e_decoder_v1.elf'
    if sha(rom)!=identity['rom_sha256'] or sha(elf)!=identity['elf_sha256'] or sha(a.bank)!=a.bank_sha256: raise ValueError('SHA mismatch')
    if base['rom_sha256']!=identity['base_rom_sha256'] or not json.loads((a.build/'icache_alias_check.txt').read_text())['any_overlap'] is False: raise ValueError('base/alias check')
    extents=validate_extents(base['engram_layout']['sector_extents'],a.bank.stat().st_size//512)
    out=a.output; out.mkdir(parents=True,exist_ok=False)
    (out/'inputs.json').write_text(json.dumps({'rom':sha(rom),'elf':sha(elf),'bank':a.bank_sha256,'extents':extents,'prompt':a.prompt,'synthetic':True},indent=2)+'\n')
    live.guard()
    require_rom_status(a.verify_rom)
    require_rom_status(rom)
    with sc64_session('synthetic visitor live demo',wait_timeout=a.wait_lock,hold_timeout=2400,preflight_ping=True,teardown_reboot=True) as session:
        ftdi,serial=discover_ports()
        r=subprocess.run([str(DEPLOYER),'-p',ftdi,'upload','--reboot','--save-type','sram','--no-shadow',str(a.verify_rom)],capture_output=True,text=True,timeout=120)
        (out/'verify-upload.log').write_text(r.stdout+r.stderr)
        if r.returncode: raise RuntimeError('verifier upload failed')
        session.record_rom(a.verify_rom)
        proc=subprocess.Popen([str(DEPLOYER),'-p',serial,'debug','--no-writeback'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,bufsize=0)
        try:
            data=b''; deadline=time.monotonic()+a.verify_timeout
            while time.monotonic()<deadline and b'T64BENCH,G3_SD_FILE_DONE,' not in data:
                ready,_,_=select.select([proc.stdout.fileno()],[],[],.25)
                if ready: data+=os.read(proc.stdout.fileno(),65536)
            (out/'bank-verify.log').write_bytes(data)
        finally: stop_debug_process(proc)
        txt=data.decode(errors='replace')
        found=[(int(x),int(y)) for x,y in re.findall(r'T64BENCH,G3_SD_EXTENT,index=\d+,lba=(\d+),sectors=(\d+)',txt)]
        if found!=extents or f'T64BENCH,G3_SD_FILE_SHA256,{a.bank_sha256}' not in txt or 'T64BENCH,G3_SD_FILE_DONE,release=0,reopen=0' not in txt: raise RuntimeError('bank verification failed')
        print('Bank SHA and extents verified',flush=True)
        r=subprocess.run([str(DEPLOYER),'-p',ftdi,'upload','--reboot','--save-type','sram','--no-shadow',str(rom)],capture_output=True,text=True,timeout=120)
        (out/'upload.log').write_text(r.stdout+r.stderr)
        if r.returncode: raise RuntimeError('demo upload failed')
        session.record_rom(rom)
        screens=ScreenPackets(out); reader=None
        fd=os.open(serial.removeprefix('serial://'),os.O_RDWR|os.O_NOCTTY|os.O_NONBLOCK)
        try:
            aux.configure(fd); aux.reset_link(fd)
            with (out/'usb_raw.bin').open('wb') as raw, (out/'guest_usb.log').open('w') as log:
                reader=PacketReader(fd,raw,log,screens)
                reader.wait(b'VISITOR,READY',30)
                print('Visitor UI ready; typing through idle-only AUX',flush=True)
                for seq,key in enumerate(prompt+b'\r'):
                    start=len(reader.text); aux.send_aux(fd,0x54370000 | (seq<<8) | key)
                    reader.wait(f'VISITOR,USBKEY,seq={seq},key={key},accepted=1'.encode(),10,start)
                print('Prompt submitted; no more AUX until console parks',flush=True)
                reader.wait(b'VISITOR,DONE,',240)
                text=reader.text.decode('utf-8','replace')
                lines=[s for s in text.splitlines() if 'VISITOR,' in s]
                done=re.search(r'VISITOR,DONE,reason=([^,\n]+),tokens=(\d+),wall_ticks=(\d+),ticks_per_sec=(\d+),rdram_highwater=(\d+)',text)
                tokens=re.findall(r'VISITOR,TOKEN,index=(\d+),id=(\d+),answer=',text)
                stack=re.findall(r'VISITOR,STACK,initial_bytes=(\d+),painted_bytes=(\d+),observed_bytes=(\d+),paint_hit=(\d+)',text)
                if identity.get('stack_paint') and len(stack)!=1: raise RuntimeError('missing or ambiguous visitor stack paint')
                valid=(done is not None and done.group(1) in ('EOS','Token cap','Context limit') and
                       int(done.group(2))==len(tokens)>0 and int(done.group(3))>0 and int(done.group(4))>0 and
                       [int(t[0]) for t in tokens]==list(range(len(tokens))) and 'VISITOR,PROMPT,'+a.prompt+'\n' in text)
                result={'passed':bool(valid),'synthetic_untrained':True,'prompt':a.prompt,'lines':lines,
                        'rom_sha256':identity['rom_sha256']}
                if stack:
                    initial,painted,observed,hit=map(int,stack[0])
                    result['stack_paint']={'initial_bytes':initial,'painted_bytes':painted,'observed_bytes':observed,'paint_hit':bool(hit)}
                if done:
                    ticks,rate=int(done.group(3)),int(done.group(4))
                    result.update(reason=done.group(1),tokens=int(done.group(2)),wall_ticks=ticks,
                                  ticks_per_sec=rate,rdram_highwater=int(done.group(5)))
                    if ticks: result['demo_inclusive_tok_per_sec']=int(done.group(2))*rate/ticks
                (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
                if not valid: raise RuntimeError('visitor failed or incomplete; result and USB log retained')
                session.record_result('OK')
                print('\n'.join(lines[-3:]),flush=True)
        finally:
            os.close(fd)
            screens.finish()
            write_screens(out,screens.screens)
            if reader and reader.screen_errors:
                (out/'screen-errors.json').write_text(json.dumps(reader.screen_errors,indent=2)+'\n')
if __name__=='__main__': main()
