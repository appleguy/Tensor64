"""Offline only. Run after scripts/test_sc64_exfat_pipes.py in the same interpreter."""
import json


def probe(first, fragmented=False, *, name="GATE.BIN", wrong_size=False):
    disk = SparseDisk()
    size = (first+56)*SECTOR
    entry = bytearray(record("GATE.BIN",7,size))
    if fragmented:
        entry[33]=1
        struct.pack_into("<H",entry,2,checksum(entry[:2]+entry[4:]))
        fat = bytearray(disk.blocks[FAT])
        struct.pack_into("<I",fat,7*4,11)
        struct.pack_into("<I",fat,11*4,0xffffffff)
        disk.blocks[FAT]=bytes(fat)
    disk.blocks[lba(5)]=bytes(entry).ljust(512,b"\0")
    disk.blocks[lba(2)]=b"\x3f\x02"+bytes(510)
    data = generated(0,56*512)
    for j in range(56):
        logical = first+j
        cluster = 7+logical//SPC
        if fragmented and logical>=SPC:
            cluster = 11
        disk.blocks[lba(cluster)+logical%SPC]=data[j*512:(j+1)*512]
    with loopback(disk,ALT_BUFFER) as endpoint:
        p=subprocess.run(["./sc64-map-band","--remote",endpoint,"map","/T64/"+name,
                          str(size+int(wrong_size)),str(first)],input="y\n",text=True,
                         capture_output=True,timeout=25)
    require(not disk.writes and len(disk.sessions)==1,"write or session count")
    require(set(disk.sessions[0])<=set([b"v",b"V",b"?",b"i",b"s",b"m"]),"command outside read set")
    if name!="GATE.BIN" or wrong_size:
        require(p.returncode==(1 if wrong_size else 3) and '"released"' not in p.stdout,
                repr((p.returncode,p.stdout,p.stderr)))
        return
    require(p.returncode==0,repr((p.returncode,p.stdout,p.stderr)))
    rec=json.loads(p.stdout[p.stdout.index("{"):])
    expected=[[lba(7)+first,SPC-first],[lba(11),56-(SPC-first)]] if fragmented else [[lba(7)+first,56]]
    require(rec["runs"]==expected and rec["released"] and rec["bytes"]==size
            and rec["sector"]==first and rec["spc"]==SPC,repr(rec))
    require(rec["zhash"]==subprocess.check_output(["zhash","-"],input=data).decode().split()[0],"payload")
    print("PASS",first,fragmented,rec["runs"])


probe(0)
probe(240, True)
probe(0, name="ABSENT.BIN")
probe(0, wrong_size=True)
print("PASS missing and wrong-length rejection, no writes, card released")
