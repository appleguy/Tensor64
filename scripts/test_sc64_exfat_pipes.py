"""Sparse exFAT /T64 for synthetic SC64 remote-mode tests on IPv4 loopback.

Run on the Mac as python3 -B - ABSOLUTE_BINARY BUFFER < this_file.
No disk image, media, device URI, remote endpoint or source file is accepted.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import os
import select
import socket
import struct
import subprocess
import sys
from threading import Event
import unittest


SECTOR = 512
SPC = 256
CLUSTER = SECTOR * SPC
CLUSTERS = 4096
FAT = 24
HEAP = 256
SECTORS = HEAP + CLUSTERS * SPC
BUFFER = 0x03FE0000
ALT_BUFFER = 0x02000000
LOOP = "127.0.0.1"
MODEL_PATH = "/T64/TB360V8.GGUF"
FULL, SHORT = 160_257, 21_137
ZERO = bytes(SECTOR)


def require(ok, msg):
    if not ok:
        raise AssertionError(msg)


def checksum(data, bits=16):
    value = 0
    for c in data:
        value = ((value >> 1) + ((value & 1) << (bits-1)) + c) & ((1 << bits)-1)
    return value


def boot():
    sector = bytearray(SECTOR)
    sector[:11] = b"\xeb\x76\x90EXFAT   "
    struct.pack_into("<QQIIIIIIHHBBBBB", sector, 64, 0, SECTORS, FAT,
                     ((CLUSTERS+2)*4+511)//512, HEAP, CLUSTERS, 4, 0x1234ABCD,
                     0x0100, 0, 9, 8, 1, 0x80, 0xFF)
    sector[-2:] = b"\x55\xaa"
    extended = bytes(510) + b"\x55\xaa"
    body = [bytes(sector)] + [extended]*8 + [ZERO]*2
    ck = checksum((x for i,x in enumerate(b"".join(body)) if i not in (106,107,112)),32)
    return body + [struct.pack("<I",ck)*128]


def record(name, cluster, size, directory=False):
    """The fixture uses ASCII names in UTF-16LE file, stream and name entries."""
    encoded = name.encode("utf-16le")
    n = (len(encoded)+29)//30
    data = bytearray(32*(2+n))
    data[0:2] = bytes((0x85,1+n))
    data[4] = 0x10 if directory else 0x20
    struct.pack_into("<III",data,8,*([0x5D810000]*3))
    data[32:34] = b"\xc0\x03"  # AllocationPossible and NoFatChain
    data[35] = len(encoded)//2
    struct.pack_into("<H",data,36,checksum(name.upper().encode("utf-16le")))
    struct.pack_into("<Q",data,40,size)
    struct.pack_into("<IQ",data,52,cluster,size)
    for i in range(n):
        k = 64+32*i
        data[k] = 0xC1
        data[k+2:k+32] = encoded[30*i:30*i+30].ljust(30,b"\0")
    struct.pack_into("<H",data,2,checksum(data[:2]+data[4:]))
    return bytes(data)


def lba(cluster):
    require(2 <= cluster < 2+CLUSTERS, "cluster out of bounds")
    return HEAP + (cluster-2)*SPC


def generated(offset, size):
    # High address bits matter: a swapped sector or repeated cluster must fail.
    return bytes(((i*109+47) ^ (i>>8) ^ (i>>15) ^ (i>>17)*53) & 255
                 for i in range(offset,offset+size))


def initial():
    """Superfloppy. System files at 2/3, root at 4, T64 at 5, sentinel at 6."""
    volume = boot()
    sectors = {i: volume[i%12] for i in range(24)}
    entries = [0xFFFFFFF8,0xFFFFFFFF] + [0xFFFFFFFF]*3
    sectors[FAT] = struct.pack("<5I",*entries).ljust(SECTOR,b"\0")
    sectors[lba(2)] = b"\x1f" + bytes(SECTOR-1)
    # A legal custom table. Map the first 128 code points, then skip
    # the identity tail. Tests deliberately use only the ASCII subset.
    up = "".join(chr(i).upper() for i in range(128)).encode("utf-16le")
    up += struct.pack("<HH",0xFFFF,65536-128)
    sectors[lba(3)] = up.ljust(SECTOR,b"\0")
    root = bytearray(SECTOR)
    root[0],root[32] = 0x81,0x82
    struct.pack_into("<IQ",root,20,2,CLUSTERS//8)
    struct.pack_into("<I",root,36,checksum(up,32))
    struct.pack_into("<IQ",root,52,3,len(up))
    root[64:160] = record("T64",5,CLUSTER,True)
    sectors[lba(4)] = bytes(root)
    sectors[lba(5)] = record("KEEP.BIN",6,SECTOR).ljust(SECTOR,b"\0")
    sectors[lba(6)] = b"EXFAT-CANARY".ljust(SECTOR,b"\xa5")
    return sectors


class SparseDisk:
    def __init__(self):
        self.blocks = initial()
        self.reads = []
        self.writes = []
        self.sessions = []

    def read(self, sector, count=1):
        require(0 <= sector and 0 < count <= SPC and sector+count <= SECTORS, "read range")
        return b"".join(self.blocks.get(i,ZERO) for i in range(sector,sector+count))

    def write(self, sector, body):
        count,tail = divmod(len(body),SECTOR)
        require(0 <= sector and not tail and 0 < count <= SPC and sector+count <= SECTORS,
                "write range")
        self.writes.append((sector,count))
        for i in range(count):
            self.blocks[sector+i] = bytes(body[i*SECTOR:(i+1)*SECTOR])

    def inspect(self, path=MODEL_PATH):
        """Walk the actual file set, independently of the guest's stat call."""
        parent,sep,target = path.rpartition("/")
        require(sep and parent.upper()=="/T64" and target,"unexpected path")
        entries = self.read(lba(5))
        start = 0
        found = None
        while start < SECTOR and entries[start]:
            n = entries[start+1]+1
            raw = entries[start:start+32*n]
            require(len(raw)==32*n and n>=3 and raw[0]==0x85 and raw[32]==0xC0,
                    "bad T64 entry set")
            require(int.from_bytes(raw[2:4],"little")==checksum(raw[:2]+raw[4:]),"set checksum")
            names = [raw[k:k+32] for k in range(64,len(raw),32)]
            require(all(s[0]==0xC1 for s in names),"missing name continuation")
            text = b"".join(s[2:] for s in names)[:2*raw[35]].decode("utf-16le")
            require(len(text)==raw[35] and n==2+(len(text)+14)//15 and
                    int.from_bytes(raw[36:38],"little")==checksum(text.upper().encode("utf-16le")),
                    "name hash or length")
            if text.upper()==target.upper():
                require(found is None,"duplicate case alias")
                first,size = struct.unpack_from("<IQ",raw,52)
                valid, = struct.unpack_from("<Q",raw,40)
                count = (size+CLUSTER-1)//CLUSTER
                require(valid==size and raw[33] & 1 and not raw[4] & 0x10,"invalid file extent")
                chain = []
                cl = first
                for i in range(count):
                    lba(cl)
                    require(cl not in chain,"cyclic chain")
                    chain.append(cl)
                    if raw[33] & 2:
                        cl += 1
                    else:
                        cl, = struct.unpack_from("<I", self.read(FAT+cl//128),4*(cl%128))
                if count and not raw[33] & 2:
                    require(cl==0xFFFFFFFF,"unterminated chain")
                found = dict(name=text, size=size, first_cluster=first, clusters=count,
                             first_sector=lba(first) if count else 0, sectors=(size+511)//512,
                             allocated_sectors=count*SPC, contiguous=chain==list(range(first,first+count)),
                             no_fat_chain=bool(raw[33]&2), chain=chain)
            start += n*32
        require(not any(entries[start:]),"unexpected directory tail")
        return found


def fresh_disk():
    return SparseDisk()

def _check_listener(listener, buffer):
    require(listener.family==socket.AF_INET and listener.getsockname()[0]==LOOP,
            "only an explicit 127.0.0.1 listener is allowed")
    require(buffer in (BUFFER,ALT_BUFFER),"unsupported simulated SDRAM address")


def serve(listener, disk, buffer=BUFFER):
    """One accepted client. The remote protocol is the .309 loopback subset."""
    _check_listener(listener,buffer)
    conn,peer = listener.accept()
    commands = []
    initialized = False
    memory = b""
    with conn, conn.makefile("rb") as src:
        require(peer[0]==LOOP,"non-loopback client")
        conn.settimeout(12)
        while header := src.read(17):
            tag,code,address,arg,n = struct.unpack(">IcIII",header)
            require(tag==1 and n<=CLUSTER,"command framing")
            data = src.read(n)
            require(len(data)==n,"short command")
            commands.append(code)
            if code in (b"v",b"V",b"?"):
                response = {b"v":b"SCv2", b"V":struct.pack(">HHI",2,20,2),
                            b"?":bytes(7)+b"\x70"}[code]
            elif code==b"i":
                require(arg in (0,1,2),"SD subcommand")
                if arg!=2:
                    initialized = arg==1
                response = struct.pack(">II",0,7 if initialized else 5)
            elif code in (b"M",b"m"):
                require(address==buffer and 0<arg<=CLUSTER,"wrong SDRAM buffer")
                if code==b"M":
                    require(arg==n,"short SDRAM payload")
                    memory = data
                    response = b""
                else:
                    require(arg==len(memory) and not data,"wrong SDRAM read")
                    response = memory
            elif code in (b"s",b"S"):
                require(initialized and address==buffer and n==4,"uninitialized or misplaced transfer")
                sector, = struct.unpack(">I",data)
                if code==b"s":
                    memory = disk.read(sector,arg)
                    disk.reads.append((sector,arg))
                else:
                    require(len(memory)==arg*SECTOR,"wrong staged length")
                    disk.write(sector,memory)
                response = bytes(4)
            else:
                raise AssertionError(f"unsupported simulated command {code!r}")
            conn.sendall(struct.pack(">IcBI",2,code,0,len(response))+response)
    require(not initialized,"client left card initialized")
    disk.sessions.append(commands)
    return commands


@contextmanager
def loopback(disk, buffer=BUFFER):
    """One context can receive successive remote-mode-only CLI processes."""
    done = Event()
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as listener, ThreadPoolExecutor(1) as pool:
        listener.bind((LOOP,0))
        _check_listener(listener,buffer)
        listener.listen(1)
        def receive():
            while not done.is_set():
                if select.select([listener],[],[],0.05)[0]:
                    serve(listener,disk,buffer)
        server = pool.submit(receive)
        try:
            yield f"{LOOP}:{listener.getsockname()[1]}"
        finally:
            done.set()
            server.result(timeout=15)


def _send(fd, size):
    with os.fdopen(fd,"wb",buffering=0) as sink:
        for k in range(0,size,4096):
            block = memoryview(generated(k,min(4096,size-k)))
            while block:
                block = block[sink.write(block):]


def _check_pipe(fd, size):
    count = 0
    with os.fdopen(fd,"rb",buffering=0) as stream:
        while block := stream.read(4096):
            require(block==generated(count,len(block)),f"readback changed at {count}")
            count += len(block)
    require(count==size,f"expected {size} output bytes, got {count}")


def invoke(binary, disk, buffer, operation, target=MODEL_PATH, *, promised=FULL, actual=FULL,
           rc=0, match=b"", writes=False):
    """Only the mounted test path and synthetic descriptor streams reach the CLI."""
    require(os.path.isabs(binary) and operation in ("stat","upload-new","download")
            and target.upper().startswith("/T64/"),"unexpected CLI selector")
    start = len(disk.writes)
    sessions = len(disk.sessions)
    with loopback(disk,buffer) as remote, ThreadPoolExecutor(1) as pool:
        options = [binary,"--remote",remote,operation,target]
        child = local = None
        if operation!="stat":
            r,w = os.pipe()
            if operation=="upload-new":
                child,local,worker = r,w,_send
                options[-1:] = [f"/dev/fd/{child}",target,str(promised)]
            else:
                child,local,worker = w,r,_check_pipe
                options.extend([f"/dev/fd/{child}",str(promised)])
        try:
            proc = subprocess.Popen(options,pass_fds=() if child is None else (child,),
                                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        except BaseException:
            if local is not None:
                os.close(local)
            raise
        finally:
            if child is not None:
                os.close(child)
        if local is not None:
            job = pool.submit(worker,local,actual)
        with proc:
            try:
                out,err = proc.communicate(b"y\n",timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                raise
        if local is not None:
            job.result()
    require(proc.returncode==rc and match in (err if rc else out) and (rc!=0 or not err),
            (operation,proc.returncode,out,err))
    require(len(disk.sessions)==sessions+1 and b"R" not in disk.sessions[-1],"session or reset")
    require(bool(len(disk.writes)-start)==writes,"unexpected sector mutation")
    print(f"{operation} {target} rc={rc} {match.decode()} writes={len(disk.writes)-start}",flush=True)

def audit(disk, target, expected):
    """Verify every touched sector, allocation bit, live name and expected payload."""
    f = disk.inspect(target)
    require(f and f["name"]==target.split("/")[-1] and f["size"]==expected,"wrong name or size")
    require(f["first_cluster"]==7 and f["clusters"]==(expected+CLUSTER-1)//CLUSTER and
            f["contiguous"] and f["no_fat_chain"],f)
    old = initial()
    first = f["first_sector"]
    require(first==lba(7),"wrong first sector")
    bitmap = ((1<<(5+f["clusters"]))-1).to_bytes(SECTOR,"little")
    require(disk.read(lba(2))==bitmap,"unexpected bitmap allocation")
    require(disk.read(lba(5))[:96]==old[lba(5)][:96],"changed incumbent entry")
    live = disk.read(lba(5))
    require(not any(live[96+32*(1+live[97]):]),"unexpected neighboring entry")
    intended = set(range(first,first+f["sectors"]))
    meta = {lba(2),lba(5)}
    touched = {a+i for a,n in disk.writes for i in range(n)}
    require(touched==intended|meta,("unexpected write footprint",sorted(touched-(intended|meta))))
    for i in set(old)|set(disk.blocks):
        if i not in intended|meta:
            require(disk.read(i)==old.get(i,ZERO),f"changed neighboring sector {i}")
    for sector in sorted(intended):
        k = (sector-first)*SECTOR
        n = min(SECTOR,expected-k)
        require(disk.read(sector)==generated(k,n).ljust(SECTOR,b"\0"),
                f"wrong data sector or changed tail at {sector}")
    return f


def qualify(binary, buffer=BUFFER):
    disk = fresh_disk()
    require(disk.inspect() is None,"initial target")
    invoke(binary,disk,buffer,"stat",rc=3,match=b"FR_NO_FILE (4)")
    invoke(binary,disk,buffer,"stat","/T64/MISSING/FILE",rc=1,match=b"FRESULT=5")
    invoke(binary,disk,buffer,"upload-new",writes=True,match=f"created bytes={FULL}".encode())
    print("extent",audit(disk,MODEL_PATH,FULL))
    for name in (MODEL_PATH,MODEL_PATH.lower()):
        invoke(binary,disk,buffer,"stat",name,match=f"present kind=file bytes={FULL}".encode())
        invoke(binary,disk,buffer,"upload-new",name,actual=0,rc=3,match=b"FR_EXIST (8)")
    for size in (FULL,SHORT):
        invoke(binary,disk,buffer,"download",promised=size,actual=size,
               match=f"downloaded bytes={size}".encode())
    invoke(binary,disk,buffer,"download",promised=FULL+1,actual=0,rc=4,match=b"download short:")
    audit(disk,MODEL_PATH,FULL)
    print("complete",len(disk.sessions),"sessions",disk.writes)
    short = fresh_disk()
    invoke(binary,short,buffer,"upload-new",actual=SHORT,rc=4,match=b"early EOF:",writes=True)
    invoke(binary,short,buffer,"stat",match=f"present kind=file bytes={SHORT}".encode())
    invoke(binary,short,buffer,"download",promised=SHORT,actual=SHORT,
           match=f"downloaded bytes={SHORT}".encode())
    invoke(binary,short,buffer,"upload-new",actual=0,rc=3,match=b"FR_EXIST (8)")
    print("short",audit(short,MODEL_PATH,SHORT))
    # The requested name has a four-character extension but fits one exFAT
    # name record. This independent case also forces a continuation entry.
    long_name = "/T64/CONTINUATION-ENTRY-TEST.GGUF"
    extra = fresh_disk()
    size = CLUSTER+1
    invoke(binary,extra,buffer,"upload-new",long_name,promised=size,actual=size,writes=True,
           match=f"created bytes={size}".encode())
    invoke(binary,extra,buffer,"upload-new",long_name.lower(),actual=0,rc=3,
           match=b"FR_EXIST (8)")
    invoke(binary,extra,buffer,"download",long_name.lower(),promised=size,actual=size,
           match=f"downloaded bytes={size}".encode())
    print("continued",audit(extra,long_name,size))
    print(f"PASS 127.0.0.1 buffer={buffer:#010x} sector={SECTOR} sectors_per_cluster={SPC}")


class ExfatFixtureTests(unittest.TestCase):
    def test_volume(self):
        disk = fresh_disk()
        self.assertLess(len(disk.blocks),40)
        self.assertEqual(disk.read(0,12),disk.read(12,12))
        self.assertEqual(disk.read(0)[108:111],bytes((9,8,1)))
        self.assertIsNone(disk.inspect())
        self.assertEqual(disk.inspect("/t64/keep.bin")["first_cluster"],6)
        self.assertEqual(disk.read(SECTORS-1),ZERO)
        with self.assertRaisesRegex(AssertionError,"range"):
            disk.write(SECTORS,ZERO)

    def test_corruption_rejected(self):
        disk = fresh_disk()
        entry = record(MODEL_PATH.split("/")[-1],7,513)
        disk.write(lba(2),b"\x3f"+bytes(511))
        disk.write(lba(5),disk.read(lba(5))[:96]+entry+bytes(320))
        disk.write(lba(7),generated(0,513)+bytes(511))
        self.assertEqual(audit(disk,MODEL_PATH,513)["sectors"],2)
        for block,index in ((FAT,2),(lba(2),0),(lba(5),162),(lba(6),9),
                            (lba(7),11),(lba(7)+1,1),(lba(7)+2,0)):
            with self.subTest(block=block,index=index):
                body = bytearray(disk.read(block))
                body[index] ^= 1
                disk.blocks[block] = bytes(body)
                with self.assertRaises(AssertionError):
                    audit(disk,MODEL_PATH,513)
                body[index] ^= 1
                disk.blocks[block] = bytes(body)

    def test_buffer_and_invocation(self):
        with socket.socket() as sock:
            sock.bind((LOOP,0))
            for base in (BUFFER,ALT_BUFFER):
                _check_listener(sock,base)
            with self.assertRaisesRegex(AssertionError,"unsupported"):
                _check_listener(sock,0)
        with self.assertRaisesRegex(AssertionError,"selector"):
            invoke("/unused",fresh_disk(),BUFFER,"--port")


if __name__=="__main__":
    if sys.platform!="darwin" or len(sys.argv)!=3 or any(v.startswith("-") for v in sys.argv[1:]):
        raise SystemExit("usage on macOS: test_sc64_exfat_pipes.py ABSOLUTE_BINARY BUFFER")
    qualify(sys.argv[1],int(sys.argv[2],0))


# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.323
