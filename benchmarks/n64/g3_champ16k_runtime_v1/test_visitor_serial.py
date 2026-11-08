"""Exercise fragmented SC64 packet parsing without touching physical hardware."""
import io, os, struct, threading, time
from run_visitor_physical import PacketReader

def packet(tag,code,body): return tag+code+struct.pack('>I',len(body))+body
r,w=os.pipe(); raw=io.BytesIO(); log=io.StringIO(); reader=PacketReader(r,raw,log)
debug=lambda b: packet(b'PKT',b'U',struct.pack('>I',0x01000000|len(b))+b)
data=packet(b'PKT',b'X',b'\x54\x37\x00\x68')+debug(b'VISI')+debug(b'TOR,USBKEY,seq=0,key=104,accepted=1\n')
def writer():
    for i in range(0,len(data),3):
        os.write(w,data[i:i+3]); time.sleep(.001)
t=threading.Thread(target=writer); t.start()
reader.wait(b'VISITOR,USBKEY,seq=0,key=104,accepted=1',2); t.join()
assert b'VISITOR,USBKEY' in reader.text and b'\x54\x37\x00\x68' not in reader.text
assert raw.getvalue()==data and 'accepted=1' in log.getvalue()
os.close(r); os.close(w)
print('visitor serial fragment and AUX-echo parsing PASS')
