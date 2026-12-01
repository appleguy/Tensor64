#!/usr/bin/env python3
"""CPU-only reference, metadata builder, certificates and traffic ledger.

Inputs are packed head factors or generated fixtures, never corpus text/tokens.
All public entrypoints enforce the declared n7-q6-v1 limits. No GPU imports.
"""
from __future__ import annotations
import ctypes as C
from dataclasses import dataclass
import hashlib, importlib.util, json, math, os, struct, sys, time
from pathlib import Path
import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
RESIDUALS = ['UNCLEAN: no clean-data or model-quality claim',
             'Exactness is limited to n7-q6-v1 integer argmax, not QAT/float argmax',
             'No compatible trained 16K head has been evaluated',
             'Synthetic hidden vectors are not a language-model workload',
             'No console, emulator, simulator, DMA or VR4300 timing execution',
             'Byte/live-memory figures are analytical scenarios, not a whole-model fit']
spec = importlib.util.spec_from_file_location('n7_blobfmt', HERE/'vendor/blobfmt.py')
blobfmt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(blobfmt)
I16 = C.POINTER(C.c_int16); I32 = C.POINTER(C.c_int32); I64 = C.POINTER(C.c_int64)
U8 = C.POINTER(C.c_uint8); F32 = C.POINTER(C.c_float)

class Mat(C.Structure):
    _fields_ = [('rows',C.c_uint),('cols',C.c_uint),('codes',U8),('scales',U8)]
class Quant(C.Structure):
    _fields_ = [('act',I16),('sums',I32),('scale',C.c_float),('cols',C.c_uint)]
class Stats(C.Structure):
    _fields_ = [(n,C.c_uint64) for n in ['scanned_blocks','skipped_blocks','scanned_rows','fallback_blocks',
                  'bound_macs','bound_floors','row_macs','row_floors']] + [('best_score',C.c_int64),('first_block',C.c_uint64)]

def ptr(a, t): return a.ctypes.data_as(t)
def digest(b): return hashlib.sha256(b).hexdigest()
def align(n, a=16): return (n+a-1)//a*a

def library(sanitize=False):
    lib = C.CDLL(str(HERE/('libn7_ubsan.dylib' if sanitize else 'libn7.dylib')))
    lib.t64_head_argmax.argtypes = [C.POINTER(Mat),C.POINTER(Quant),F32,C.c_uint]
    lib.t64_head_argmax.restype = C.c_int
    lib.t64_gemv_i4_q6.argtypes = [C.POINTER(Mat),C.POINTER(Quant),I32]
    lib.t64_gemv_i4_q6.restype = C.c_bool
    lib.t64_quantize_act.argtypes = [F32,C.c_uint,C.POINTER(Quant)]
    lib.t64_quantize_act.restype = C.c_bool
    lib.t64_gemv_i4_f32.argtypes = [C.POINTER(Mat),C.POINTER(Quant),F32]
    lib.t64_gemv_i4_f32.restype = C.c_bool
    lib.n7_skip.argtypes = [C.POINTER(Mat),C.POINTER(Quant),I32,C.c_uint,C.c_uint,C.c_int,C.c_int,C.c_int,I64,U8,C.POINTER(Stats)]
    lib.n7_skip.restype = C.c_int
    lib.n7_bounds.argtypes = [I16,I32,C.c_uint,C.c_int,I64]
    lib.n7_complete.argtypes = [C.POINTER(Mat),C.POINTER(Mat),F32,I32,C.c_uint,C.c_uint,C.c_int,C.c_int,I64,U8,C.POINTER(Stats)]
    lib.n7_complete.restype = C.c_int
    return lib

class Head:
    def __init__(self, codes, scales, vocab=None):
        codes, scales = np.asarray(codes), np.asarray(scales)
        if codes.ndim != 2 or codes.shape[0]%8 or codes.shape[1] not in (128,512):
            raise ValueError('packed shape must have padded rows and 128 or 512 columns')
        self.rows,self.cols = codes.shape
        if self.rows > 16384: raise ValueError('row limit')
        self.vocab = self.rows if vocab is None else vocab
        if not 0 < self.vocab <= self.rows: raise ValueError('invalid vocab')
        if not np.issubdtype(codes.dtype,np.integer) or codes.min() < -8 or codes.max() > 7:
            raise ValueError('INT4 codes must be in [-8,7]')
        if scales.shape != (self.rows//8,self.cols//64) or not np.issubdtype(scales.dtype,np.integer):
            raise ValueError('scale shape/type')
        if scales.min()<0 or scales.max()>32767: raise ValueError('Q15 signed-positive scale range')
        tiles=codes.reshape(self.rows//8,8,self.cols//64,64)
        if np.any((scales==0)&np.any(tiles!=0,axis=(1,3))): raise ValueError('zero scale only for all-zero tile')
        self.codes=np.array(codes,dtype=np.int8,copy=True)
        self.scales=np.array(scales,dtype=np.int64,copy=True)
        cb,sb=blobfmt.pack_tiles(self.codes,self.scales)
        self.cb=np.frombuffer(cb,dtype=np.uint8); self.sb=np.frombuffer(sb,dtype=np.uint8)
        self.matrix=Mat(self.rows,self.cols,ptr(self.cb,U8),ptr(self.sb,U8))
        self.sha=digest(cb+sb)
        self.codes.flags.writeable=False; self.scales.flags.writeable=False

    def effective(self):
        sc=np.repeat(np.repeat(self.scales,8,axis=0),64,axis=1)
        return self.codes.astype(np.int64)*sc

    def reference(self, q):
        # Independent vectorized exact integer oracle, including each group floor.
        q=validate_q(q,self.cols)
        dots=(self.codes.astype(np.int64).reshape(self.rows,-1,64)*q.reshape(1,-1,64)).sum(axis=2)
        scores=((dots*np.repeat(self.scales,8,axis=0))//512).sum(axis=1)
        assert scores.min()>=-(1<<31) and scores.max()<(1<<31)
        return scores[:self.vocab]

def validate_q(q,cols=128):
    q=np.asarray(q)
    if q.shape!=(cols,) or not np.issubdtype(q.dtype,np.integer) or q.min() < -8191 or q.max() > 8191:
        raise ValueError('rank activation is an integer vector in [-8191,8191]')
    return np.ascontiguousarray(q,dtype=np.int16)

def quant(q,scale=1.0):
    q=validate_q(q,len(q)); sums=q.astype(np.int32).reshape(-1,64).sum(axis=1).astype(np.int32)
    return Quant(ptr(q,I16),ptr(sums,I32),float(scale),len(q)),q,sums

def quant_float(lib,x):
    x=np.ascontiguousarray(x,dtype=np.float32)
    if x.shape not in ((128,),(512,)): raise ValueError('float activation shape')
    q=np.empty(len(x),np.int16); sums=np.empty(len(x)//64,np.int32)
    cq=Quant(ptr(q,I16),ptr(sums,I32),0,len(x))
    if not lib.t64_quantize_act(ptr(x,F32),len(x),C.byref(cq)): raise ValueError('nonfinite activation')
    return q,float(cq.scale)

def rank_from_hidden(lib,a,hidden):
    q,s=quant_float(lib,hidden); cq,qa,qs=quant(q,s)
    rank=np.empty(128,np.float32)
    assert lib.t64_gemv_i4_f32(C.byref(a.matrix),C.byref(cq),ptr(rank,F32))
    return quant_float(lib,rank)

@dataclass
class Metadata:
    head: Head
    block: int
    scheme: int
    data: np.ndarray

    @classmethod
    def build(cls,head,block,scheme):
        if head.cols!=128 or block<8 or block%8 or scheme not in (0,1): raise ValueError('metadata ABI')
        w=head.effective()[:head.vocab]
        chunks=[]
        for start in range(0,head.vocab,block):
            x=w[start:start+block]
            if scheme==0: v=np.r_[x.min(axis=0),x.max(axis=0)]
            else:
                center=x.sum(axis=0)//len(x)
                radii=np.abs(x-center).reshape(len(x),2,64).sum(axis=2).max(axis=0)
                v=np.r_[center,radii,0,0]
            assert v.min()>=-(1<<31) and v.max()<(1<<31)
            chunks.append(v)
        data=np.ascontiguousarray(chunks,dtype=np.int32);data.flags.writeable=False
        return cls(head,block,scheme,data)

    def packet(self):
        payload=self.data.astype('>i4').tobytes()
        hdr=struct.pack('>8s5I32s32s4x',b'N7Q6M001',self.head.vocab,self.head.rows,128,self.block,self.scheme,
                        bytes.fromhex(self.head.sha),hashlib.sha256(payload).digest())
        assert len(hdr)==96
        return hdr+payload

    @classmethod
    def load(cls,head,packet):
        if len(packet)<96: raise ValueError('truncated metadata')
        magic,v,rows,rank,block,scheme,h,p=struct.unpack('>8s5I32s32s4x',packet[:96])
        if (magic,v,rows,rank,h)!=(b'N7Q6M001',head.vocab,head.rows,128,bytes.fromhex(head.sha)):
            raise ValueError('metadata/weight/ABI binding mismatch')
        if hashlib.sha256(packet[96:]).digest()!=p: raise ValueError('metadata payload hash')
        # Offline load gate recomputes bounds metadata; hashes alone are not a proof.
        ref=cls.build(head,block,scheme)
        if ref.packet()!=packet: raise ValueError('metadata is not conservative canonical metadata')
        return ref

def run(lib,meta,q,first=-1,fallback=False,verify=True):
    h=meta.head;q=validate_q(q);cq,qa,qs=quant(q)
    nb=len(meta.data); upper=np.empty(nb,np.int64); skipped=np.zeros(nb,np.uint8); st=Stats()
    token=lib.n7_skip(C.byref(h.matrix),C.byref(cq),ptr(meta.data,I32),h.vocab,meta.block,
                      meta.scheme,first,int(fallback),ptr(upper,I64),ptr(skipped,U8),C.byref(st))
    if token<0: raise ValueError(f'native rejection {token}')
    record={n:int(getattr(st,n)) for n,_ in Stats._fields_}
    record.update(token=token,vocab=h.vocab,block_rows=meta.block,scheme=['interval','centroid_l1'][meta.scheme],
                  head_sha256=h.sha,metadata_sha256=digest(meta.packet()),query_sha256=digest(q.astype('>i2').tobytes()))
    if verify:
        scores=h.reference(q)
        ref_token=int(np.argmax(scores))
        native_token=lib.t64_head_argmax(C.byref(h.matrix),C.byref(cq),None,h.vocab)
        raw=np.empty(h.rows,np.int32)
        assert lib.t64_gemv_i4_q6(C.byref(h.matrix),C.byref(cq),ptr(raw,I32))
        if not np.array_equal(scores,raw[:h.vocab]) or token!=ref_token or token!=native_token or st.best_score!=scores[token]:
            raise AssertionError('KILL: integer baseline/token/tie disagreement')
        # Check ALL block maxima, and EVERY skipped row against the returned winner.
        for b,u in enumerate(upper):
            start=b*meta.block; s=scores[start:start+meta.block]
            if len(s) and s.max()>u: raise AssertionError('KILL: unsound upper bound')
            if skipped[b]:
                ids=np.arange(start,start+len(s))
                if np.any((s>st.best_score)|((s==st.best_score)&(ids<token))):
                    raise AssertionError('KILL: skipped winning token/tie')
        record['checked_rows']=h.vocab
        record['checked_skipped_rows']=int(sum(min(meta.block,h.vocab-int(b)*meta.block) for b in np.flatnonzero(skipped)))
    record.update(ledger(meta,skipped,record))
    return record,upper,skipped

def ledger(meta,skipped,st):
    h=meta.head;nb=len(meta.data)
    # Original group-major packing: two code segments + two scale segments/block.
    # Each destination is 16-byte aligned. Round scale transfers up to 16 bytes,
    # including safe end padding in the hypothetical cartridge image.
    all_sizes=[]
    for b in range(nb):
        rows=align(min(meta.block,h.vocab-b*meta.block),8)
        all_sizes.append(2*(align(rows*32)+align(rows//4)))
    fetched=sum(s for s,skip in zip(all_sizes,skipped) if not skip)
    meta_bytes=len(meta.packet())
    full_payload=h.rows*64+h.rows//2
    # Optimistic full scan: four large contiguous plane transfers, same alignment.
    full_transfer=2*(align(h.rows*32)+align(h.rows//4))
    staging=max(all_sizes)
    # Resident CPU activations+sums; upper-bound array; metadata streaming buffer;
    # one factor buffer; 32-row output tile for possible RSP port; scalar reserve.
    scratch=align(256)+align(8)+align(8*nb)+align(nb)+align(meta.data.shape[1]*4)+staging+128+128
    return dict(factor_payload_full=full_payload,factor_transfer_full=full_transfer,
                factor_transfer_fetched=fetched,metadata_transfer_cold=meta_bytes,
                cold_total_bytes=meta_bytes+fetched,cold_saved_bytes=full_transfer-meta_bytes-fetched,
                cold_saved_fraction=(full_transfer-meta_bytes-fetched)/full_transfer,
                metadata_resident_bytes=meta_bytes,bound_array_bytes=align(8*nb),order_storage_bytes=4,
                debug_skip_flags_bytes=align(nb),
                factor_dma_calls=4*int(st['scanned_blocks']),metadata_dma_calls=nb+1,
                metadata_packet_bytes=meta_bytes,staging_single_bytes=staging,
                prospective_live_scratch_single=scratch,prospective_live_scratch_double=scratch+staging,
                # Host validation holds full factors/oracles; not a target allocation measurement.
                traffic_claim='survives for this fixture' if full_transfer>meta_bytes+fetched else 'retired for this fixture')

def make_fixture(kind,rows=16384,vocab=None,seed=179):
    rng=np.random.default_rng(seed);q=rng.integers(-8191,8192,128,dtype=np.int16)
    codes=rng.integers(-8,8,(rows,128),dtype=np.int8)
    scales=rng.integers(1,2049,(rows//8,2),dtype=np.int64)
    if kind=='random': pass
    elif kind=='equal': codes[:]=0; scales[:]=0
    elif kind=='clustered':
        # Deliberately favorable contiguous 128-row clusters; never a trained-head claim.
        centers=rng.integers(-6,7,((rows+127)//128,128),dtype=np.int8)
        codes[:]=np.repeat(centers,128,axis=0)[:rows]
        scales[:]=256
    elif kind=='winner_cluster':
        codes[:]=rng.integers(-1,2,(rows,128),dtype=np.int8); scales[:]=256
        begin=(rows//2)//128*128
        codes[begin:min(begin+128,rows)]=np.where(q>=0,7,-8)
    elif kind=='high_bound_low_value':
        # Every row has zero dot, but each component can reach +7 across the block.
        q[:]=8191;scales[:]=32767
        for r in range(rows): codes[r]=np.where((np.arange(128)+r)%2,7,-7)
        if rows>=256: codes[-128:]=1
    elif kind=='extreme':
        scales[:]=32767;q[:]=np.where(np.arange(128)%2,-8191,8191)
        codes[:]=np.where(q>=0,-8,7);codes[-1]=np.where(q>=0,7,-8)
    elif kind=='ties':
        codes[:]=0;scales[:]=512;q[:]=1
        codes[min(rows-1,129),0]=7;codes[7,0]=7
    elif kind=='negative_floor':
        codes[:]=0;scales[:]=1;q[:]=1;codes[:,0]=-1;codes[:,64]=-1
    elif kind=='float_tie':
        codes[:]=0;scales[:,0]=32767;scales[:,1]=1
        q[:64]=8191;q[64:]=0;q[64]=512
        codes[:,:64]=7;codes[1,64]=1
    else: raise ValueError(kind)
    return Head(codes,scales,vocab),q

def read_trained_export(directory):
    directory=Path(directory); manifest=json.loads((directory/'manifest.json').read_text())
    blob=(directory/'weights.bin').read_bytes()
    if digest(blob)!=manifest['blob_sha256']: raise ValueError('trained blob hash mismatch')
    cfg=manifest['arch_config']
    if cfg.get('head_rank')!=128 or cfg.get('head_tied_input',False): raise ValueError('unsupported trained head contract')
    heads=[]
    for key,rows,cols in [('head_a',128,512),('head_b',cfg['vocab_size'],128)]:
        pieces=[]
        for part in ['codes','scales']:
            e=manifest['entries'][f'{key}.{part}'];b=blob[e['offset']:e['offset']+e['bytes']]
            if digest(b)!=e['sha256']: raise ValueError('trained section hash mismatch')
            pieces.append(b)
        codes,scales=blobfmt.unpack_tiles(*pieces,rows,cols);heads.append(Head(codes,scales))
    return *heads,dict(label='HOST trained 8K weights + synthetic hidden vectors; UNCLEAN',
              manifest_sha256=digest((directory/'manifest.json').read_bytes()),blob_sha256=manifest['blob_sha256'],
              checkpoint_sha256=manifest['checkpoint_sha256'],checkpoint_step=manifest['checkpoint_step'],
              vocab=cfg['vocab_size'],head_tied_input=cfg.get('head_tied_input',False),
              no_private_corpus_read=True,no_trained_16k_observation=True)

def benchmark_complete(lib,a,b,hidden,meta,repeats=7):
    nb=len(meta.data);u=np.empty(nb,np.int64);s=np.empty(nb,np.uint8);st=Stats()
    args=[C.byref(a.matrix),C.byref(b.matrix),ptr(hidden,F32),ptr(meta.data,I32),b.vocab,meta.block,meta.scheme]
    def call(full): return lib.n7_complete(*args,full,ptr(u,I64),ptr(s,U8),C.byref(st))
    assert call(0)==call(1)
    samples={0:[],1:[]}
    # Alternation reduces ordering bias. Time includes the entire two-factor head,
    # rank requantization and all bounds, but excludes offline metadata creation.
    for i in range(repeats):
        for full in ([0,1] if i%2 else [1,0]):
            start=time.perf_counter_ns(); token=call(full);dt=time.perf_counter_ns()-start
            if token<0: raise AssertionError('complete head failed')
            samples[full].append(dt)
    return {'label':'HOST whole two-factor head; memory resident, no DMA emulation',
            'full_median_ns':int(np.median(samples[1])),'skip_median_ns':int(np.median(samples[0])),
            'full_samples_ns':samples[1],'skip_samples_ns':samples[0],
            'contains_bound_work':True,'contains_host_ffi_overhead':True,'VR4300_prediction':False}

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case',default='random',choices=['random','equal','clustered','winner_cluster','high_bound_low_value','extreme','ties','negative_floor','float_tie'])
    ap.add_argument('--rows',type=int,default=16384);ap.add_argument('--block',type=int,default=128)
    ap.add_argument('--mode',choices=['full','skip','both'],default='both')
    ap.add_argument('--scheme',choices=['interval','centroid_l1'],default='interval')
    a=ap.parse_args();h,q=make_fixture(a.case,a.rows);lib=library()
    if a.mode=='full':
        cq,qa,qs=quant(q)
        token=lib.t64_head_argmax(C.byref(h.matrix),C.byref(cq),None,h.vocab)
        result=dict(path='unmodified t64_head_argmax(NULL logits)',token=token,head_sha256=h.sha,
                    factor_payload_bytes=len(h.cb)+len(h.sb),dot_macs=h.vocab*128)
    else:
        m=Metadata.build(h,a.block,['interval','centroid_l1'].index(a.scheme))
        result=run(lib,m,q,verify=a.mode=='both')[0]
    print(json.dumps(dict(label='HOST; UNCLEAN',residuals=RESIDUALS,**result),indent=2))
