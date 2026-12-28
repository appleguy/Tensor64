"""Reduce interrupted Image C W8 list attempts and both subsequent reads."""
import argparse
import json
from pathlib import Path

from .firmware_list import FIELDS as LIST, verify
from .firmware_pair_score import check_read
from .firmware_pi import BUS
from .firmware_read import FIELDS, check_transfer
from .ledger import check
from .replay_score import records
from .run import read_log


EVENTS=("crc","response","timeout","reset_partial","nmi_partial","reset_ack","nmi_stop",
        "lock","off","reset_head")
WIDTHS=(25,111,204)
CANCEL=("case kind sectors inject state acks_at stores_at fill acks stores "
        "under rx status observed polls commands stops").split()


def validate(row,case):
    kind=case%len(EVENTS)
    n=WIDTHS[case//len(EVENTS)]
    check((row["case"],row["kind"],row["sectors"])==(case,kind,n),"different site")
    raw=row["status"]&0xffffffff
    head=(raw>>16)&63
    check(not raw&0x8000 and raw&63==1 and head in (0,1),"unsettled list")
    check(row["observed"]>row["inject"]>0 and row["polls"] and
          0<=row["stores_at"]<=row["stores"]<=row["acks"]<=n*256 and
          0<=row["acks_at"]<=row["acks"] and row["stores"]%8==0 and
          row["acks"]-row["stores"]<8,"incomplete collector drain")
    if kind<3:
        check(raw>>28==(14 if kind==2 else 13) and head==0,"failed job advanced")
    else:
        check(not raw>>31,"interrupted list still enabled")
    if kind in (3,4):
        check(0<row["fill"]<8,"no partial group")
    if kind==5:
        check(row["acks_at"]==n*256,"missing final ACK")
    if kind==6:
        check(row["state"]==11,"missed stop")
    if kind==9:
        check(head==1 and row["stores_at"]==n*256,"missed completed job")
    row.update(event=EVENTS[kind],head=head,status_hex=f"{raw:08x}",
               discarded=row["acks"]-row["stores"])


def parse(text,lat):
    check(not any(t in text for t in ("FAIL","%Error","MODEL fifo overflow","MODEL sd:")),
          "pin failure")
    span,=records(text,"FW_CANCEL_OK",["first","last"])
    first,last=span["first"],span["last"]
    check(0<=first<=last<len(EVENTS)*len(WIDTHS),"bad range")
    check(records(text,"FW_SETTINGS",["rate","gap"])==[dict(rate=3,gap=10)],"changed timing")
    rows=records(text,"FW_CANCEL",CANCEL)
    maps=records(text,"FW_MAP",["case","before","after"])
    reused=records(text,"FW_REUSE",["case","words"])
    jobs=records(text,"FW_LIST",LIST)
    firmware=records(text,"FW",FIELDS)
    buses=records(text,"FW_BUS",BUS)
    check(len(rows)==len(maps)==len(jobs)==len(reused)==len(firmware)-1==last-first+1,
          "unmatched attempt or retry")
    prime=firmware[0]
    check(prime["case"]==99 and prime["lba"]==94000 and prime["sectors"]==204 and
          prime["stores"]==prime["accepts"]==204*256 and not prime["error"] and
          prime["seen"]==prime["pi"]==0,"invalid previous page")
    ptr=0
    for offset,row in enumerate(rows):
        i=first+offset
        validate(row,i)
        n=row["sectors"]
        lba=100000+i*1024
        mapping=maps[offset]
        check(mapping["case"]==i and mapping["before"]&3==int(row["kind"] in (4,6))
              and mapping["after"]&0xfff==mapping["before"]&0xffe,"missing boot handoff")
        row["mapping"]=mapping
        if row["kind"]<3:
            check_read(buses[ptr],100+i,0,204)
            row["prior"]=buses[ptr]
            ptr+=1
        spi=firmware[offset+1]
        check_transfer(spi,(200+i,0,lba+256,n,1,0))
        check_read(buses[ptr],200+i,0,n)
        check_read(buses[ptr+1],300+i,0,n)
        verify(jobs[offset],1,[0,1,lba+512,n,0,0,-1])
        check(reused[offset]==dict(case=i,words=n*256),"wrong reuse")
        row.update(spi=spi,shared=jobs[offset],pi_spi=buses[ptr],pi_shared=buses[ptr+1])
        ptr+=2
    check(ptr==len(buses),"unowned payload")
    m,=records(text,"FW_OK","lat reps cmds stops violations".split())
    check(m["lat"]==lat and not m["violations"] and
          m["cmds"]==2+4*len(rows)+sum(x["commands"] for x in rows) and
          m["stops"]==1+2*len(rows)+sum(x["stops"] for x in rows),"lost card command")
    return rows


def score(rows):
    check([r["case"] for r in rows]==list(range(len(WIDTHS)*len(EVENTS))),"coverage gap")
    m=dict(attempts=len(rows),fresh_lists=len(rows),spi_fallbacks=len(rows),
           heads_while_off=sum(r["head"] for r in rows),
           boot_handoffs=sum(r["mapping"]["before"]&1 for r in rows),
           full_without_release=sum(r["stores"]==r["sectors"]*256 for r in rows),
           canceled_partial=sum(bool(r["discarded"]) for r in rows),
           discarded_words=sum(r["discarded"] for r in rows),
           checked_B=512*sum(2*r["sectors"]+204*("prior" in r) for r in rows))
    for event in EVENTS:
        group=[r for r in rows if r["event"]==event]
        m[event+"_heads"]=sum(r["head"] for r in group)
        m[event+"_max_us"]=max(r["observed"] for r in group)/100
    return dict(metrics=m,rows=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("logs",nargs="+",type=Path)
    p.add_argument("--lat",default=25462,type=int)
    args=p.parse_args()
    out=score([r for log in args.logs for r in parse(read_log(log,"FW_CANCEL_OK,"),args.lat)])
    with args.out.open("x") as f:
        json.dump(out,f,separators=(",",":"))
        f.write("\n")
    print(json.dumps(out["metrics"]))
