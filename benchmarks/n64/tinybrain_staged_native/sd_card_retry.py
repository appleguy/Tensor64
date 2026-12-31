"""Opt in to the retry-capable card's LIST guest contract."""
import re


def apply(unit, data):
    if unit.name != 'native.c':
        return data
    def start(m):
        value=int(m.group(2),16)
        return m.group(1)+"0x%08xu" % (value | 0x00800000)
    data,n=re.subn(r'\b(V8R_(?:SLOW_)?START=)0x([0-9a-fA-F]+)u',start,data)
    if n not in (2,3):
        raise ValueError('unexpected LIST start definitions')
    before='while (v8c_clock()-off<TICKS_FROM_MS(5)) {}'
    after='while (v8c_clock()-off<TICKS_FROM_MS(5) && !(v8c_peek(c,V8C_LIST)&0x4000u)) {}'
    if data.count(before)!=1:
        raise ValueError('unexpected LIST finish wait')
    # Mask every LIST peek, including the exact drain; the bit 14 wait is
    # inserted afterwards so that it reads the raw status.
    peek='v8c_peek(c,V8C_LIST)'
    if data.count(peek)<4: raise ValueError('missing LIST controller')
    data=data.replace(peek,'('+peek+'&~0x00001fc0u)')
    data=data.replace(before,after)
    quick='uint32_t raw=v8c_read(V8C_LIST),head='
    if data.count(quick)!=1: raise ValueError('missing quick LIST path')
    data=data.replace(quick,'uint32_t raw=v8c_read(V8C_LIST)&~0x00001fc0u,head=')
    # LIST bits 12:6 count the card's own retries since the list started: add them up at each stop.
    names = '#define V8R_ECHO v8r.echo\n'
    stop = '    v8c_poke(c,V8C_LIST,0);\n'
    said = 'debugf(TAG ",SDRETRY,errors=%u,slow=%u,lba=%u,ticks=%u\\n",\n           '
    if data.count(names)!=1 or data.count(stop)!=2 or data.count(said)!=1:
        raise ValueError('unexpected LIST stops')
    data=data.replace(names,names+'static uint32_t v8r_sd_retries;\n')
    data=data.replace(stop,'    v8r_sd_retries+=v8c_peek(c,V8C_LIST)>>6&0x7fu;\n'+stop)
    data=data.replace(said,'debugf(TAG ",SDRETRY,sd_retries=%u,errors=%u,slow=%u,lba=%u,ticks=%u\\n",\n           (unsigned)v8r_sd_retries,')
    return data
