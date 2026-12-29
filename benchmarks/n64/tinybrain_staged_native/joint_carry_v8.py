"""Bind Tick's emitted causal selector and carry actions in the joint guest."""

import json

from joint_homes_v8 import BANK_BYTES
from resident_frequency_build import edit

TAG = "TBJC"
TARGET = "tinybrain_joint_carry"


def load(path, actions):
    source = path.read_text()
    if "static inline void jc_choose(" not in source or "static inline void mr_choose(" not in source:
        raise ValueError("carry-policy lacks the checked prefill and observed-wave selector ABI")
    rows = actions.read_text()
    if any(f"struct jg_action jc_{op}[]" not in rows for op in ("evict", "keep")):
        raise ValueError("carry-actions lacks the solver's lifecycle rows")
    return source, rows


def homes_context(path):
    doc = json.loads(path.read_text())
    start, end = doc["bank"]
    home, = doc["homes"]
    existing = home["existing"]
    if any(type(value) is not int for value in (start,end,existing)) or (
        start % 64 or end-start != BANK_BYTES or
        not 0x80000000 <= start < end <= 0x80800000 or
        not end <= existing <= 0x807ffffc or existing % 4
    ):
        raise ValueError("carry homes need the fresh linked small-data bank and SDK word")
    return dict(bank=start,existing=existing)


def apply(data, bundle):
    policy, actions = bundle
    start = data.index("static inline void mr_choose(")
    end = data.index("#define MR_SP_JOINED", start)
    data = data[:start] + policy + "\n" + data[end:]
    data = edit(data, "    if (rh.phase==1) mr_choose(fan,mr_wave.prior,mr_wave.next_id,count);", """
    if (rh.phase==1)
        mr_choose(fan,mr_wave.prior,mr_wave.next_id,count);
    else
        jc_choose(layer,fan,mr_wave.prior,mr_wave.next_id,count);""".lstrip("\n"))
    marker = "static int mr_address("
    data = edit(data, marker, """static void jc_transition(unsigned slot, unsigned id, bool keep);

""" + marker)
    data = edit(data, "        if (!*hit) mr_ready[slot]=MR_EMPTY;", """
        if (!*hit && j==0 && mr_wave.prior[id]!=MR_EMPTY)
            jc_transition(slot,mr_wave.prior[id],false);
        if (!*hit && mr_ready[slot]!=MR_EMPTY) return -1;""".lstrip("\n"))
    data = edit(data, """    for (unsigned i=0;i<mr_wave.count;i++)
        mr_ready[mr_wave.slot+i]=mr_wave.next_id[i];""", """    for (unsigned i=0;i<mr_wave.count;i++)
        if (mr_wave.prior[i]!=mr_wave.next_id[i])
            jc_transition(mr_wave.slot+i,mr_wave.next_id[i],true);""")
    # A zero-transfer jg_run transaction binds identity and observes the
    # physical retirement/publication boundary. Band actions still use
    # request ordinals; a carry action uses the expert ID in its layer.
    data = edit(data, "if (!step || !rows || !s->requests || !s->cart || !s->ram || s->next>count)",
                "if (!step || !rows || !s->cart || (s->requests && !s->ram) || s->next>count)")
    marker = "        if (a->flags || a->request>=s->requests"
    data = edit(data, marker, """        if (!s->requests) {
            if (a->flags || a->ram || a->cart>=s->carts || s->rams || s->sd || s->pi)
                return s->failure=JG_BAD;
            struct jg_cart *c=s->cart+a->cart;
            if (c->catalog || c->state!=JG_READY || c->request!=a->request ||
                !c->released || (a->opcode==JG_EVICT ? !c->retained :
                   a->opcode!=JG_KEEP || c->retained))
                return s->failure=JG_BAD;
            int rc=step(ctx,a);
            if (rc==JG_PAUSE) return rc;
            if (rc) return s->failure=rc<0 ? rc : JG_FAULT;
            jg_ack(s,a,c,NULL);
            continue;
        }
""" + marker)
    marker = "/* The model-specific adapter binds"
    data = edit(data, marker, actions + """
static int jc_ack(void *ctx, const struct jg_action *a)
{
    unsigned slot=*(const unsigned *)ctx, local=slot-mr_wave.slot;
    if (!mr_wave.active || local>=mr_wave.count || !MR_SP_JOINED ||
        controller.failure || v8c_tuple()!=V8C_BOOT || v8c_ahead_pending() || v8c_hp_pending())
        return JG_FAULT;
    if (a->opcode==JG_EVICT) {
        if (mr_ready[slot]!=a->request || mr_wave.prior[local]!=a->request ||
            mr_wave.next_id[local]==a->request ||
            mr_records[rh.phase-1][mr_wave.layer].fan[a->request])
            return JG_BAD;
        mr_ready[slot]=MR_EMPTY;
    } else {
        if (mr_ready[slot]!=MR_EMPTY || mr_wave.next_id[local]!=a->request ||
            mr_wave.next!=mr_wave.limit || mr_wave.joined[local]!=MR_COMPLETE)
            return JG_BAD;
        mr_ready[slot]=(uint8_t)a->request;
    }
    return JG_DONE;
}

static void jc_transition(unsigned slot, unsigned id, bool keep)
{
    if (id>=MR_EMPTY) v8c_retain(&controller,178);
    _Static_assert(sizeof jc_evict==sizeof(struct jg_action) &&
                   sizeof jc_keep==sizeof(struct jg_action), "one whole-slot transition");
    struct jg_action row=keep ? jc_keep[0] : jc_evict[0];
    if (row.request || row.cart || row.ram || row.flags ||
        row.opcode!=(keep ? JG_KEEP : JG_EVICT)) v8c_retain(&controller,178);
    row.request=(uint16_t)id;
    struct jg_cart cart={.request=(uint16_t)id,.state=JG_READY,
                         .retained=!keep,.released=true};
    struct jg_cursor cursor;
    jg_init(&cursor,0,&cart,1,NULL,0);
    if (jg_run(&cursor,&row,1,jc_ack,&slot)!=JG_DONE)
        v8c_retain(&controller,178);
}

""" + marker)
    for previous in ("TBJP", "TBJH"):
        data = data.replace(previous+",", TAG+",").replace('"'+previous+'"', '"'+TAG+'"')
    return (data.replace('"tbjp29"', '"tbjc29"').replace('"tbjh29"', '"tbjc29"')
            .replace('"tinybrain_joint_placement"', '"'+TARGET+'"')
            .replace('"tinybrain_joint_homes"', '"'+TARGET+'"'))


# Author · packed-lowering · Codex GPT-6 · session ID unavailable · trial-r79
