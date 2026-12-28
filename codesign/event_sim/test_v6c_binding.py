from codesign.event_sim import v6_consumer_pack as pack, v6_packed_experts as experts


def test_packed_binding_preserves_band_bytes_and_release_guards():
    for name in ('aligned62','stable213'):
        width,slots=pack.slots(name)
        assert width==111
        owners=tuple((slots[i],) for i in range(4))
        for down in (288,420):
            placement,plan=experts.v6c_transfers(down,owners)
            assert placement.depths==(1,1,1,1)
            assert len(placement.releases)==7
            assert len(plan.rows)==112
            assert sum(n for _,parts in plan.rows for _,n,_,_ in parts)==4*plan.bundle_bytes


def test_split_first_band_cannot_claim_whole_band_bridge():
    _,slots=pack.slots('stable213')
    split=next(a for a in slots if len(pack.rank_plan(288,111,(a,))[0][1])>1)
    owners=((slots[0],),(split,),(slots[1],),(slots[2],))
    _,plan=experts.v6c_transfers(288,owners)
    assert len(plan.rows[28][1])>1
    assert not experts.bridge_mask(plan,0)&1
