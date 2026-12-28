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
