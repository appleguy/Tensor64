"""Compare supplied link, route and landing choices to the saved warm decision."""
from dataclasses import replace
import json
from pathlib import Path
import sys

from token_complete import Complete, Symbols, LINK, hz
from token_inputs import TokenInputs
from codesign.tick_e2e.horizon_verify import verify


def check(timed, lane):
    link = Symbols(LINK)
    original = json.loads((lane/'token_complete.json').read_text())
    baseline = TokenInputs.deployed(timed, lane, offsets=(0, 0x700))
    for count in (2, 1):
        config = baseline if count == 2 else replace(baseline, offsets=(0,), landing_count=1)
        token = Complete(timed, lane, link, inputs=config)
        stages = tuple(token.program_step(s) for s in token.compose_all())
        n = size = native = resident = 0
        for stage, saved in zip(stages, original['waves'], strict=True):
            w = stage.wave
            assert len(w.grants['rdram'].windows) == (1 if stage.fixed_home else count)
            known = {c.band.id: c.address for c in w.carry}
            for r, packet in zip(w.requests, saved['packets'], strict=True):
                b = r.band
                assert (b.lba, b.pi_bytes, b.valid_bytes, b.row, b.role) == tuple(
                    packet[k] for k in ('lba', 'bytes', 'valid', 'row', 'role'))
                if stage.fixed_home:
                    assert w.grants['rdram'].windows[0][0] == packet['ram']
                    assert w.grants['cart'].windows[0][0] == packet['source']
                    assert w.model.bindings[r.consumers[0]] == saved['binding']
                    native += 1
                if b.id in known:
                    assert known[b.id] == packet['source']
                    resident += 1
                n += 1
                size += b.pi_bytes
        # Exercise the real scratch -> norm -> Q handoff independently of the full search.
        prefix = stages[:next(i+1 for i, s in enumerate(stages)
                              if s.wave.requests[0].band.role == 'q')]
        orders = (tuple(s.allow_early and count > 1 for s in prefix),)
        result = hz.select_horizon(prefix, orders=orders, limit=len(config.offsets))
        assert verify(prefix, result)
        assert len(result.audit['rows']) == len(config.offsets)
        assert config.memory(result.state.layout)['landing_count'] == count
        print('landings', count, 'layouts', len(result.audit['rows']), 'groups', len(stages),
              'reads', n, 'bytes', size, 'native', native, 'retained', resident, flush=True)


if __name__ == '__main__':
    check(*map(Path, sys.argv[1:]))

# Author · tensor64-lead · Codex GPT-6 · 01a2ae42-1118-7330-b05d-5223a6fe2e96 · trial-r79.1
