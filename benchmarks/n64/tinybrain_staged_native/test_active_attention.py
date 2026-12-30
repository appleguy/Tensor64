"""Active-demand lowering keeps canonical extents and existing defaults."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import json

import joint_split_schedule as split
import planner_build
import joint_workload_v6 as workload
import whole_split_v6 as whole
from v6_tile_geometry import ACTIVE_TILE_CAPACITY, first_tile_rows, planned_cut, tile_capacity


def fixture():
    groups, chunks, waves = [], [], []
    for role, start, count in (('q',0,2),('k',2,1),('v',3,1),('o',4,2)):
        packets = [dict(cart=0x10200000+i*512,pi_bytes=512) for i in range(start,start+count)]
        group = dict(id='cold.0.'+role,layer=0,role=role,requests=packets)
        groups.append(group)
        chunks.append(dict(id=group['id'],first=0,count=count,backend='compound',actions=[]))
        waves.append(dict(layer=0,role=role,packets=packets))
    cold=dict(schema='tick-cold-v1',image='x',landing=[0x80010000,0x80010400],groups=groups)
    doc=dict(schema='tick-split-v1',image='x',landing=cold['landing'],chunks=chunks)
    rows = [[0,'SD_ISSUE',0,0],[0,'SD_READY',0,0],[0,'PI_ISSUE',0,0],
            [0,'PI_JOIN_RESTORE',0,0],[1,'SD_ISSUE',1,0],[0,'USE',0,0],
            [0,'RELEASE',0,0],[1,'SD_READY',1,0],[1,'PI_ISSUE',1,0],
            [1,'PI_JOIN_RESTORE',1,0],[1,'USE',1,0],[1,'RELEASE',1,0],
            [0,'KEEP',0,0],[1,'KEEP',1,0]]
    run=dict(layer=0,roles=['k','v'],first=0,count=2,actions=rows)
    return cold,doc,waves,run


class ActiveAttentionTest(unittest.TestCase):
    def test_data_word_only_changes_the_cut(self):
        source = (split.HERE.parent/'tinybrain/tinybrain.c').read_text()
        def emit(first):
            doc = dict(active_demand=True)
            if first is not None:
                doc.update(prompt_rows=33, first_tile_rows=first)
            bind = split.bind_active(SimpleNamespace(read_text=lambda: json.dumps(doc)),
                                     33, cut_word=True)
            return bind(SimpleNamespace(name='tinybrain.c'), source)
        a, b = emit(16), emit(32)
        self.assertEqual(a.replace("jp_first_tile_rows = 16u", "jp_first_tile_rows = 32u"), b)
        self.assertIn("unsigned cut = jp_first_tile_rows;", b)
        self.assertIn("cut >= (unsigned)count || (unsigned)count-cut > TILE", b)
        for invalid in (None, 0, 33):
            with self.assertRaises(ValueError):
                emit(invalid)

    def test_cut_binds_two_legal_tiles_and_preserves_default(self):
        source = (split.HERE.parent/'tinybrain/tinybrain.c').read_text()
        unit = SimpleNamespace(name='tinybrain.c')
        def bind(doc, n):
            return split.bind_active(SimpleNamespace(read_text=lambda: json.dumps(doc)), n)
        self.assertIs(bind(dict(active_demand=True), 32), split.active_apply)
        implicit = bind(dict(active_demand=True), 33)
        self.assertIn("current.calls!=11+12*(steps+1)", implicit(
            SimpleNamespace(name="native.c"), "current.calls!=12*(steps+1)"))
        self.assertEqual(implicit(unit, source), split.active_apply(unit, source))
        with self.assertRaises(ValueError):
            bind(dict(active_demand=True), 65)
        for rows, first in ((33, 1), (33, 32), (23, 11), (64, 32)):
            with self.subTest(rows=rows, first=first):
                doc = dict(active_demand=True, prompt_rows=rows, first_tile_rows=first)
                self.assertEqual(first_tile_rows(doc, rows), first)
                self.assertEqual(planned_cut(doc, rows), (rows, first))
                check = bind(doc, rows)(SimpleNamespace(name="native.c"),
                                        "if (current.calls!=12*(steps+1)) bad=10;")
                self.assertIn("current.calls!=11+12*(steps+1)", check)
                generated = bind(doc, rows)(unit, source)
                self.assertIn(f'if (!position && predict && count == {rows}) n = {first};', generated)
                self.assertIn('else n = count < TILE ? count : TILE;', generated)
                self.assertIn('exec_positions[t] = position + row_base + t;', generated)
                with self.assertRaises(ValueError):
                    bind(doc, rows + 1)

    def test_invalid_cut_or_inactive_reader(self):
        for rows, first in ((33,0), (33,True), (33,None), (33,1.0), (23,23),
                            (34,1), (34,33), (65,32), (None,1)):
            with self.subTest(rows=rows, first=first), self.assertRaises(ValueError):
                planned_cut(dict(active_demand=True, prompt_rows=rows, first_tile_rows=first))
        with self.assertRaises(ValueError):
            planned_cut(dict(prompt_rows=33, first_tile_rows=32))
        with self.assertRaises(ValueError):
            planned_cut(dict(active_demand=True, prompt_rows=33))
        with patch('v6_tile_geometry.tile_capacity', return_value=16):
            with self.assertRaises(ValueError):
                first_tile_rows(dict(active_demand=True, first_tile_rows=16), 33)

    def test_kv_only_preserves_qo_and_flat_packet_identity(self):
        cold,doc,waves,run=fixture()
        active=dict(doc,active_demand=True,attention_runs=[run])
        selected,modified=split.selected_tables(active,cold,((0,r) for r in 'qkvo'))
        self.assertEqual([c['id'] for c in selected['chunks']],
                         ['cold.0.q','cold.0.k','cold.0.o'])
        before=[p for g in cold['groups'] for p in g['requests']]
        after=[p for g in modified['groups'] for p in g['requests']]
        self.assertEqual(after,before)
        self.assertEqual(planner_build.reconcile_split(active,cold,waves)['split_packets'],2)
        self.assertEqual(doc['chunks'][0],selected['chunks'][0])
        self.assertEqual(doc['chunks'][-1],selected['chunks'][-1])

    def test_rejects_unenabled_or_overlapping_active_runs(self):
        cold,doc,waves,run=fixture()
        with self.assertRaisesRegex(ValueError,'active demand'):
            split.selected_chunks(dict(doc,attention_runs=[run]))
        full=dict(layer=0,first=0,count=2,actions=run['actions'])
        with self.assertRaises(ValueError):
            split.selected_tables(dict(doc,active_demand=True,attention_runs=[full]),
                                  cold,((0,r) for r in 'qkvo'))
        with self.assertRaises(ValueError):
            split.selected_chunks(dict(doc,active_demand=True,attention_runs=[run,run]))

    def test_guard_only_for_opted_in_native_transform(self):
        source='static void jvh_launch(unsigned request)\n{\n    work();\n}\n'
        unit=SimpleNamespace(name='native.c')
        result=split.active_apply(unit,source)
        self.assertTrue(result.startswith('#define JG_ACTIVE_DEMAND 1\n'))
        self.assertIn(f'#define JG_ACTIVE_TILE_CAPACITY {ACTIVE_TILE_CAPACITY}\n',result)
        self.assertIn('if (rh.phase==1) return;',result)
        self.assertEqual(split.active_apply(SimpleNamespace(name='tinybrain.c'),source),source)

    def test_tile_size_and_workload_limit_share_contract(self):
        self.assertEqual(tile_capacity('enum { TILE = 16 };'),16)
        doc=dict(schema='tinybrain-workload-v1',name='tile_test',prompt=[1]*33,cap=1)
        with patch.object(workload,'Path') as path:
            path.return_value.read_text.return_value=json.dumps(doc)
            with self.assertRaises(ValueError):
                workload.load('unused')
            self.assertEqual(workload.load('unused',active_demand=True).position,33)
            with patch.object(workload,'tile_capacity',return_value=16):
                with self.assertRaises(ValueError):
                    workload.load('unused',active_demand=True)
                doc['prompt']=[1]*32
                path.return_value.read_text.return_value=json.dumps(doc)
                self.assertEqual(workload.load('unused',active_demand=True).position,32)
        with patch.object(whole,'tile_capacity',return_value=16):
            self.assertEqual(whole.check_prompt_length(16),16)
            with self.assertRaises(ValueError):
                whole.check_prompt_length(17)


if __name__ == '__main__':
    unittest.main()
