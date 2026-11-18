"""Scratch-only regression tests for calibration scope, geometry, and contention."""
import math
from types import SimpleNamespace
import unittest

from .inventory import Quantity
from .study_unpriced_pricing import (
    CHAIN, dma_shape, measured_dma, sample_ticks, price_new_services, contention_prices
)

def fake(id,operation,size=None,resource='sp_dma'):
    q=Quantity(size,'byte','SOURCE-CODE','test') if size else None
    return SimpleNamespace(id=id,operation=operation,resources=(resource,),size=q,
                           service_ref='scratch.'+id)

class CalibrationScopeTest(unittest.TestCase):
    def test_scale_pitches_are_from_source_rows_not_size(self):
        cases=[
            ('p00.q.sp.chunk0.scales',64,('read_to_sp',8,8,128)),
            ('p00.wg.sp.chunk0.scales',64,('read_to_sp',8,8,176)),
            ('p00.eg.sp.chunk0.scales',64,('read_to_sp',8,8,160)),
            ('p00.wd.sp.chunk0.scales',88,('read_to_sp',8,11,128)),
            ('p00.ed.sp.chunk0.scales',80,('read_to_sp',8,10,128)),
            ('token.rank_a.sp.chunk0.scales',64,('read_to_sp',8,8,32)),
            ('token.engram_projection.sp.chunk0.scales',64,('read_to_sp',8,8,256)),
        ]
        for ident,n,shape in cases:
            with self.subTest(ident=ident):
                event=fake(ident,'sp_input_dma_scales_2d',n)
                self.assertEqual(dma_shape(event),shape)
                self.assertIsNotNone(measured_dma(event))
        miss=fake('token.rank_b.sp.chunk0.scales','sp_input_dma_scales_2d',16)
        self.assertEqual(dma_shape(miss),('read_to_sp',8,2,4096))
        self.assertIsNone(measured_dma(miss))

    def test_sub_128_sums_are_not_extrapolated(self):
        for size in (32,40,44):
            with self.subTest(size=size):
                self.assertIsNone(measured_dma(fake('p00.q.sp.sums','sp_input_dma_sums',size)))
        self.assertEqual(sample_ticks(measured_dma(
            fake('token.rank_b.sp.sums','sp_input_dma_sums',8))[1], 'upper'),60)

    def test_narrow_dma_lower_zero_is_not_fabricated_nonzero(self):
        e=fake('p00.q.sp.chunk0.output','sp_output_dma',128)
        _,r,_=measured_dma(e)
        self.assertEqual(sample_ticks(r,'lower'),0)
        self.assertEqual(sample_ticks(r,'upper'),60)

    def test_attention_chunk_priced_only_from_insitu_fit_not_dma(self):
        chunk=fake('p00.attention.key0.half0.sp.compute0','rsp_attention_chunk',resource='rsp')
        bank=fake('p00.attention.key0.half0.sp.bank0','sp_input_dma_attention_bank',resource='sp_dma')
        new,record,skipped=price_new_services(SimpleNamespace(events=(chunk,bank)),{})
        self.assertEqual(set(new),{chunk.id})
        self.assertEqual(new[chunk.id].evidence_class,'MEASURED-PHYS-INSITU-CANDIDATE')
        self.assertTrue(150<new[chunk.id].value<200)
        self.assertEqual(record[0]['price_kind'],'insitu_affine_key')

    def test_attention_vector_is_incremental_isolated_point(self):
        events=(fake('p00.attention.key0.half0.sp.vector_load','rsp_attention_vector_load',resource='rsp'),
                fake('p00.attention.value0.half0.sp.result_init','rsp_attention_result_init',resource='rsp'))
        prices,records,skipped=price_new_services(SimpleNamespace(events=events),{})
        self.assertEqual(prices[events[0].id].value,7)
        self.assertEqual(prices[events[1].id].value,16)
        self.assertEqual([r['price_kind'] for r in records],['isolated_point']*2)
        self.assertEqual(len(skipped),0)

    def test_conditional_rdram_penalty_uses_only_positive_same_side_delta(self):
        dma=fake('p00.q.sp.chunk0.weight0','sp_input_dma_weight',1024)
        thin=fake('p00.q.sp.chunk0.activation0','sp_input_dma_activation',128)
        rsp=fake('p00.q.sp.chunk0.compute0','rsp_scaled_i4_group',resource='rsp')
        events=(dma,thin,rsp)
        prices={
          dma.id:Quantity(81,'cp0_tick','ANALYTIC-from-MEASURED-PHYS','base'),
          thin.id:Quantity(61,'cp0_tick','OBSERVED-PHYS-CONDITIONAL-UPPER','geometry'),
          rsp.id:Quantity(608,'cp0_tick','ANALYTIC-from-MEASURED-PHYS','base')}
        spans=[SimpleNamespace(event_id='pi',start=0,end=1000,resources=('pi',)),
               SimpleNamespace(event_id=dma.id,start=0,end=81,resources=('sp_dma',)),
               SimpleNamespace(event_id=thin.id,start=81,end=142,resources=('sp_dma',)),
               SimpleNamespace(event_id=rsp.id,start=142,end=750,resources=('rsp',))]
        mod,delta,by_op,hits=contention_prices(SimpleNamespace(events=events),prices,spans)
        self.assertEqual(delta[dma.id],16)
        self.assertEqual(delta[thin.id],16)
        self.assertEqual(delta[rsp.id],math.ceil(CHAIN['stream_minus_idle_ticks_per_group']))
        self.assertEqual(by_op['rsp_scaled_i4_group'],delta[rsp.id])
        self.assertEqual(hits['sp_input_dma_activation'],1)
        self.assertEqual(mod[thin.id].value,77)

    def test_source_graph_coverage_is_strictly_measured_geometry(self):
        from collections import Counter
        from .full_expansion import expand_all
        from .g3_recipe import compile_g3_reference
        from .service_catalog import price_graph
        graph=expand_all(compile_g3_reference(),overlap=True)
        catalog=price_graph(graph,cache_profile='hot-traced',tile_profile='synthetic-cold',
                            unpack_profile='synthetic-cold',wb_profile='dirty-traced',
                            scaled_group_profile='synthetic-resident',
                            numerics_profile='synthetic-warm',dma_profile='pi_idle_lower')
        prices,records,skipped=price_new_services(graph,catalog.prices)
        # a04f3a41 prices 261 G3 events (ordered_softmax_quant 160, activation_quant
        # 80, rope 20, input_pi 1): 69775+261.
        self.assertEqual(len(catalog.prices),70036)
        self.assertEqual(len(records),19590)
        # Same 261 events move from unpriced to catalog-priced: 2472-261.
        self.assertEqual(sum(e.service_ref is not None and e.id not in prices for e in graph.events),2211)
        by_op=Counter(r['operation'] for r in records)
        for op,n in [('sp_input_dma_activation',6721),('sp_output_dma',3908),
                     ('sp_input_dma_scales_2d',0),('sp_input_dma_attention_vector',640),
                     ('rsp_attention_vector_load',320),('rsp_attention_result_init',320),
                     ('sp_input_dma_sums',1)]:
            self.assertEqual(by_op[op],n)
        self.assertEqual(by_op['rsp_attention_chunk'],7680)
        self.assertEqual(by_op['sp_input_dma_attention_bank'],0)
        for k,v in catalog.prices.items():
            self.assertIs(prices[k],v)

if __name__=='__main__':
    unittest.main()
