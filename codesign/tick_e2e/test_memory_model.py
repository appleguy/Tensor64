import unittest
from codesign.tick_e2e.memory_model import (
    load_calibration_parameters,
    DEFAULT_PI_QUEUE_DEPTH,
    DEFAULT_SP_DMA_QUEUE_DEPTH,
    dcache_index,
    dcache_tag,
    icache_index,
    icache_tag,
    DCacheLineState,
    ICacheLineState,
    PIRequest,
    SPRequest,
    BusTransaction,
    solve_memory_model,
    replay_memory_model,
    load_numerics_records,
    MEASURED_REFERENCE_MS,
    TICKS_PER_MS,
)


class MemoryModelTest(unittest.TestCase):
    def test_calibrations_loaded_from_json(self):
        params = load_calibration_parameters()
        self.assertEqual(params['handshake_status_cycles'], 31)
        self.assertEqual(params['handshake_semaphore_cycles'], 32)
        self.assertEqual(params['handshake_mailbox_cycles'], 29)
        self.assertEqual(params['cached_load_use_cycles'], 4.0)
        self.assertEqual(params['cold_miss_excess_cycles'], 42)
        self.assertAlmostEqual(params['uncached_read_use_cycles'], 36.04166666, places=4)
        self.assertEqual(params['dirty_store_wb_cycles'], 21.0)
        self.assertEqual(params['uncached_write_sync_cycles'], 16.5)
        # Check underlying datasets are present
        self.assertIn('cases', params['cpu_numerics'])
        self.assertIn('cases', params['rsp_numerics'])
        self.assertIn('directions', params['sp_dma'])
        self.assertEqual(params['sp_dma']['queue']['full_after_second'], 31)

    def test_cache_indexing_and_line_states(self):
        # D-cache: 512 lines of 16 bytes
        self.assertEqual(dcache_index(0x0000), 0)
        self.assertEqual(dcache_index(0x0010), 1)
        self.assertEqual(dcache_index(0x1FF0), 511)
        self.assertEqual(dcache_index(0x2000), 0)  # wrap around 8 KiB (index 0)
        self.assertEqual(dcache_tag(0x0000), 0)
        self.assertEqual(dcache_tag(0x2000), 1)

        dstate = DCacheLineState(tag=1, valid=True, dirty=True, owner='cpu')
        self.assertTrue(dstate.dirty)
        self.assertEqual(dstate.owner, 'cpu')

        # I-cache: 512 lines of 32 bytes
        self.assertEqual(icache_index(0x0000), 0)
        self.assertEqual(icache_index(0x0020), 1)
        self.assertEqual(icache_index(0x3FE0), 511)
        self.assertEqual(icache_index(0x4000), 0)  # wrap around 16 KiB (index 0)
        self.assertEqual(icache_tag(0x0000), 0)
        self.assertEqual(icache_tag(0x4000), 1)

        istate = ICacheLineState(tag=1, valid=True, resident_kernel='epilogue')
        self.assertEqual(istate.resident_kernel, 'epilogue')

    def test_pi_queue_depth_1_no_pending_slot_parity(self):
        # 3 sequential PI transfers
        pi_reqs = [
            PIRequest(id='pi0', size_bytes=512, service_ticks=50),
            PIRequest(id='pi1', size_bytes=1024, service_ticks=100),
            PIRequest(id='pi2', size_bytes=256, service_ticks=30),
        ]
        cpsat_res = solve_memory_model(pi_requests=pi_reqs, pi_queue_depth=1)
        replay_res = replay_memory_model(pi_requests=pi_reqs, pi_queue_depth=1)

        self.assertTrue(cpsat_res.optimal)
        self.assertEqual(cpsat_res.makespan, 180)
        self.assertEqual(replay_res.makespan, 180)
        self.assertEqual(cpsat_res.pi_intervals, replay_res.pi_intervals)
        self.assertEqual(
            cpsat_res.pi_intervals,
            {'pi0': (0, 50), 'pi1': (50, 150), 'pi2': (150, 180)},
        )

    def test_sp_dma_cumulative_2_queue_parity(self):
        # 3 SP DMA requests submitted together:
        # req0 (dur 40): admitted tick 0, serves [0, 40)
        # req1 (dur 60): admitted tick 0 (into pending slot), serves [40, 100)
        # req2 (dur 20): queue is full at tick 0 (2 requests), so cannot admit until req0 completes at tick 40.
        #                admitted tick 40, serves [100, 120)
        sp_reqs = [
            SPRequest(id='sp0', size_bytes=1024, direction='to_dmem', service_ticks=40),
            SPRequest(id='sp1', size_bytes=2048, direction='to_dmem', service_ticks=60),
            SPRequest(id='sp2', size_bytes=512, direction='from_dmem', service_ticks=20),
        ]
        cpsat_res = solve_memory_model(sp_requests=sp_reqs, sp_dma_queue_depth=2)
        replay_res = replay_memory_model(sp_requests=sp_reqs, sp_dma_queue_depth=2)

        self.assertTrue(cpsat_res.optimal)
        self.assertEqual(cpsat_res.makespan, 120)
        self.assertEqual(replay_res.makespan, 120)
        self.assertEqual(cpsat_res.sp_service_intervals, replay_res.sp_service_intervals)
        self.assertEqual(
            cpsat_res.sp_service_intervals,
            {'sp0': (0, 40), 'sp1': (40, 100), 'sp2': (100, 120)},
        )
        self.assertEqual(cpsat_res.sp_queue_intervals, replay_res.sp_queue_intervals)
        # req2 could only be admitted at tick 40 after req0 finished
        self.assertEqual(cpsat_res.sp_queue_intervals['sp2'], (40, 120))
        self.assertIn('sp1', replay_res.wait_reasons)
        self.assertEqual(replay_res.wait_reasons['sp1'], 'sp_dma_busy')

    def test_rdram_bus_no_overlap_parity(self):
        txs = [
            BusTransaction(id='bus0', requester='cpu', address=0x1000, bus_ticks=25),
            BusTransaction(id='bus1', requester='sp_dma', address=0x2000, bus_ticks=35),
            BusTransaction(id='bus2', requester='pi', address=0x3000, bus_ticks=15),
        ]
        cpsat_res = solve_memory_model(bus_transactions=txs)
        replay_res = replay_memory_model(bus_transactions=txs)

        self.assertTrue(cpsat_res.optimal)
        self.assertEqual(cpsat_res.makespan, 75)
        self.assertEqual(replay_res.makespan, 75)
        self.assertEqual(cpsat_res.bus_intervals, replay_res.bus_intervals)

    def test_numerics_records_loaded_without_redefinition(self):
        records = load_numerics_records()
        self.assertIn('number_formats', records)
        self.assertIn('tensor_reps', records)
        self.assertIn('kernel_variants', records)
        self.assertIn('attn.score.q8_8.v2', records['number_formats'])
        self.assertIn('attn.scores.cpu', records['tensor_reps'])
        self.assertIn('attn.softmax.cpu_lut', records['kernel_variants'])

    def test_reference_runtime_delta(self):
        # 777.092261 ms reference check
        from codesign.tick_e2e.token_triage import diagnose
        from codesign.tick_e2e.g3_recipe import compile_g3_reference
        graph = compile_g3_reference()
        diag = diagnose(graph)
        delta_ms = diag['priced_only_gap_to_reference_ms']
        self.assertAlmostEqual(diag['reference_ms'], MEASURED_REFERENCE_MS, places=5)
        # Delta against physical 777.092 ms baseline
        self.assertLess(delta_ms, 0)  # priced-only subset is below reference


if __name__ == '__main__':
    unittest.main()
