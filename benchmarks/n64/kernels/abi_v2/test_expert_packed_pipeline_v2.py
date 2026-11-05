import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST synthetic packed expert composition; not a full-model or RSP oracle."""
import ctypes as C
import hashlib
import pathlib
import subprocess
import tempfile
import unittest

import numpy as np
import torch
from benchmarks.n64.kernels.abi_v2 import projection_scalar_v2 as scalar
from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k
from benchmarks.n64.kernels.abi_v2.expert_combine_v2 import combine
from benchmarks.n64.kernels.abi_v2.expert_dispatch_v2 import dispatch
from benchmarks.n64.kernels.abi_v2.expert_swiglu_v2 import swiglu
from benchmarks.n64.kernels.abi_v2.test_expert_swiglu_v2 import bits, val
from benchmarks.n64.kernels.abi_v2.test_projection_width_candidate_v2 import Width
from benchmarks.n64.kernels.abi_v2.test_two_stage_head_v2 import quantize
from benchmarks.n64.kernels.abi_v2.test_expert_dispatch_v2 import _expert_positions
from benchmarks.n64.kernels.abi_v2.router_integer_candidate_v2 import gate, Q

HERE = pathlib.Path(__file__).resolve().parent


class PackedExperts(Width):
    def test_packed_projections_dispatch_and_overflow(self):
        with build.TemporaryDirectory() as td:
            lib = pathlib.Path(td) / 'activation.dylib'
            sources = ('expert_swiglu_scalar_v2.c', 'sigmoid_q30_v2.c',
                       'router_input_bits_v2.c', 'router_q30_core_v2.c')
            build.run(['cc', '-std=c11', '-O2', '-fno-fast-math', '-ffp-contract=off',
                            '-Wall', '-Wextra', '-Werror', '-dynamiclib',
                            *(str(HERE / p) for p in sources), '-o', str(lib)], check=True)
            dll = C.CDLL(str(lib))
            act = dll.expert_swiglu_scalar_v2
            act.argtypes = [C.c_uint32, C.c_uint32, C.POINTER(C.c_uint32)]
            act.restype = C.c_int
            sigmoid = dll.sigmoid_q30_bits
            sigmoid.argtypes = [C.c_uint32, C.POINTER(C.c_uint32)]
            sigmoid.restype = C.c_int
            ep = self.lib.t64_q6_epilogue
            ep.argtypes = [C.c_int32, C.c_float, C.POINTER(C.c_float)]
            ep.restype = C.c_bool
            norm = k.ROOT / 'benchmarks/n64/kernels/norm_quant.c'
            norm_hash = '60f9be76d0fbdf9ec4e88aa390373ca39c34601af8fb22ada1ec7c9e4a77811b'
            self.assertEqual(hashlib.sha256(norm.read_bytes()).hexdigest(), norm_hash)
            quant_lib = pathlib.Path(td) / 'quant.dylib'
            build.run(['cc', '-std=c11', '-O2', '-shared', '-fPIC', '-ffp-contract=off',
                            '-fno-fast-math', str(norm), '-o', str(quant_lib)], check=True)
            quant_dll = C.CDLL(str(quant_lib))
            cq_fn = quant_dll.t64_quantize_act
            cq_fn.argtypes = [C.POINTER(C.c_float), C.c_uint, C.POINTER(k.Quant)]
            cq_fn.restype = C.c_bool

            def sig_ref(x):
                # Separate exact-rational preprocessing and integer softmax from
                # the compiled C sigmoid used by the activation stage.
                winner, selected = gate([0.0, x])
                expected = selected if winner == 1 else Q - selected
                out = C.c_uint32()
                self.assertEqual(sigmoid(bits(x), C.byref(out)), 0)
                self.assertEqual(out.value, bits(expected / Q))
                return expected / Q

            rng = np.random.default_rng(340341)
            # All widths are full groups supported by the exporter.
            matrices = [[k.matrix(rng.uniform(-.25, .25, (rows, 64)).astype(np.float32))
                         for rows in (64, 64, 64)] for _ in range(3)]
            routes = [[0, 1], [0, 2], [0, 1], [2, 1], [2, 0]]
            weights = [[.25, .75], [.4, .6], [.3, .7], [.5, .5], [.8, .2]]
            capacity = 2
            schedule = dispatch(routes, 3, capacity)
            flat_routes = torch.tensor(routes, dtype=torch.int64).reshape(-1)
            positions = _expert_positions(flat_routes, 3, False).tolist()
            reference_schedule = [(i // 2, i % 2, int(expert), positions[i],
                                   positions[i] < capacity)
                                  for i, expert in enumerate(flat_routes.tolist())]
            self.assertEqual(schedule, reference_schedule)
            self.assertTrue(any(not keep for *_, keep in schedule))
            raw_inputs = rng.uniform(-1, 1, (len(routes), 64)).astype(np.float32)
            gamma = rng.uniform(.5, 1.5, 64).astype(np.float32)
            norm_candidate = pathlib.Path(td) / 'norm_candidate.dylib'
            build.run(['cc', '-std=c11', '-O2', '-shared', '-fPIC',
                            '-frounding-math', '-ffp-contract=off', '-fno-fast-math',
                            '-I', str(k.ROOT / 'benchmarks/n64/kernels'),
                            str(HERE / 'norm_quant_integer_sqrt_v2.c'),
                            str(HERE / 'sqrt_f32_v2.c'), '-o', str(norm_candidate)], check=True)
            norm_fn = C.CDLL(str(norm_candidate)).t64_norm_quant
            norm_fn.argtypes = [C.POINTER(C.c_float), C.POINTER(C.c_float), C.c_uint,
                                C.POINTER(k.Quant), C.POINTER(C.c_float)]
            norm_fn.restype = C.c_bool
            inputs = np.empty_like(raw_inputs)
            reference_inputs = np.empty_like(raw_inputs)
            for index, row in enumerate(raw_inputs):
                codes = np.empty(64, np.int16)
                sums = np.empty(1, np.int32)
                qnorm = k.Quant(k.ptr(codes, C.c_int16), k.ptr(sums, C.c_int32), 0, 0)
                self.assertTrue(norm_fn(k.ptr(row, C.c_float), k.ptr(gamma, C.c_float), 64,
                                        C.byref(qnorm), k.ptr(inputs[index], C.c_float)))
                total = np.float32(0)
                for value in row:
                    total = np.float32(total + np.float32(value * value))
                variance = np.float32(np.float32(total / np.float32(64)) + np.float32(1e-6))
                inv = np.float32(np.float32(1) / np.sqrt(variance, dtype=np.float32))
                expected_norm = np.asarray([np.float32(np.float32(v * inv) * g)
                                            for v, g in zip(row, gamma)], dtype=np.float32)
                np.testing.assert_array_equal(inputs[index].view(np.uint32),
                                              expected_norm.view(np.uint32))
                reference_inputs[index] = expected_norm
                scale_ref, codes_ref, sums_ref = quantize(expected_norm)
                self.assertEqual((bits(qnorm.scale), codes.tolist(), sums.tolist()),
                                 (bits(scale_ref), codes_ref.tolist(), sums_ref.tolist()))
            slots_c = [[[0.0] * 64 for _ in range(capacity)] for _ in range(3)]
            slots_ref = [[[0.0] * 64 for _ in range(capacity)] for _ in range(3)]

            def project_c(matrix, x):
                m, codes, scales = matrix
                c_input = np.asarray(x, dtype=np.float32)
                c_codes = np.empty(64, np.int16)
                c_sums = np.empty(1, np.int32)
                q = k.Quant(k.ptr(c_codes, C.c_int16), k.ptr(c_sums, C.c_int32), 0, 0)
                self.assertTrue(cq_fn(k.ptr(c_input, C.c_float), 64, C.byref(q)))
                out = np.zeros(m.rows, np.int32)
                scratch = np.zeros(m.rows, np.int32)
                self.assertEqual(self.f(C.byref(m), C.byref(q), k.ptr(out, C.c_int32),
                                        k.ptr(scratch, C.c_int32), m.rows), 0)
                c_values = []
                for score in out:
                    result = C.c_float()
                    self.assertTrue(ep(int(score), q.scale, C.byref(result)))
                    c_values.append(result.value)
                return c_values, (bits(q.scale), c_codes.tolist(), c_sums.tolist(), out.tolist())

            def project_ref(matrix, x):
                m, codes, scales = matrix
                scale, qa, sums = quantize(x)
                scores = scalar.scores(m.rows, 64, bytes(codes), bytes(scales), qa)
                values = [np.float32(np.float32(s) * np.float32(scale / np.float32(64))) for s in scores]
                return values, (bits(scale), qa.tolist(), sums.tolist(), scores)

            trace_c, trace_ref = [], []

            for token, choice, expert, position, keep in schedule:
                if not keep:
                    continue
                gate_c, gate_trace = project_c(matrices[expert][0], inputs[token])
                up_c, up_trace = project_c(matrices[expert][1], inputs[token])
                intermediate_c = []
                for g, u in zip(gate_c, up_c):
                    out = C.c_uint32()
                    self.assertEqual(act(bits(g), bits(u), C.byref(out)), 0)
                    intermediate_c.append(val(out.value))
                slots_c[expert][position], down_trace = project_c(matrices[expert][2], intermediate_c)
                trace_c.append((gate_trace, up_trace, [bits(x) for x in intermediate_c], down_trace))
            for token, choice, expert, position, keep in reference_schedule:
                if not keep:
                    continue
                gate_ref, gate_trace = project_ref(matrices[expert][0], reference_inputs[token])
                up_ref, up_trace = project_ref(matrices[expert][1], reference_inputs[token])
                intermediate_ref = swiglu(gate_ref, up_ref, sig_ref)
                slots_ref[expert][position], down_trace = project_ref(matrices[expert][2], intermediate_ref)
                trace_ref.append((gate_trace, up_trace, [bits(x) for x in intermediate_ref], down_trace))
            self.assertEqual(trace_c, trace_ref)
            actual = combine(routes, weights, slots_c, 3, capacity)
            kept = [(t, c, e, p) for t, c, e, p, keep in reference_schedule if keep]
            indices = torch.tensor([e * capacity + p for t, c, e, p in kept])
            tokens = torch.tensor([t for t, c, e, p in kept])
            w = torch.tensor([weights[t][c] for t, c, e, p in kept], dtype=torch.float32)
            source_slots = torch.tensor(slots_ref, dtype=torch.float32).reshape(-1, 64)
            expected = torch.zeros(len(routes), 64, dtype=torch.float32)
            expected.index_add_(0, tokens, source_slots[indices] * w[:, None])
            self.assertEqual([bits(x) for row in actual for x in row],
                             [bits(x) for row in expected.tolist() for x in row])
            # Feed the computed routed outputs into the proposed residual stage.
            # Execute a separate synthetic shared SwiGLU branch on the same
            # normalized synthetic inputs. This is still not a full block.
            residual_lib = pathlib.Path(td) / 'residual.dylib'
            build.run(['cc', '-O2', '-fno-fast-math', '-ffp-contract=off',
                            '-dynamiclib', str(HERE / 'residual_v2.c'),
                            '-o', str(residual_lib)], check=True)
            residual_fn = C.CDLL(str(residual_lib)).residual_v2
            ptr = C.POINTER(C.c_float)
            residual_fn.argtypes = [ptr, ptr, ptr, ptr, ptr, C.c_size_t]
            residual_fn.restype = C.c_int
            x = raw_inputs.copy()
            shared_matrix = [k.matrix(rng.uniform(-.25, .25, (rows, 64)).astype(np.float32))
                             for rows in (64, 64, 64)]
            shared_c, shared_ref = [], []
            for row, ref_row in zip(inputs, reference_inputs):
                gc, gt = project_c(shared_matrix[0], row)
                uc, ut = project_c(shared_matrix[1], row)
                gr, grt = project_ref(shared_matrix[0], ref_row)
                ur, urt = project_ref(shared_matrix[1], ref_row)
                self.assertEqual((gt, ut), (grt, urt))
                ac = []
                for g, u in zip(gc, uc):
                    out = C.c_uint32()
                    self.assertEqual(act(bits(g), bits(u), C.byref(out)), 0)
                    ac.append(val(out.value))
                ar = swiglu(gr, ur, sig_ref)
                self.assertEqual([bits(v) for v in ac], [bits(v) for v in ar])
                dc, dt = project_c(shared_matrix[2], ac)
                dr, drt = project_ref(shared_matrix[2], ar)
                self.assertEqual(dt, drt)
                shared_c.append(dc)
                shared_ref.append(dr)
            shared = np.asarray(shared_c, dtype=np.float32)
            np.testing.assert_array_equal(shared.view(np.uint32),
                                          np.asarray(shared_ref, dtype=np.float32).view(np.uint32))
            routed = np.asarray(actual, dtype=np.float32)
            scratch, output = np.empty_like(x), np.full_like(x, -123.)
            args = [k.ptr(a, C.c_float) for a in (x, shared, routed, scratch, output)]
            self.assertEqual(residual_fn(*args, x.size), 0)
            expected_block = torch.from_numpy(x) + (torch.tensor(shared_ref, dtype=torch.float32) + expected)
            np.testing.assert_array_equal(output.view(np.uint32),
                                          expected_block.numpy().view(np.uint32))
            self.assertEqual(hashlib.sha256(norm.read_bytes()).hexdigest(), norm_hash)


if __name__ == '__main__':
    unittest.main()
