"""Compare candidate pass scheduling to the exact training forward method."""
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from forward_pass_schedule_v2 import forward_passes

SOURCE = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64/experiments/t64_quality/t64cs_hybrid.py')
SHA = 'cbdb21af61ca5c1335f5d8978383ca20d64e3f59967f267fb0345431e06732b1'


class RouteCtx:
    pass


def source_forward():
    content = SOURCE.read_bytes()
    if hashlib.sha256(content).hexdigest() != SHA:
        raise AssertionError('training source changed')
    tree = ast.parse(content)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'T64CSHybrid')
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    # Postponed annotations avoid evaluating unrelated training type names.
    module = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), fn], type_ignores=[])
    namespace = {'torch': torch, 'mla': SimpleNamespace(RouteCtx=RouteCtx)}
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), 'exec'), namespace)
    return namespace['forward']


class PassScheduleTests(unittest.TestCase):
    def test_actual_forward_passes_and_hidden_lineage(self):
        forward = source_forward()
        for mode in (None, 'prev_token', 'early_layer', 'prev_token_early'):
            for passes in (1, 2, 4):
                for detach in (False, True):
                    for features in (False, True):
                        calls, shifts = [], []
                        class Lookahead:
                            def shifted(self, hidden, batch, length):
                                shifts.append((None if hidden is None else int(hidden.item()), batch, length,
                                               None if hidden is None else hidden.requires_grad))
                                return hidden
                        class Model:
                            cfg = SimpleNamespace(moe_route_source=mode, moe_prev_passes=passes,
                                                  moe_route_detach=detach, use_moe=False, moe_telemetry=False)
                            lookahead = None if mode is None else Lookahead()
                            def _forward_impl(self, ids, left, ctx, return_head_features=False):
                                prior = getattr(ctx, 'prev_h', None) if ctx else None
                                calls.append(None if prior is None else int(prior.item()))
                                hidden = torch.tensor(float(len(calls)), requires_grad=True) * 1
                                return (hidden, None, hidden, None) if return_head_features else (None, None, hidden)
                        if mode == 'prev_token' and passes == 1 and detach:
                            # The source detaches None before its first (and only) pass.
                            with self.assertRaisesRegex(AttributeError, "NoneType.*detach"):
                                forward(Model(), torch.zeros((2, 3), dtype=torch.int64), return_head_features=features)
                            self.assertEqual(calls, [])
                            with self.assertRaisesRegex(ValueError, 'requires at least two passes'):
                                forward_passes(mode, passes, detach)
                            continue
                        result = forward(Model(), torch.zeros((2, 3), dtype=torch.int64), return_head_features=features)
                        expected = forward_passes(mode, passes, detach)
                        self.assertEqual(calls, [None if prior is None else prior + 1 for _, prior, _ in expected])
                        self.assertEqual(len(result), 3 if features else 2)
                        if mode == 'prev_token':
                            self.assertEqual([x[0] for x in shifts], calls)
                            self.assertTrue(all(x[1:3] == (2, 3) for x in shifts))
                            self.assertTrue(all(x[3] is (not detach) for x in shifts[1:]))
                        else:
                            self.assertEqual(shifts, [])
        self.assertEqual(hashlib.sha256(SOURCE.read_bytes()).hexdigest(), SHA)

    def test_invalid_candidate_configuration(self):
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                forward_passes('prev_token', value)
        with self.assertRaises(ValueError):
            forward_passes('other')
        with self.assertRaises(ValueError):
            forward_passes('prev_token', 2, 1)


if __name__ == '__main__':
    unittest.main()
