#!/usr/bin/env python3
"""CPU-only equivalence and sparse-geometry regression for approved byte KD.

Independent dense reference captures the preoptimization algorithm. It does
not contain any real teacher data or authorize C1 student training.
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import posttrained_byte_kd_torch_v1 as kd


def fixture(*, length: int, selected: tuple[int, ...], bf16: bool = False):
    torch.manual_seed(20261101)
    dtype = torch.bfloat16 if bf16 else torch.float32
    student = torch.randn((2, length, kd.VOCAB), dtype=dtype).requires_grad_(True)
    mapping = torch.arange(kd.VOCAB, dtype=torch.long) % kd.BYTE_CLASSES
    mapping[0], mapping[1] = kd.NATIVE_EOT, kd.UNMATCHED
    teacher = torch.zeros((2, length, kd.N_EVENTS), dtype=torch.float32)
    teacher[..., 97] = 0.55
    teacher[..., 98] = 0.44
    teacher[..., kd.NATIVE_EOT] = 0.005
    teacher[..., kd.UNMATCHED] = 0.005
    eligible = torch.zeros((2, length), dtype=torch.bool)
    for i in selected:
        eligible.flatten()[i] = True
    return student, teacher, mapping, eligible


def original_dense_loss(student, teacher, mapping, eligible, threshold=0.05):
    """The v1 full-matrix student softmax, used only for test comparison."""
    flat = teacher.float().reshape(-1, kd.N_EVENTS)
    aligned = eligible.reshape(-1)
    special = flat[:, kd.NATIVE_EOT] + flat[:, kd.UNMATCHED]
    admitted = aligned & (special <= threshold)
    assert bool(admitted.any())
    projection = kd.student_event_probs(student, mapping).reshape(-1, kd.N_EVENTS)
    p = projection[admitted, :kd.BYTE_CLASSES]
    q = flat[admitted, :kd.BYTE_CLASSES]
    p_cond = p / p.sum(-1, keepdim=True)
    q_cond = q / q.sum(-1, keepdim=True)
    return -(q_cond.detach() * torch.log(
        p_cond.clamp_min(torch.finfo(torch.float32).tiny))).sum(-1).mean()


class SparseKDMatchesOriginal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def check_case(self, length, selected, bf16=False, reject=None):
        student, teacher, mapping, eligible = fixture(
            length=length, selected=selected, bf16=bf16)
        if reject is not None:
            flat = teacher.reshape(-1, kd.N_EVENTS)
            flat[reject, 97] -= 0.2
            flat[reject, kd.NATIVE_EOT] += 0.2
        original_student = student.detach().clone().requires_grad_(True)
        original = original_dense_loss(
            original_student, teacher, mapping, eligible)
        new, receipt = kd.ordinary_byte_kd(student, teacher, eligible, mapping)
        expected_dose = len(selected) - int(reject in selected)
        self.assertEqual(receipt.admitted, expected_dose)
        self.assertEqual(receipt.rejected_special_mass,
                         int(reject in selected))
        self.assertEqual(receipt.total_positions, length * 2)
        self.assertTrue(torch.allclose(
            new.detach(), original.detach(), atol=2e-6, rtol=1e-6),
            (length, float(new.detach()), float(original.detach())))
        original.backward()
        new.backward()
        tolerance = 0.002 if bf16 else 2e-6
        self.assertTrue(torch.allclose(
            student.grad.float(), original_student.grad.float(),
            atol=tolerance, rtol=1e-4),
            (length, bf16, float(
                (student.grad.float() - original_student.grad.float()).abs().max())))
        mask = eligible.reshape(-1).clone()
        if reject is not None:
            mask[reject] = False
        self.assertEqual(float(student.grad.reshape(-1, kd.VOCAB)[~mask].abs().sum()), 0)

    def test_sparse_batch_many_inactive_positions(self):
        self.check_case(64, (3, 81, 119))

    def test_single_admitted_after_special_rejection(self):
        self.check_case(9, (1, 7), reject=7)

    def test_dense_batched_all_positions_admitted(self):
        self.check_case(5, tuple(range(10)))

    def test_bfloat16_sparse_gradient(self):
        self.check_case(8, (0, 14), bf16=True)

    def test_projection_never_sees_inactive_positions(self):
        student, teacher, mapping, eligible = fixture(
            length=128, selected=(4, 133, 247))
        original = kd.student_event_probs
        seen = []

        def spy(logits, student_map):
            seen.append(tuple(logits.shape))
            return original(logits, student_map)

        with mock.patch.object(kd, "student_event_probs", side_effect=spy):
            _, receipt = kd.ordinary_byte_kd(student, teacher, eligible, mapping)
        self.assertEqual(receipt.admitted, 3)
        self.assertEqual(seen, [(3, kd.VOCAB)])


if __name__ == "__main__":
    unittest.main()
