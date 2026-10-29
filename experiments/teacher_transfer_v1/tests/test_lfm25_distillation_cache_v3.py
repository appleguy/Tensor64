import torch
from types import SimpleNamespace

from experiments.teacher_transfer_v1.lfm25_distillation_cache_v3 import (
    Fp32Head, consecutive_groups, teacher_logits, teacher_logits_batch,
)


class TinyHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(35, dtype=torch.float32).reshape(7, 5) / 17)

    def forward(self, hidden):
        return hidden @ self.weight.T


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = TinyHead()

    def get_output_embeddings(self):
        return self.head

    def forward(self, input_ids, use_cache=False, logits_to_keep=None):
        hidden = input_ids.float().unsqueeze(-1).expand(-1, -1, 5) / 11
        if logits_to_keep is not None:
            hidden = hidden[:, logits_to_keep, :]
        return SimpleNamespace(logits=self.head(hidden))


def test_batched_selection_matches_individual_rows_cpu():
    model = TinyModel()
    head = Fp32Head(model)
    prompts = [[1, 2, 3, 4], [5, 6, 7, 8]]
    selected = [[0, 2], [1, 3]]
    union = sorted(set().union(*map(set, selected)))
    batched = teacher_logits_batch(model, prompts, union, 'cpu', head)
    union_index = {row: i for i, row in enumerate(union)}
    for i, rows in enumerate(selected):
        individual = teacher_logits(model, prompts[i], rows, 'cpu', head)
        selected_from_batch = batched[i, [union_index[row] for row in rows]]
        torch.testing.assert_close(selected_from_batch, individual, rtol=0, atol=0)


def test_groups_keep_order_and_split_on_length_or_limit():
    samples = [{'prompt_ids': list(range(n)), 'tag': i} for i, n in enumerate([4, 4, 3, 3, 3, 4])]
    groups = [(start, [s['tag'] for s in group]) for start, group in consecutive_groups(samples, 2)]
    assert groups == [(0, [0, 1]), (2, [2, 3]), (4, [4]), (5, [5])]
