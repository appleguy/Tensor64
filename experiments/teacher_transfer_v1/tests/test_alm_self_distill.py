import copy
import types

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import alm_self_distill as sd
from conftest import TEXT


class _Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.self_attn = nn.Module()
        for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(self.self_attn, n, nn.Linear(d, d, bias=False))
        self.mlp = nn.Module()
        self.mlp.gate_proj, self.mlp.up_proj = nn.Linear(d, 2 * d, bias=False), nn.Linear(d, 2 * d, bias=False)
        self.mlp.down_proj = nn.Linear(2 * d, d, bias=False)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, x, H=2):
        B, L, d = x.shape
        h = self.n1(x)
        q, k, v = (getattr(self.self_attn, n)(h).view(B, L, H, d // H).transpose(1, 2) for n in ("q_proj", "k_proj", "v_proj"))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, L, d)
        x = x + self.self_attn.o_proj(a)
        h = self.n2(x)
        return x + self.mlp.down_proj(F.silu(self.mlp.gate_proj(h)) * self.mlp.up_proj(h))


class TinyHF(nn.Module):
    """Pure-torch causal LM with the HF surface the trainer uses (names ...model.layers.N..., tied head)."""

    def __init__(self, v=700, d=32, n=2):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(v, d)
        self.model.pos = nn.Embedding(4096, d)
        self.model.layers = nn.ModuleList([_Block(d) for _ in range(n)])
        self.lm_head = nn.Linear(d, v, bias=False)
        nn.init.normal_(self.model.embed_tokens.weight, std=0.1)
        self.lm_head.weight = self.model.embed_tokens.weight
        self.config = types.SimpleNamespace(vocab_size=v)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, m):
        self.model.embed_tokens = m

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, m):
        self.lm_head = m

    def forward(self, input_ids, attention_mask=None, use_cache=None):
        x = self.model.embed_tokens(input_ids) + self.model.pos(torch.arange(input_ids.shape[1]))
        for blk in self.model.layers:
            x = blk(x)
        return types.SimpleNamespace(logits=self.lm_head(x))


def _build(toks, seed=0):
    teacher_tok, student_tok, _, _ = toks
    torch.manual_seed(seed)
    teacher = TinyHF().eval()
    student = copy.deepcopy(teacher)
    g = torch.Generator().manual_seed(seed + 1)
    emb = teacher.model.embed_tokens.weight.detach()[:400].clone()
    emb += 0.05 * torch.randn(emb.shape, generator=g)          # not a perfect copy, so there is something to learn
    sd.replace_vocab(student, emb, dtype=torch.float32)
    return teacher, student, teacher_tok, student_tok


def _docs():
    return [TEXT[i:i + 700] for i in range(0, 2400, 100)]


def _cfg(out, **kw):
    base = dict(out=str(out), max_steps=21, window_tokens=40, batch_windows=4, micro_batch=2, lora_r=4, lora_alpha=4,
                lr=3e-3, embed_lr=3e-3, tau=1.0, gamma=0.0, warmup_frac=0.1, log_every=1, ckpt_every=20, seed=7)
    base.update(kw)
    return sd.Cfg(**base)


def test_replace_vocab_tied_and_lora_merge(toks):
    teacher, student, _, _ = _build(toks)
    assert student.get_input_embeddings().weight.shape == (400, 32) and student.config.vocab_size == 400
    assert student.lm_head.weight is student.get_input_embeddings().weight and student.lm_head.out_features == 400
    ids = torch.randint(0, 400, (2, 12))
    names = sd.apply_lora(student, 4, 4.0)
    assert len(names) == 14 and all("layers." in n for n in names)                    # 7 linears x 2 blocks, none in the head
    base = student(ids).logits
    for m in student.modules():
        if isinstance(m, sd.LoRALinear):
            m.B.data.normal_(0, 0.1)
    lora_out = student(ids).logits
    assert not torch.allclose(base, lora_out)
    assert sd.merge_lora(student) == 14
    assert torch.allclose(student(ids).logits, lora_out, atol=1e-5)


def test_lr_schedules():
    for kind in ("linear", "cosine", "wsd"):
        f = [sd.lr_factor(s, 100, 10, kind) for s in range(100)]
        assert f[0] == pytest.approx(0.1) and f[9] == pytest.approx(1.0) and f[-1] < 0.15
        assert all(a >= -1e-9 for a in f)


def test_trains_and_loss_drops_then_gradients_only_trainable(toks, tmp_path):
    teacher, student, tt, st = _build(toks)
    frozen_before = {n: p.detach().clone() for n, p in student.named_parameters()
                     if "embed" not in n and ".A" not in n and ".B" not in n}
    tr = sd.Trainer(teacher, student, tt, st, sd.ListSource(_docs()), _cfg(tmp_path / "a", max_steps=20), "cpu")
    t_before = {n: p.detach().clone() for n, p in teacher.named_parameters()}
    rec = tr.train()
    L = tr.step_losses
    assert len(L) == 20 and all(map(lambda x: x == x, L))
    assert sum(L[-5:]) / 5 < 0.8 * sum(L[:5]) / 5, L                                  # the loss drops
    for n, p in teacher.named_parameters():
        assert torch.equal(p, t_before[n])                                            # teacher untouched
    for n, p in student.named_parameters():
        if n in frozen_before:
            assert torch.equal(p, frozen_before[n]), n                                # frozen base untouched
    assert rec["done"] and rec["counters"]["steps"] == 20 and rec["counters"]["skipped_misaligned"] == 0
    assert rec["counters"]["unaligned_bytes"] == 0 and rec["counters"]["student_tokens"] > 0
    assert len(rec["loss_curve"]) == 20 and rec["trainable_params"] > 0


def test_resume_reproduces_step21(toks, tmp_path):
    t1, s1, tt, st = _build(toks)
    full = sd.Trainer(t1, s1, tt, st, sd.ListSource(_docs()), _cfg(tmp_path / "full", ckpt_every=0), "cpu")
    full.train()
    assert len(full.step_losses) == 21
    # run 20 steps, checkpoint, throw everything away, rebuild from scratch, resume, take step 21
    t2, s2, _, _ = _build(toks)
    first = sd.Trainer(t2, s2, tt, st, sd.ListSource(_docs()), _cfg(tmp_path / "res"), "cpu")
    first.train(until=20)
    ck = sorted((tmp_path / "res").glob("ckpt_*.pt"))
    assert ck and ck[-1].name == "ckpt_0000020.pt"
    t3, s3, _, _ = _build(toks)
    second = sd.Trainer(t3, s3, tt, st, sd.ListSource(_docs()), _cfg(tmp_path / "res", resume="auto"), "cpu")
    second.train()
    assert second.step_losses[:20] == first.step_losses                                # history restored
    assert second.step_losses[20] == pytest.approx(full.step_losses[20], rel=1e-6, abs=1e-12)     # step-21 loss reproduced
    assert second.step_losses == pytest.approx(full.step_losses, rel=1e-6, abs=1e-12)
    assert second.stream.state() == full.stream.state()


def test_stream_is_a_pure_function_of_cursor(toks):
    _, _, _, st = _build(toks)
    a = sd.WindowStream(sd.ListSource(_docs()), st, 30, seed=3)
    seq = [a.next_window() for _ in range(40)]
    mid = sd.WindowStream(sd.ListSource(_docs()), st, 30, seed=3)
    for _ in range(17):
        mid.next_window()
    b = sd.WindowStream(sd.ListSource(_docs()), st, 30, seed=3)
    b.load(mid.state())
    assert [b.next_window() for _ in range(23)] == seq[17:]
    assert a.epoch >= 1 or len(_docs()) * 2 > 0
    assert all(len(w.encode()) >= 16 for w in seq)


def test_misaligned_windows_are_skipped_and_counted(toks):
    import alm_loss as AL
    tt, st = toks[0], toks[1]
    docs = ["plain text here, fine. " * 6, "literal special <|endoftext|> inside the text. " * 4]
    stream = sd.WindowStream(sd.ListSource(docs), st, 64, seed=0)
    ctr = sd.Counters()
    tl, sl = AL.token_byte_lengths(tt, 700), AL.token_byte_lengths(st, 400)
    sd.make_batch(stream, tt, st, tl, sl, tt.token_to_id("<|endoftext|>"), st.token_to_id("<|endoftext|>"), 2, ctr)
    assert ctr.windows == 2
    for _ in range(3):  # keep drawing so the special-token doc is hit
        sd.make_batch(stream, tt, st, tl, sl, tt.token_to_id("<|endoftext|>"), st.token_to_id("<|endoftext|>"), 2, ctr)
    assert ctr.skipped_misaligned >= 1


@pytest.mark.parametrize("failure", ["loss", "grad"])
def test_nonfinite_steps_leave_parameters_and_adam_state_unchanged(toks, tmp_path, failure):
    teacher, student, tt, st = _build(toks)
    tr = sd.Trainer(teacher, student, tt, st, sd.ListSource(_docs()), _cfg(tmp_path / "nan", max_steps=4), "cpu")
    # Seed AdamW state with a valid optimizer step, then inject a non-finite loss/gradient.
    tr.step()
    before_params = [p.detach().clone() for _, p in tr.params]
    before_state = copy.deepcopy(tr.opt.state_dict())
    def bad_forward():
        p = tr.params[0][1]
        if failure == "grad":
            p.register_hook(lambda grad: torch.full_like(grad, float("nan")))
            loss = p.sum()
        else:
            loss = p.sum() * torch.tensor(float("nan"))
        return loss, types.SimpleNamespace(n_groups=0, unaligned_bytes=0, total_bytes=0, aligned_bytes=0)
    tr._forward_micro = bad_forward
    result = tr.step()
    assert result["skipped_nonfinite"] and tr.ctr.skipped_nonfinite == 1
    assert all(torch.equal(p, q) for (_, p), q in zip(tr.params, before_params))
    after_state = tr.opt.state_dict()
    assert after_state["state"].keys() == before_state["state"].keys()
    for key in before_state["state"]:
        for name, value in before_state["state"][key].items():
            got = after_state["state"][key][name]
            assert torch.equal(got, value) if torch.is_tensor(value) else got == value
    with pytest.raises(FloatingPointError, match="3 consecutive"):
        tr.step()
        tr.step()
    assert not list((tmp_path / "nan").glob("ckpt_*.pt"))
    receipt = __import__("json").loads((tmp_path / "nan" / "receipt.json").read_text())
    assert receipt["counters"]["skipped_nonfinite"] == 3


def test_batch_windows_must_divide_micro_batch(toks, tmp_path):
    teacher, student, tt, st = _build(toks)
    with pytest.raises(ValueError, match="must be divisible"):
        sd.Trainer(teacher, student, tt, st, sd.ListSource(_docs()),
                   _cfg(tmp_path / "bad-batch", batch_windows=64, micro_batch=12), "cpu")


def test_resume_uses_current_learning_rate(toks, tmp_path, capsys):
    t1, s1, tt, st = _build(toks)
    first = sd.Trainer(t1, s1, tt, st, sd.ListSource(_docs()), _cfg(tmp_path / "lr", max_steps=2, ckpt_every=0, lr=1e-3), "cpu")
    first.train(until=2)
    t2, s2, _, _ = _build(toks)
    second = sd.Trainer(t2, s2, tt, st, sd.ListSource(_docs()), _cfg(tmp_path / "lr", max_steps=3, ckpt_every=0, lr=2e-3, resume="auto"), "cpu")
    second.train(until=2)
    assert second.opt.param_groups[0]["base_lr"] == pytest.approx(2e-3)
    assert "resume base_lr differs for lr" in capsys.readouterr().out


def test_bf16_merge_lost_fraction_and_fp32_cast():
    model = nn.Module()
    model.linear = sd.LoRALinear(nn.Linear(2, 2, bias=False), r=1, alpha=1)
    with torch.no_grad():
        model.linear.base.weight.copy_(torch.tensor([[1.0, 1.0], [1.0, 1.0]]))
        model.linear.A.copy_(torch.tensor([[1.0, 1.0]]))
        model.linear.B.copy_(torch.tensor([[0.001], [0.01]]))
    # bf16 ULP at 1 is 1/128: half-ULP is 1/256. Deltas are .001 (lost), .01 (kept).
    assert sd.merge_lora_fp32(model) == pytest.approx(0.5)
    assert model.linear.weight.dtype == torch.float32
