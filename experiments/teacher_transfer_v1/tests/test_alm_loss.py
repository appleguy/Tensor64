import math

import numpy as np
import pytest
import torch

import alm_loss as al
from conftest import TEXT
from tt_common import token_bytes

BOS = "<|endoftext|>"


def _seq(tok, text):
    ids = [tok.token_to_id(BOS)] + tok.encode(text, add_special_tokens=False).ids
    return ids


def _lens(tok, ids):
    tl = al.token_byte_lengths(tok)
    return tl[np.array(ids)]


def _collate(a, tt, ts):
    return al.collate_alignments([a], tt, ts)


def test_hand_built_alignment_known_boundaries():
    # text "abcde": teacher [ab][cd][e], student [a][bcd][e]
    a = al.align_sequences(np.array([0, 2, 2, 1]), np.array([0, 1, 3, 1]))
    assert a.t_chunk.tolist() == [-1, 0, 0, 1]
    assert a.s_chunk.tolist() == [-1, 0, 0, 1]
    assert a.t_last.tolist() == [2, 3] and a.s_last.tolist() == [2, 3]
    assert a.chunk_bytes.tolist() == [4, 1] and a.total_bytes == 5
    # a single shared boundary only at the end -> one chunk covering everything
    b = al.align_sequences(np.array([0, 2, 3]), np.array([0, 1, 4]))
    assert b.n_chunks == 1 and b.chunk_bytes.tolist() == [5]
    with pytest.raises(al.AlignmentError):
        al.align_sequences(np.array([0, 2, 2]), np.array([0, 1, 4]))


def test_byte_coverage_exact_on_real_tokenizers(toks):
    teacher, student, _, _ = toks
    tl_t, tl_s = al.token_byte_lengths(teacher), al.token_byte_lengths(student)
    for text in [TEXT[:300], TEXT[800:1500], "Wörld ünïcode ✓ naïve café 日本語", "a", "12345 and more!? (ok)"]:
        it, is_ = _seq(teacher, text), _seq(student, text)
        a = al.align_sequences(tl_t[it], tl_s[is_])
        nbytes = len(text.encode())
        assert a.total_bytes == nbytes and int(a.chunk_bytes.sum()) == nbytes          # every byte in exactly one chunk
        for chunk, lens in ((a.t_chunk, tl_t[it]), (a.s_chunk, tl_s[is_])):
            assert chunk[0] == -1 and (chunk[1:] >= 0).all() and (chunk[1:] < a.n_chunks).all()
            assert (np.diff(chunk[1:]) >= 0).all()                                      # contiguous, in order
            per_chunk = np.bincount(chunk[1:], weights=lens[1:], minlength=a.n_chunks)
            assert per_chunk.astype(int).tolist() == a.chunk_bytes.tolist()             # same bytes on both sides
        assert (a.chunk_bytes > 0).all()
        # last-token index belongs to its chunk
        assert (a.t_chunk[a.t_last] == np.arange(a.n_chunks)).all()
        assert (a.s_chunk[a.s_last] == np.arange(a.n_chunks)).all()


def test_boundary_mask_and_token_stats(toks):
    teacher, _, _, _ = toks
    V = teacher.get_vocab_size()
    m = al.boundary_mask(teacher, V)
    for i in range(V):
        s = teacher.id_to_token(i)
        b = None if i in al._special_ids(teacher) else token_bytes(s)
        want = True if b is None else (len(b) > 0 and b[0] in (0x20, 0x0A, 0x09))
        assert bool(m[i]) == want
    assert m[teacher.token_to_id(BOS)] and m.sum() > 5
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 11, V, generator=g)
    ids = torch.randint(0, V, (2, 11), generator=g)
    main, sp = al.token_stats(logits, ids, m, pos_chunk=4)
    lp = torch.log_softmax(logits, -1)
    for t in range(1, 11):
        assert torch.allclose(main[:, t], lp[torch.arange(2), t - 1, ids[:, t]], atol=1e-5)
    assert (main[:, 0] == 0).all()
    want = torch.log(torch.softmax(logits, -1)[..., m].sum(-1))
    assert torch.allclose(sp, want, atol=1e-5) and (sp <= 0).all()


def _manual_binary_kl(lt, ls, tau):
    a, b = math.exp(lt / tau), math.exp(ls / tau)
    return a * math.log(a / b) + (1 - a) * math.log((1 - a) / (1 - b))


def test_hand_built_loss_matches_formula():
    tau = 100.0
    a = al.align_sequences(np.array([0, 2, 2, 1]), np.array([0, 1, 3, 1]))
    c = _collate(a, 4, 4)
    t_main = torch.tensor([[0.0, -1.0, -2.0, -0.5]])
    s_main = torch.tensor([[0.0, -0.5, -3.5, -0.25]], requires_grad=True)
    sp0 = torch.full((1, 4), -0.1)
    # no debias, gamma 0: chunk0 = t(-3.0) vs s(-4.0); chunk1 = t(-0.5) vs s(-0.25)
    loss, st = al.alm_loss(t_main, sp0, s_main, sp0, c, tau=tau, gamma=0.0, debias=False)
    want = (_manual_binary_kl(-3.0, -4.0, tau) + _manual_binary_kl(-0.5, -0.25, tau)) / 2
    assert loss.item() == pytest.approx(want, rel=1e-3, abs=1e-9) and st.n_groups == 2 and st.unaligned_bytes == 0
    # debias adds the boundary log-prob of the position after each chunk to each side
    t_sp = torch.tensor([[-9.0, -9.0, -0.7, -0.2]])
    s_sp = torch.tensor([[-9.0, -9.0, -0.4, -0.6]])
    loss2, _ = al.alm_loss(t_main, t_sp, s_main, s_sp, c, tau=tau, gamma=0.0, debias=True)
    want2 = (_manual_binary_kl(-3.7, -4.4, tau) + _manual_binary_kl(-0.7, -0.85, tau)) / 2
    assert loss2.item() == pytest.approx(want2, rel=1e-3, abs=1e-9)
    # binary_ce differs from binary_kl by exactly the teacher-only entropy term (same gradient)
    ce, _ = al.alm_loss(t_main, t_sp, s_main, s_sp, c, tau=tau, gamma=0.0, debias=True, diff="binary_ce")
    g_kl = torch.autograd.grad(loss2, s_main, retain_graph=True)[0]
    g_ce = torch.autograd.grad(ce, s_main)[0]
    assert torch.allclose(g_kl, g_ce, atol=1e-9)


def test_realistic_tau_gamma_debiased_merged_group_matches_formula():
    # Same two-tokenizer alignment, with non-identical logits. The first chunk's
    # boundary mass is below gamma; the second closes one merged group.
    tau, gamma = 100.0, 0.1
    a = al.align_sequences(np.array([0, 2, 2, 1]), np.array([0, 1, 3, 1]))
    c = _collate(a, 4, 4)
    t_main = torch.tensor([[0.0, -1.0, -2.0, -0.5]])
    s_main = torch.tensor([[0.0, -0.5, -3.5, -0.25]])
    t_sp = torch.tensor([[-9.0, -9.0, math.log(0.05), math.log(0.9)]])
    s_sp = torch.tensor([[-9.0, -9.0, math.log(0.4), math.log(0.6)]])
    loss, stats = al.alm_loss(t_main, t_sp, s_main, s_sp, c, tau=tau, gamma=gamma, debias=True)
    want = _manual_binary_kl(-3.5 + math.log(0.9), -4.25 + math.log(0.6), tau)
    assert stats.n_groups == 1 and stats.aligned_bytes == 5 and stats.unaligned_bytes == 0
    assert loss.item() == pytest.approx(want, rel=1e-3, abs=1e-9)


def test_gradient_flows_only_into_student():
    a = al.align_sequences(np.array([0, 2, 2, 1]), np.array([0, 1, 3, 1]))
    c = _collate(a, 4, 4)
    t_main = torch.tensor([[0.0, -1.0, -2.0, -0.5]], requires_grad=True)
    t_sp = torch.full((1, 4), -0.5, requires_grad=True)
    s_main = torch.tensor([[0.0, -0.5, -3.5, -0.25]], requires_grad=True)
    s_sp = torch.full((1, 4), -0.5, requires_grad=True)
    loss, _ = al.alm_loss(t_main, t_sp, s_main, s_sp, c, tau=1.0, gamma=0.0)
    loss.backward()
    assert t_main.grad is None and t_sp.grad is None
    assert s_main.grad is not None and s_main.grad[0, 1:].abs().sum() > 0 and s_sp.grad.abs().sum() > 0
    assert s_main.grad[0, 0] == 0


def test_identical_tokenizers_reduce_to_per_token_case(toks):
    teacher, _, _, _ = toks
    V = teacher.get_vocab_size()
    text = TEXT[:400]
    ids = torch.tensor([_seq(teacher, text)])
    tl = al.token_byte_lengths(teacher)
    a = al.align_sequences(tl[ids[0].numpy()], tl[ids[0].numpy()])
    assert a.n_chunks == ids.shape[1] - 1                               # one chunk per token
    assert (a.t_chunk[1:] == np.arange(a.n_chunks)).all() and (a.t_chunk == a.s_chunk).all()
    c = al.collate_alignments([a], ids.shape[1], ids.shape[1])
    g = torch.Generator().manual_seed(3)
    tlog = torch.randn(1, ids.shape[1], V, generator=g)
    slog = (tlog + 0.3 * torch.randn(1, ids.shape[1], V, generator=g)).requires_grad_(True)
    m = al.boundary_mask(teacher, V)
    tm, ts = al.token_stats(tlog, ids, m)
    sm, ss = al.token_stats(slog, ids, m)
    tau = 1.0
    loss, st = al.alm_loss(tm, ts, sm, ss, c, tau=tau, gamma=0.0, debias=False)
    # paper's same-tokenizer case: binarised KL on each token's probability, mean over tokens
    want = np.mean([_manual_binary_kl(tm[0, t].item(), sm[0, t].item(), tau) for t in range(1, ids.shape[1])])
    assert loss.item() == pytest.approx(want, rel=1e-4) and st.n_groups == ids.shape[1] - 1
    # same model on both sides: zero loss and zero gradient
    s2 = tlog.clone().requires_grad_(True)
    sm2, ss2 = al.token_stats(s2, ids, m)
    loss0, _ = al.alm_loss(tm, ts, sm2, ss2, c, tau=100.0, gamma=0.1, debias=True)
    loss0.backward()
    assert abs(loss0.item()) < 1e-9 and s2.grad.abs().max() < 1e-6


def test_gamma_merging_and_unaligned_trailing():
    # 4 single-byte chunks (identical 1-byte tokens): teacher boundary prob high only after chunk 1
    a = al.align_sequences(np.array([0, 1, 1, 1, 1]), np.array([0, 1, 1, 1, 1]))
    c = _collate(a, 5, 5)
    t_main = torch.tensor([[0.0, -1.0, -1.0, -1.0, -1.0]])
    s_main = torch.tensor([[0.0, -2.0, -2.0, -2.0, -2.0]])
    t_sp = torch.log(torch.tensor([[1.0, 0.05, 0.9, 0.05, 0.05]])).clamp(max=0)  # position p = after token p
    s_sp = torch.full((1, 5), -0.1)
    loss, st = al.alm_loss(t_main, t_sp, s_main, s_sp, c, tau=1.0, gamma=0.1, debias=False)
    # chunks end at positions 1..4: boundary probs .05, .9, .05, .05 -> groups: {0,1} closed; {2,3} never closes -> dropped
    assert st.n_groups == 1 and st.aligned_bytes == 2 and st.unaligned_bytes == 2 and st.total_bytes == 4
    want = _manual_binary_kl(-2.0, -4.0, 1.0)
    assert loss.item() == pytest.approx(want, rel=1e-3)


def test_batch_padding_does_not_change_loss():
    a1 = al.align_sequences(np.array([0, 2, 2, 1]), np.array([0, 1, 3, 1]))
    a2 = al.align_sequences(np.array([0, 1, 1]), np.array([0, 1, 1]))
    c = al.collate_alignments([a1, a2], 6, 6)
    t = torch.zeros(2, 6)
    t[0, :4] = torch.tensor([0, -1.0, -2.0, -0.5])
    t[1, :3] = torch.tensor([0, -0.3, -0.4])
    s = t.clone() - 0.2
    s[0, 0] = s[1, 0] = 0
    sp = torch.full((2, 6), -0.3)
    both, st = al.alm_loss(t, sp, s, sp, c, tau=10.0, gamma=0.0)
    one, _ = al.alm_loss(t[:1], sp[:1], s[:1], sp[:1], al.collate_alignments([a1], 6, 6), tau=10.0, gamma=0.0)
    two, _ = al.alm_loss(t[1:], sp[1:], s[1:], sp[1:], al.collate_alignments([a2], 6, 6), tau=10.0, gamma=0.0)
    assert st.n_groups == 4
    assert both.item() == pytest.approx((one.item() * 2 + two.item() * 2) / 4, rel=1e-6)
