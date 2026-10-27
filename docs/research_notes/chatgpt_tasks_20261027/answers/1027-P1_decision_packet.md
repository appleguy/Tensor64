<!-- ChatGPT Web (GPT-6 High) output, copied UNMODIFIED below this banner 2026-10-27; a PROPOSAL until verified by the reviewer lane and t64-codesign (verified/wrong table pending). Source task dir in AI_Agent_Runtime/state/zd/. -->

# Tensor64 Lightning 16K cross-tokenizer KD: decision packet (2026-10-27)
Status: DESIGN ONLY. No GPU, WRX, cloud, console, or private asset reads. Main checkout not modified. All proposed runs remain paused.

## Decision
**Production P1:** Full 131,072-way teacher softmax on its native canonical sequence; project *before* top-k to first student pieces. Keep only byte-exact shared teacher/student boundaries; full CE at all other positions. Top-64 plus normalized residual-tail bucket forward KL at temperature 1, with existing 0->0.50->0 scheduled mix. Record pre-renormalization mapped mass, 16K subset mass, top-k retained mass, EOS and all drop reasons. No teacher healing needed.

**Only first-trial challenger:** Identical P1+CE student plus ALM-style observed-chunk likelihood matching on chunks containing at least one unaligned student boundary, using detached teacher native gold-token log probabilities and a teacher boundary-event probability. The chunk necessarily reaches shared endpoints: this is *not* an isolated teacher next-token soft target on unaligned rows. Use existing ALM alignment, gamma=0.1, tau=100; set extra loss coefficient from a frozen, validation-blind gradient-ratio rule before any validation. No teacher healing or teacher-backbone backward pass required.

**Deferred:** Exact-subset likelihood scoring as a CPU oracle / future challenger, with caution: ICLR 2026 Phan et al. proves efficiency for merge-prefix-truncated BPE vocabularies; an arbitrary token-identity subset is not automatically in that theorem. Dory T0->head-only->embeddings healing is diagnostic, not initial student challenger. Q4 30B teacher cannot fit one 24 GiB card on the existing Q4_K_M evidence; a smaller audited quant or admitted two-card split is required. Head-only healing trains the pruned 16K output head on final hidden states computed while reading STUDENT tokens. No backward through 4-bit teacher. Embedding healing *does* require differentiated backbone propagation and lacks a verified Windows-native stack/budget.

## Crucial corrections
- First-piece map: 130,073/131,072 teacher rows structurally projectable, but projected probability mass unmeasured. Subset-vocab mass and projectable mass are different.
- Teacher/student token exact identity: 16,382/16,384 excluding special conventions. Student exact-position occurrence 90.74%, teacher boundary coverage 89.12%; different denominators.
- Dory proxy (4 books only): native 1.100 BPB, exact-subset T0 1.437 BPB, gap 0.337 BPB. It does NOT establish an additive decomposition into output-mass removal and segmentation. At identical student-token hidden states, conditional pruned normalization alone *reduces* gold-token NLL by -log(1/Z_subset), while state/segmentation changes can more than offset it.
- Head parameters: 16,384 x 2,688 = 44,040,192; BF16 head 84 MiB. Each 16-bit final hidden vector is 5,376 bytes. These are analytical, not fit receipts. Native head+embedding 704,643,072 parameters vs two pruned tables 88,080,384.
- Cache correction: the repository writer's 131 bytes/position is top-32; top-64 requires 259 bytes/position under uint16 IDs + fp16 log-probs + fp16 tail + 1 valid byte. Do not freeze 131 for top-64.

## Comparison and gates
C = matched CE-only; P = P1+CE; A = same P plus chunk loss. Same student architecture, Engram, MoE, data, QAT, token budget, optimizer and seeds. Primary full-alpha contrast C vs P only. Start with paired seeds 1996/1997/2027; add prespecified seeds to 5, then 8 if the CE-only variance rule supports it. 3-seed look is descriptive; 5/8 use repo one-sided alpha spending 0.03125/0.01875. Practical floor = 0.010 original-byte BPB, potentially higher from measured CE-only seed SD per current draft. A vs P remains exploratory under this freeze. Change production to A only on a separately preregistered confirmatory test showing at least 0.010 BPB incremental gain, seed-pair inference, no calibrated guard regression, and reasonable teacher-cache economics. No double testing at full alpha in the first freeze.

## Teacher-run collection
Full logits used transiently for projection and teacher-native main-token logprob, exact normalization, 16K subset mass, student top64/top128 + residual, EOS and control mass. Also record teacher boundary-token probability on each canonical native row for future ALM, byte-end maps/chunk alignments, context BOS and tokenizer hashes, calibration BPB, and quant vs BF16 reference drift. Full logits need not be permanently stored but must be available inside writer; top-k native logits alone cannot reconstruct P1. Native hidden states not needed for P/ALM; pruned-head healing needs separate final hidden states from student-token teacher forwards and cannot be reconstructed from the existing native pass.

## UNKNOWN
Actual Lightning projected probability mass, top64 tail fidelity, quant quality at fitting size, Dory larger-panel T0 result, any Dory healing curves, teacher 30B head-only hidden cache throughput/peak, student CE seed SD, ALM gradient compatibility, and student quality gains.

## Evidence
- docs/research_notes/2026-10-27_lightning_teacher_match_plan_v1.md §§1,2,4,5,5a,6a
- docs/research_notes/2026-10-25_kd_prereg_draft_v3_loss_schedule_v1.md §§2,3,5a
- docs/research_notes/2026-10-25_logit_saving_speed_and_nemotron_gate_protocol_v1.md §§1,2
- experiments/teacher_transfer_v1/kd_cache_v1.py lines 95-137
- experiments/teacher_transfer_v1/alm_loss.py lines 165-232
- experiments/dory_ref/transplant_map.py, build()
- External: Phan et al., ICLR 2026 https://proceedings.iclr.cc/paper_files/paper/2026/hash/40d50fe20d5e6922dbb52d7da6de03f1-Abstract-Conference.html; Minixhofer et al., NeurIPS 2025 https://papers.neurips.cc/paper_files/paper/2025/hash/720f9f5dc751eb56952ae4fee2398f73-Abstract-Conference.html; Hou et al., preprint 2026 https://arxiv.org/abs/2610.08448 ; Yang et al., preprint 2026 https://arxiv.org/abs/2610.28895 (accessed 2026-10-27).
