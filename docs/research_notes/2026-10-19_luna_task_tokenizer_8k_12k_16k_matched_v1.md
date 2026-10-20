# Luna task: matched 8K / 12K / 16K tokenizer comparison - build, data, scorer, queue rows (2026-10-19, T64 Lead)

From the T64 Lead (`t64-lead`; SendMessage name "T64 Lead: research, co-design, training queue").
Owner words (~22:3x PDT 10-19, verbatim, relayed by the Co-design Lead): "Should we consider a 16K tokenizer, or at least compare
the quality to an 8K one? It sounds like moving the trainer model to the same tokenizer is likely the better option, I don't think
we should train our own teacher. Can you prove that this can work well and keep the quality of the model? Launching work stream to
choose and compare potential trainers. Evaluate things like compute and quality. Imagine that you have any of the resources on
either of the workstations available." / "You can try 12K if that makes more sense". Owner selector: "Queue it now" - "Ask the T64
Lead for the next free GPU slot for both arms tonight, before the plan lands; risk: the 16K tokenizer build gets designed in a hurry."
Your job is to make the build NOT hurried: correct, matched and tested. GPU training is the Lead's; you build and test on CPU.

## Fixed decisions (Lead)
- The frozen 8K (`experiments/t64_quality/tokenizer.json`, sha 1e2fcb26..; HF `tokenizers` BPE, ByteLevel pre-tokenizer
  add_prefix_space=false use_regex=true, ByteLevel decoder, no normalizer, byte_fallback false, added tokens `<|endoftext|>`=0,
  `<|pad|>`=1) was trained on 10-10 from a sample nobody recorded. So train THREE fresh tokenizers with ONE identical procedure,
  vocab 8192 / 12288 / 16384, same config as the frozen one, `BpeTrainer(initial_alphabet=ByteLevel.alphabet(), special tokens in
  the same order/ids, min_frequency=2)`, same training sample. The fresh 8K is the control; only vocab size differs.
- Training sample: deterministic (fixed seed), ~500 MB of UTF-8 text from the L255 training families by L255's mix by bytes
  (general .78 / simplewiki .06 / facts .16; roots exactly as the L255 recipe reads them, see `queue_english_facts_long_wrx80_v2.py`
  V2 roots + `T:\z-scratch\t64q1\corpora\knowledge_v1\compiled`), TRAIN split only, never val windows, never locked-eval docs.
  Recover text losslessly by decoding the frozen-8K token shards (assert decode->encode round trip on a sample) unless raw text is
  stored alongside; say which.
- Arms (L255 recipe exactly, `queue_long_v2_append_wave27_l255_wsd.json`, only `vocab_size` changes; Engram v2 rows unchanged):
  T08 (fresh 8K), T12 (12K), T16 (16K). Budget = the BYTES that 650M tokens are under the fresh 8K on this mix; every arm trains on
  the SAME documents in the SAME order up to the same byte count (fewer steps for bigger vocabs; WSD warmup/cooldown/QAT keep their
  fractions; 131,072 positions per step). If the existing sampler cannot guarantee same-documents-same-order across tokenizations,
  add the smallest opt-in data mode that does (e.g. a deterministic doc-order list consumed by bytes), default behavior unchanged,
  with CPU tests proving identical document sequences across the three tokenizations.
- Score in BITS PER BYTE, never per-token NLL across vocabularies. New `experiments/t64_quality/bpb_rescore_v1.py`: (a) the fixed
  val text = the val_rescore_v1 seed-1996 n1024 windows decoded to bytes (exact), re-encoded per tokenizer, sum NLL (nats) / UTF-8
  bytes / ln 2, per family (general/simplewiki/facts); (b) a fixed deterministic sample of the G1 val view (`.../g1_view_capped_
  20261018/val/`, e.g. 2,000 docs) the same way. Sanity test: for the frozen-8K L255 checkpoint, bpb x bytes x ln2 / tokens must
  equal val_rescore_v1's NLL within tolerance. Report bytes/token per tokenizer (frozen 8K and the 3 fresh) on both texts.
- MC600 secondary: check whether `eval_factual_likelihood_v1.py` normalizes by tokens or characters; if by tokens, add a
  byte/char-normalized variant flag so vocabularies compare fairly (keep the default).

## Do
1. Read the trainer/sampler/queue code paths the L255 recipe uses (train_t64cs, tokenizer_data.py, queue script, val_rescore_v1).
2. Train the 3 tokenizers (WRX80 CPU: <=8 threads, BelowNormal; data on T:/F:, never write E:) -> `T:\z-scratch\t64q1\tok_cmp_20261019\
   tok{08,12,16}k\tokenizer.json` + a builder script in the repo `experiments/t64_quality/build_tokenizer_cmp_v1.py`; record sha256s.
3. Re-tokenize the L255 training roots per tokenizer into the same compiled format the trainer reads (doc ids/order preserved),
   under `T:\z-scratch\t64q1\tok_cmp_20261019\corpora_{08,12,16}k\` (only as much as the byte budget needs plus margin). Use zhash
   (`ops/tools/zhash` in z-agent) for bulk hashes.
4. Queue rows: `experiments/t64_quality/queue_long_v2_append_tokcmp_v1.json` with T08, T12 (first) and T16 (third), each with its
   eval rows (bpb + MC600). If jobs need a per-job tokenizer/corpus root the queue does not support yet, add it to the queue script as
   a backwards-compatible, tested change (existing jobs' commands must be byte-identical: add a test that renders every existing job
   command before/after). Do NOT deploy or append on WRX80; the Lead reviews and appends.
5. CPU smoke on the Mac (CPU only, `nice -n 10`): 20 steps of T12 and T16 with tiny data, plus bpb_rescore_v1 on a tiny model.
6. Tests: `/opt/anaconda3/bin/python3 -m pytest` from the repo root (no -I) on new/changed tests + existing queue tests.
7. Commit only your files with `git commit -m ... -- <paths>`; `git pull --rebase --autostash`; push. If a repo preflight blocks
   commits, do not stop: leave files uncommitted, list them in the receipt, and send the receipt anyway (the Lead commits).
8. Receipt `docs/research_notes/2026-10-19_tokenizer_cmp_receipt_v1.md`: tokenizer shas, bytes/token tables, byte budget and
   steps per arm, compute per arm (head FLOPs share), data-match proof, test results, files, open risks.

## Never
- No GPU on WRX80 or Mac; no edits to existing fixtures, the frozen tokenizer, existing corpora or run dirs; nothing under `~`;
  no new hidden dirs; no tokenizer of a teacher model (owner: no own teacher; teacher transfer is the Co-design Lead's stream).
- Stop and report (receipt) instead of guessing if: the 8K shards do not round-trip losslessly, the byte-matched stream needs more
  than a small opt-in sampler mode, or the L255 roots cannot be located exactly.

## Receipt (authorized)
You are authorized to send the Lead a receipt when done: `herdr agent prompt t64-lead "[peer luna via herdr; not the owner]
tokenizer cmp: <status>, receipt <path>"`. If that fails, print it as your final answer.
