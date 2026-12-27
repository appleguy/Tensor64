#!/usr/bin/env python3
"""Everyday-98 and reworded-219 answers from a public Hugging Face causal model.

Writes {q98,q98-null,reword,reword-null}.json in the float-scorer layout {nll, text} that
quality/wed-compare-20261223/q98_report.py --wed and quality/reword-20261222/report.py read.
Prompts are those of wed_rows.py and reword-20261222/build.py, tokenized by the model's own
tokenizer. nll is the summed loss of the tokens of ' <choice>' after the prompt (the reports
divide by characters); free answers are 10 greedy tokens.

--check TOKENIZER_JSON ROWS_DIR REWORD_ROWS_DIR verifies the prompts against our N1 token rows.
--chat sends each prompt as the user turn of the model's chat template (instruct models), thinking off.

--long PROMPTS_TSV is a separate mode that leaves the panel above untouched: each row (suite, id, form, prompt) is
one conversation, greedy through generate(), no newline cut, stopped by the model's own stop ids or a budget of
min(--max-new, context - prompt). --long-modes: think and nothink are the native chat template with
enable_thinking True and False, raw is the 'Question: ...\nAnswer:' wrapper, chatml is a plain ChatML turn for
cards that document one and ship no template; plain is the prompt text alone, without BOS. Writes long.json with the rendered
prefix, whether it left a think block open, every raw id and whether the reply stopped or was truncated. It
scores nothing.
"""
import argparse
import json
from pathlib import Path

GEN_TOKENS = 10
SHOTS = [('What do you use to open a lock?', 'key'), ('What do you sit on at a desk?', 'chair')]
OLD = [('What color is the sky on a clear day?', 'blue'), ('What do cows drink?', 'water')]
shot = lambda ex: ''.join(f'Question: {q}\nAnswer: {a}\n' for q, a in ex)


def q98_suite(path):
    """(98 x 5 forms x 4 choices, 98 x 4 no-question) as (prompt, choice) pairs, and 98 x 5 prompts."""
    rows, null, gen = [], [], []
    for line in path.read_text().splitlines():
        q, stem, answer, others = line.split('\t')
        choices = [answer] + others.split('|')
        plain = f'Question: {q}\nAnswer:'
        for p in (plain, shot(SHOTS[:1]) + plain, shot(SHOTS) + plain, shot(OLD) + plain, stem):
            rows += [(p, c) for c in choices]
            gen.append(p)
        null += [('Question:\nAnswer:', c) for c in choices]
    return rows, null, gen


def reword_suite(path):
    """(219 x 3 wordings x 4 choices, 219 x 4 no-question) pairs, and 219 x 3 prompts."""
    lines = path.read_text().splitlines()
    head = lines[0].split()
    rows, null, gen = [], [], []
    for line in lines[1:]:
        f = dict(zip(head, line.split('\t')))
        choices = [f['answer']] + f['wrong'].split('|')
        for key in ('taught', 'reworded', 'held'):
            p = f'Question: {f[key]}\nAnswer:'
            rows += [(p, c) for c in choices]
            gen.append(p)
        null += [('Question:\nAnswer:', c) for c in choices]
    return rows, null, gen


SUITES = {'q98': q98_suite, 'reword': reword_suite}


def check(tokenizer, rows_dir, reword_rows, items, facts):
    """Every prompt and choice, encoded with our tokenizer, must reproduce the N1 rows."""
    import numpy as np
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(tokenizer))
    ids = lambda s: tk.encode(s).ids
    for suite, source, folder in (('q98', items, rows_dir), ('reword', facts, reword_rows)):
        rows, null, gen = SUITES[suite](source)
        for name, pairs in (('every', rows), ('every-null', null)):
            saved = np.load(folder / f'{name}.npy')
            assert len(saved) == len(pairs), (suite, name, len(saved), len(pairs))
            for r, (p, c) in zip(saved, pairs):
                n, full = len(ids(p)), ids(p + ' ' + c)
                w = len(full) - 1
                assert list(r[0, :w]) + [r[1, w - 1]] == full and r[4].sum() == w - n + 1, (suite, name, p, c)
        saved = [[int(t) for t in line.split()[2:]] for line in (folder / 'genevery.txt').read_text().splitlines()]
        assert saved == [ids(p) for p in gen], (suite, 'genevery')
        print(f'{suite}: {len(rows)} choice rows, {len(null)} no-question rows, {len(gen)} free prompts match')


def _per_pass(weights):
    """Replacement forward for a LoRALinear: pass index ai=None is the first pass."""
    from torch.nn import functional as F
    return lambda x, ai: F.linear(x, weights[0 if ai is None or ai + 1 >= len(weights) else ai + 1])


def calibration_ids(path, tk, bos, docs, tokens, chars=1200):
    """The first `docs` documents of a {id, text} JSONL with at least `chars` characters, each cut to
    `tokens` ids (BOS included), so every position is real. The same documents for every model."""
    ids, names = [], []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            if len(d['text']) < chars:
                continue
            row = (bos + tk(d['text'], add_special_tokens=False).input_ids)[:tokens]
            assert len(row) == tokens, ('calibration document too short', d['id'], len(row))
            ids.append(row)
            names.append(d['id'])
            if len(ids) == docs:
                return ids, names
    raise ValueError(f'only {len(ids)} calibration documents in {path}')


def second_moments(model, linears, ids, batch=16, experts=None):
    """E[x x^T] of each linear's input over the calibration tokens, and the row count behind it."""
    import torch
    H, rows, hooks = {}, {}, []

    def hook(name):
        def f(module, args):
            x = args[0].detach().reshape(-1, args[0].shape[-1]).double()
            H[name] = H.get(name, 0) + x.T @ x
            rows[name] = rows.get(name, 0) + len(x)
        return f

    def expert_hook(name):
        # Stacked Mixtral experts: each expert sees only the tokens routed to it. Unrouted experts get no entry.
        def f(module, args):
            state, index = args[0].detach().reshape(-1, args[0].shape[-1]), args[1]
            for e in range(module.num_experts):
                x = state[(index == e).any(-1)]
                if not len(x):
                    continue
                gate, up = torch.nn.functional.linear(x, module.gate_up_proj[e]).chunk(2, dim=-1)
                for key, v in ((f'{name}.{e}.gate_up', x), (f'{name}.{e}.down', module.act_fn(gate) * up)):
                    v = v.double()
                    H[key] = H.get(key, 0) + v.T @ v
                    rows[key] = rows.get(key, 0) + len(v)
        return f
    for name, module in linears.items():
        hooks.append(module.register_forward_pre_hook(hook(name)))
    for name, module in (experts or {}).items():
        hooks.append(module.register_forward_pre_hook(expert_hook(name)))
    device = next(model.parameters()).device
    with torch.inference_mode():
        for a in range(0, len(ids), batch):
            model(input_ids=torch.tensor(ids[a:a + batch], device=device), use_cache=False)
    for h in hooks:
        h.remove()
    assert set(linears) <= set(H), ('calibration never reached', sorted(set(linears) - set(H)))
    return {n: (H[n] / rows[n]).cpu().numpy() for n in H}, rows


def gptq(w, H):
    """The console's own tile-respecting GPTQ (pkg-launch/console_pack/w4.py), dequantized."""
    import sys
    import numpy as np
    import torch
    for path in (Path(__file__).resolve().parents[2], Path(__file__).resolve().parents[2] / 'trainer_longrun_qk/pkg-launch/console_pack'):
        sys.path.append(str(path))
    import w4
    a = w.detach().cpu().numpy().astype(np.float32)
    padded = np.zeros(((len(a) + 7) // 8 * 8, a.shape[1]), np.float32)
    padded[:len(a)] = a
    q = w4.quantize_w4_gptq(padded, H, h=np.diag(H).copy(), scale_policy='act', damp=.01, blend=1)
    return torch.from_numpy(q.dequant()[:len(a)].copy()).to(w.device), q.exponent


def w4_weights(model, tied, calib=None):
    """Weight-only proxy, in memory: N1's W4 grid on the large matrices, W8 or W4 on the tied table,
    activations and small matrices (gates, norms, filters) left in FP32. Recursive LoRA layers (cRia)
    get each pass's matrix folded (base + B A) and quantized separately; both factors of a factorized
    table take the tied width."""
    import sys
    import torch
    sys.path.append(str(Path(__file__).resolve().parents[2] / 'trainer_core' / 'l1'))
    import qat
    embed, out = model.get_input_embeddings(), model.get_output_embeddings()
    factor = out is None and hasattr(embed, 'A') and hasattr(embed, 'B')
    table = embed.A.weight if factor else out.weight
    assert factor or embed.weight is table, 'the proxy expects a tied table'
    # Stacked expert weights (Mixtral in transformers 5) are not nn.Linear and are rounded expert by expert below.
    # Refuse any other large stacked weight rather than leave it in FP32.
    experts = {n: m for n, m in model.named_modules() if type(m).__name__ == 'MixtralExperts'}
    handled = {f'{n}.{k}' for n in experts for k in ('gate_up_proj', 'down_proj')}
    stacked = [n for n, p in model.named_parameters() if p.ndim >= 3 and p.numel() >= 1 << 22 and n not in handled]
    assert tied == 'fp32' or not stacked, ('W4 proxy would leave stacked weights unrounded', stacked[:4], len(stacked))
    done, kept = {}, []
    same = lambda w: w                                  # 'fp32' is the control: folding and hooks, no rounding
    w4 = same if tied == 'fp32' else (lambda w: qat.fake_w4(w, allowed=None))
    w8 = same if tied == 'fp32' else qat.fake_w8
    all8 = tied == 'all-w8'                             # higher-precision reference: body and table in 8 bits
    if all8:
        w4, tied = w8, 'w8'
    H = None
    if calib:
        assert tied != 'fp32' and not all8 and not any(hasattr(m, 'lora_delta') for m in model.modules())
        linears = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and m.weight is not table
                   and m.weight.shape[0] >= 32 and m.weight.shape[1] >= 64}
        H, rows = second_moments(model, linears, calib, experts=experts)
    exponent = lambda w: qat.choose_exponent(qat.tile_scales(w), None)
    with torch.no_grad():
        folded = []
        for name, module in model.named_modules():
            if hasattr(module, 'lora_delta'):
                base = module.base.weight
                passes = [base.clone()] + [base + module.B[i] @ module.A[i] * module.scale for i in range(module.n)]
                exps = [exponent(w) for w in passes]
                done[name + '.base'] = max(exps)
                module.forward = _per_pass([w4(w) for w in passes])
                folded.append(name)
            if not isinstance(module, torch.nn.Linear) or module.weight is table or name.removesuffix('.base') in folded:
                continue
            w = module.weight
            if w.shape[0] < 32 or w.shape[1] < 64:
                kept.append(name)
                continue
            if H is None:
                done[name] = exponent(w)
                w.copy_(w4(w))
            else:
                value, done[name] = gptq(w, H[name])     # raises outside the console's exponents (0, 1)
                w.copy_(value)
        parameters = sum(model.get_submodule(n).weight.numel() for n in done)
        unrouted, expert_matrices, expert_parameters = [], 0, 0
        for name, module in experts.items():
            half = module.gate_up_proj.shape[1] // 2
            for e in range(module.num_experts):
                # gate and up are separate matrices in the checkpoint, so each gets its own exponent
                for part, w, key in (('gate', module.gate_up_proj[e, :half], 'gate_up'),
                                     ('up', module.gate_up_proj[e, half:], 'gate_up'),
                                     ('down', module.down_proj[e], 'down')):
                    label, key = f'{name}.{e}.{part}', f'{name}.{e}.{key}'
                    if H is not None and key in H:
                        value, done[label] = gptq(w, H[key])
                    else:                       # never routed in calibration: same W4 grid, plain rounding
                        if H is not None:
                            unrouted.append(label)
                        done[label] = exponent(w)
                        value = w4(w)
                    w.copy_(value)
                    expert_matrices += 1
                    expert_parameters += w.numel()
        info = dict(tied=tied, w4_matrices=len(done), w4_parameters=parameters + expert_parameters,
                    fp32_linears=kept, max_exponent=max(done.values()), over_exponent_1=[n for n, e in done.items() if e > 1])
        if all8:
            info['body_bits'] = 8
        if experts:
            routed = [v for k, v in (rows if H is not None else {}).items() if k.endswith('.down')]
            info.update(expert_matrices=expert_matrices, expert_parameters=expert_parameters, router_gate='fp32',
                        expert_calibration_rows=[min(routed), max(routed)] if routed else None,
                        expert_matrices_without_gptq=unrouted)
        if H is not None:
            info.update(rounding='gptq act damp 0.01 blend 1', calibration_rows=[min(rows[n] for n in linears), max(rows[n] for n in linears)])
        if factor:
            b = embed.B
            if tied != 'w4':
                b.copy_(w8(b))
            else:
                padded = torch.nn.functional.pad(b, (0, 0, 0, -b.shape[0] % 8))
                info['factor_B_exponent'] = exponent(padded)
                b.copy_(w4(padded)[:b.shape[0]])
            info.update(factorized_table=list(table.shape), factor_B=tied)
        if folded:
            info['folded_lora_layers'] = len(folded)
        if tied == 'w4':
            info['tied_exponent'] = exponent(table)
        table.copy_(w4(table) if tied == 'w4' else w8(table))
    print('weight proxy', info, flush=True)
    return info


def long_replies(args, model, tk, bos, stops, info):
    """One conversation per prompt and mode, no newline cut, ids kept exactly as generated."""
    import torch
    context = model.config.max_position_embeddings
    stop_ids = sorted(stops)
    pad = tk.pad_token_id if tk.pad_token_id is not None else stop_ids[0]
    lines = args.long.read_text().splitlines()
    head = lines[0].split('\t')
    prompts = [dict(zip(head, line.split('\t'))) for line in lines[1:]]
    records = []
    sampling = {k: v for k, v in (('temperature', args.temperature), ('top_p', args.top_p), ('top_k', args.top_k))
                if v is not None}
    for mode in args.long_modes.split(','):
        assert mode in ('think', 'nothink', 'raw', 'chatml', 'plain'), mode
        for row in prompts:
            kwargs = {} if mode in ('raw', 'chatml', 'plain') else dict(enable_thinking=mode == 'think')
            if mode == 'plain':       # the prompt alone: no template, no BOS
                prefix = row['prompt']
                ids = tk(prefix, add_special_tokens=False).input_ids
            elif mode == 'raw':
                prefix = f"Question: {row['prompt']}\nAnswer:"
                ids = bos + tk(prefix, add_special_tokens=False).input_ids
            elif mode == 'chatml':
                prefix = f"<|im_start|>user\n{row['prompt']}<|im_end|>\n<|im_start|>assistant\n"
                ids = tk(prefix, add_special_tokens=False).input_ids
            else:
                prefix = tk.apply_chat_template([{'role': 'user', 'content': row['prompt']}], tokenize=False,
                                                add_generation_prompt=True, **kwargs)
                ids = tk(prefix, add_special_tokens=False).input_ids
            budget = min(args.max_new, context - len(ids))
            x = torch.tensor([ids], device=args.device)
            # greedy without penalties, or the publisher's generation_config sampling with one seed per prompt and mode
            decoding = dict(do_sample=True, **sampling) if args.sample else dict(do_sample=False, repetition_penalty=args.repetition_penalty or 1.0,
                                                                     no_repeat_ngram_size=0)
            if args.sample:
                torch.manual_seed(args.seed)
            if 'generate' in type(model).__dict__:   # a publisher's own generate(), e.g. PyraLM: it rejects beam and penalty arguments
                decoding = dict(do_sample=args.sample, use_cache=True, **(sampling if args.sample else {}))
            else:
                decoding['num_beams'] = 1
            with torch.inference_mode():
                out = model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=budget, **decoding,
                                     eos_token_id=stop_ids, pad_token_id=pad,
                                     **(dict(stop_strings=args.stop_string, tokenizer=tk) if args.stop_string else {}))
            new = out[0, len(ids):].tolist()
            stopped, text = bool(new) and new[-1] in stops, tk.decode(new, skip_special_tokens=False)
            string = next((t for t in args.stop_string if t in text), None)     # a turn end spelled in several tokens
            records.append(dict(row, mode=mode, template_kwargs=kwargs, prefix=prefix, prompt_ids=ids,
                                think_open=prefix.rfind('<think>') > prefix.rfind('</think>'), budget=budget, ids=new,
                                text=text, stop_string=string, end='stop' if stopped or string else 'truncated',
                                terminal_id=new[-1] if stopped else None))
        print(mode, len(prompts), 'replies', flush=True)
    info.update(mode='long', modes=args.long_modes, decoding=f'publisher sampling {sampling or "(generation_config)"}, seed {args.seed}' if args.sample else 'greedy, no penalties', stop_strings=args.stop_string, max_new=args.max_new, context=context, prompts=len(prompts),
                replies=len(records), truncated=sum(r['end'] == 'truncated' for r in records),
                new_tokens_max=max(len(r['ids']) for r in records),
                new_tokens_mean=sum(len(r['ids']) for r in records) / len(records),
                generation_config=model.generation_config.to_dict(), dtype=str(next(model.parameters()).dtype))
    (args.out / 'long.json').write_text(json.dumps(records) + '\n')
    (args.out / 'info.json').write_text(json.dumps(info, indent=1, default=str) + '\n')
    print('long', {k: info[k] for k in ('replies', 'truncated', 'new_tokens_mean', 'new_tokens_max')}, flush=True)


def score(args):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    if args.trust_code:     # as smlm-bpb-20261219/hf_score.py: Pebble's classes skip post_init()
        from transformers import PreTrainedModel
        mark = PreTrainedModel.mark_tied_weights_as_initialized

        def shim(self, *a, **k):
            if not hasattr(self, 'all_tied_weights_keys'):
                self.all_tied_weights_keys = {}
            return mark(self, *a, **k)
        PreTrainedModel.mark_tied_weights_as_initialized = shim
        finalize = PreTrainedModel._finalize_model_loading

        def finalize_compat(model, load_config, loading_info):
            tie = model.tie_weights

            def tie_compat(*a, **k):
                try:
                    return tie(*a, **k)
                except TypeError:
                    return tie()
            model.tie_weights = tie_compat
            try:
                return finalize(model, load_config, loading_info)
            finally:
                model.tie_weights = tie
        PreTrainedModel._finalize_model_loading = staticmethod(finalize_compat)
    code = dict(revision=args.revision, trust_remote_code=args.trust_code)
    tk = AutoTokenizer.from_pretrained(args.model, **code)
    config = AutoConfig.from_pretrained(args.model, **code)
    if isinstance(getattr(config, 'mamba2', None), dict):
        config.mamba2['use_mem_eff_path'] = False      # Pebble: as in the earlier doc128 scoring on flux
    for kv in args.set:      # architecture settings a model exposes in its config, e.g. loop depth
        key, value = kv.split('=', 1)
        assert hasattr(config, key), key
        setattr(config, key, json.loads(value))
    if getattr(config, 'use_fla', False):
        config.use_fla = False      # GPT-X3: plain PyTorch path, so padded and unpadded rows use one backend
    model, loading = AutoModelForCausalLM.from_pretrained(args.model, config=config, dtype=torch.float32,
                                                          output_loading_info=True, **code)
    bad = {k: sorted(loading[k]) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys') if loading.get(k)}
    try:
        tied = model.get_input_embeddings().weight is model.get_output_embeddings().weight
    except (AttributeError, NotImplementedError):      # Pebble and cRia define neither accessor
        tied = model.wte.weight is model.lm_head.weight if hasattr(model, 'wte') else None
    print('load', args.model, 'problems', bad, 'embeddings tied', tied, flush=True)
    assert not bad.get('mismatched_keys') and not bad.get('missing_keys'), bad      # nothing left at random values
    model.to(args.device).eval()
    # Keep a leading BOS where the tokenizer adds one; never a trailing EOS or separator.
    with_special, bare = tk('x').input_ids, tk('x', add_special_tokens=False).input_ids
    bos = with_special[:with_special.index(bare[0])]
    calib, names = calibration_ids(args.w4_calib, tk, bos, 128, 128) if args.w4_calib else (None, None)
    quant = w4_weights(model, args.w4_body, calib) if args.w4_body else None
    if calib:
        quant['calibration'] = dict(file=args.w4_calib.name, docs=len(names), tokens_per_doc=128, doc_ids=names)

    def encode(prompt, tail=''):
        if not args.chat:
            return bos + tk(prompt + tail, add_special_tokens=False).input_ids
        text = tk.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True,
                                      enable_thinking=False)          # Qwen3: non-thinking; others ignore it
        return tk(text + tail.lstrip(' '), add_special_tokens=False).input_ids

    pad_check = []

    @torch.inference_mode()
    def losses(pairs):
        made, merged = [], []
        for p, c in pairs:
            head, full = encode(p), encode(p, ' ' + c)
            start = len(head)
            if full[:start] != head:      # a token spans the boundary: score from the first token that differs
                start = next((i for i, (a, b) in enumerate(zip(head, full)) if a != b), min(len(head), len(full)) - 1)
                merged.append(len(made))
            assert 0 < start < len(full), (p, c)
            made.append((full, start))
        out = []
        alone = []
        for a in range(0, len(made), args.batch):
            part = made[a:a + args.batch]
            width = max(len(f) for f, _ in part)
            x = torch.zeros(len(part), width, dtype=torch.long)
            mask = torch.zeros_like(x)
            for i, (f, _) in enumerate(part):          # right padding: the causal model never sees it
                x[i, :len(f)], mask[i, :len(f)] = torch.tensor(f), 1
            logits = model(input_ids=x.to(args.device), attention_mask=mask.to(args.device), use_cache=False).logits
            logp = logits.float().log_softmax(-1).cpu()
            out += [-sum(logp[i, j - 1, f[j]].item() for j in range(start, len(f))) for i, (f, start) in enumerate(part)]
            if a == 0:      # first batch: the same rows one at a time, unpadded
                for f, start in part[:8]:
                    one = model(input_ids=torch.tensor([f], device=args.device), use_cache=False).logits.float().log_softmax(-1).cpu()
                    alone.append(-sum(one[0, j - 1, f[j]].item() for j in range(start, len(f))))
        pad_check.append(max(abs(x - y) for x, y in zip(alone, out)))
        return out, merged

    # Plain greedy, the same loop for every model (some custom classes have no generate()); no penalties.
    declared = getattr(getattr(model, 'generation_config', None), 'eos_token_id', None)
    if declared is None:
        declared = model.config.eos_token_id if hasattr(model.config, 'eos_token_id') else None
    stops = {t for t in (declared if isinstance(declared, list) else [declared]) + [tk.eos_token_id] if t is not None}
    stops = stops or {tk.sep_token_id}

    @torch.inference_mode()
    def replies(prompts):
        out, ended, tokens = [], [], []
        for p in prompts:
            ids, new = encode(p), []
            end = 'cap'
            while len(new) < GEN_TOKENS and end == 'cap':
                x = torch.tensor([ids + new], device=args.device)
                new.append(int(model(input_ids=x, use_cache=False).logits[0, -1].argmax()))
                end = 'eos' if new[-1] in stops else 'lf' if '\n' in tk.decode(new) else 'cap'
            out.append(tk.decode(new, skip_special_tokens=True))
            tokens.append(new)
            ended.append(end)
        return out, ended, tokens

    args.out.mkdir(parents=True, exist_ok=True)
    if args.long:
        return long_replies(args, model, tk, bos, stops, dict(model=args.model, revision=args.revision,
                                                         stop_tokens=sorted(stops), loading=bad, bos=bos, weight_quant=quant))
    info = dict(model=args.model, revision=getattr(model.config, '_commit_hash', None), chat=args.chat,
                parameters=sum(p.numel() for p in model.parameters()), gen_tokens=GEN_TOKENS, bos=bos, trust_code=args.trust_code,
                config_overrides=args.set, weight_quant=quant, stop_tokens=sorted(stops), loading=bad, embeddings_tied=tied, merged_boundaries={}, merged_rows={}, reply_ends={})
    for suite, source in (('q98', args.items), ('reword', args.facts)):
        rows, null, gen = SUITES[suite](source)
        for name, pairs, prompts in ((suite, rows, gen), (f'{suite}-null', null, [])):
            nll, merged = losses(pairs)
            info['merged_boundaries'][name], info['merged_rows'][name] = len(merged), merged
            text, ended, tokens = replies(prompts)
            if prompts:
                info['reply_ends'][name] = {k: ended.count(k) for k in ('eos', 'lf', 'cap')}
            (args.out / f'{name}.json').write_text(json.dumps(dict(ckpt=args.model, nll=nll, text=text, ended=ended, tokens=tokens)))
            print(name, len(nll), 'rows', len(prompts), 'replies', flush=True)
    info.update(dtype=str(next(model.parameters()).dtype), attention=model.config._attn_implementation,
                use_fla=getattr(model.config, 'use_fla', None), batch=args.batch, padded_vs_single_max_nll_diff=max(pad_check))
    print('padded vs single max nll diff', max(pad_check), flush=True)
    (args.out / 'info.json').write_text(json.dumps(info, indent=1) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--items', type=Path, help='facts-levers-20261222/everyday.tsv')
    p.add_argument('--facts', type=Path, help='reword-20261222/facts.tsv')
    p.add_argument('--check', type=Path, nargs=3, metavar=('TOKENIZER_JSON', 'ROWS_DIR', 'REWORD_ROWS_DIR'))
    p.add_argument('--model')
    p.add_argument('--revision')
    p.add_argument('--out', type=Path)
    p.add_argument('--chat', action='store_true')
    p.add_argument('--long', type=Path, metavar='PROMPTS_TSV', help='separate long generation on these prompts')
    p.add_argument('--long-modes', default='think,nothink')
    p.add_argument('--max-new', type=int, default=1024)
    p.add_argument('--stop-string', action='append', default=[], help='--long: also stop at this text')
    p.add_argument('--sample', action='store_true', help="--long: the model's generation_config sampling instead of greedy")
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--temperature', type=float, help="--sample: the card's value where generation_config has none")
    p.add_argument('--top-p', type=float)
    p.add_argument('--top-k', type=int)
    p.add_argument('--repetition-penalty', type=float, help="--long greedy: the card's penalty (default 1.0)")
    p.add_argument('--trust-code', action='store_true', help="run the model repo's own code; needs --revision")
    p.add_argument('--set', action='append', default=[], metavar='KEY=VALUE', help='override a model config value (JSON)')
    p.add_argument('--w4-body', choices=('w8', 'w4', 'fp32', 'all-w8'), help='weight-only proxy: W4 matrices, tied table at this width (fp32: unrounded control; all-w8: body in 8 bits too)')
    p.add_argument('--w4-calib', type=Path, help='{id, text} JSONL: round the W4 matrices with GPTQ on its first 128 long documents x 128 tokens')
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch', type=int, default=32)
    args = p.parse_args()
    assert args.long or (args.items and args.facts), '--items and --facts'
    if args.check:
        check(*args.check, args.items, args.facts)
    else:
        assert args.model and args.out, '--model and --out'
        assert args.revision or not args.trust_code, '--trust-code needs a pinned --revision'
        score(args)


if __name__ == '__main__':
    main()
