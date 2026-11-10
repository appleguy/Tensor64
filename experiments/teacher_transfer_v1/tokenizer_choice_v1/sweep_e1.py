#!/usr/bin/env python3
"""E1 CPU tokenizer sweep. The current implementation builds BPE and Unigram arms.

The fixed input hashes are checked before writing any candidate artifacts. This is
not yet the complete E1 screen; see the lane RESULT for remaining work.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'g2b_tokenizer'))
from train import CONTROLS, build_from_iterator, file_sha

DATA = Path('/Volumes/Vault/Agentic/Tensor64/working/tokenizer_choice_v2')
OUT = Path('/Volumes/Vault/Agentic/Tensor64/working/tokenizer_choice_v3')
FIT_SHA = 'c002bf0f22fe715ee505040c805f04f810a24c8b32fd656c0d524bdf0f2b4a19'
PANEL_SHA = '3fd4d49e6c55d3750052a54bb96646e2cabcb421bbab687d4036044a8264b957'
NORMALIZED_SHA = '95e59258a726265191b23afcfd64dd4ff14bd548b9380b894a9b70b4b2837050'


def normalize(text):
    """NFKD transliteration for decomposable accents; drop remaining non-ASCII."""
    return unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii')


def corpus(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            yield normalize(json.loads(line)['text'])


def normalized_sha(path):
    digest = hashlib.sha256()
    for text in corpus(path):
        digest.update(text.encode('ascii') + b'\0')
    return digest.hexdigest()


def build_unigram(fit, size):
    """Fit on the same normalized documents; controls cannot be encoded from text."""
    import sentencepiece as spm
    dest = OUT / f'unigram-{size}'
    receipt_path = dest / 'receipt.json'
    provenance = {'fit_sha256': FIT_SHA, 'normalizer': 'NFKD-ascii-ignore'}
    if dest.exists():
        receipt = json.loads(receipt_path.read_text())
        if (receipt['input'] != provenance or receipt['vocab_size'] != size
                or receipt['model_sha256'] != file_sha(dest / 'tokenizer.model')):
            raise ValueError(f'existing candidate failed provenance checks: {dest}')
        print(f'verified {dest}', flush=True)
        return
    dest.mkdir()
    print(f'building {dest}', flush=True)
    spm.SentencePieceTrainer.train(
        sentence_iterator=corpus(fit), model_prefix=str(dest / 'tokenizer'),
        model_type='unigram', vocab_size=size, hard_vocab_limit=True,
        character_coverage=1.0, normalization_rule_name='identity',
        remove_extra_whitespaces=False, add_dummy_prefix=False,
        byte_fallback=True, control_symbols=CONTROLS,
        bos_id=-1, eos_id=-1, pad_id=-1, unk_id=len(CONTROLS),
        input_sentence_size=0, shuffle_input_sentence=False,
        num_threads=4, minloglevel=2)
    if file_sha(fit) != FIT_SHA:
        raise ValueError('fit changed during training')
    tok = spm.SentencePieceProcessor(model_file=str(dest / 'tokenizer.model'))
    if (tok.get_piece_size() != size
            or [tok.piece_to_id(c) for c in CONTROLS] != list(range(len(CONTROLS)))
            or any(not tok.is_control(tok.piece_to_id(c)) for c in CONTROLS)):
        raise ValueError('unigram size or control mismatch')
    receipt_path.write_text(json.dumps({'input': provenance, 'vocab_size': size,
        'model_sha256': file_sha(dest / 'tokenizer.model'),
        'sentencepiece_version': spm.__version__}, indent=2) + '\n')


# The paper's published stage-one and stage-two pretokenizers.
SUPER_STAGE1 = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
                r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
                r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
SUPER_STAGE2 = r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]{2,}[\r\n/]*| +(?!\S)"


def build_superbpe(fit, size):
    """Author fork: fit subwords, then reapply their merges and fit superwords."""
    import tokenizers
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
    if tokenizers.__version__ != '0.20.1' or 't64-superbpe-e1' not in sys.prefix:
        raise RuntimeError('use the separately installed official SuperBPE fork')
    dest = OUT / f'superbpe-{size}'
    if dest.exists():
        if not (dest / 'receipt.json').exists():
            raise FileExistsError(f'preserve and inspect incomplete run: {dest}')
        verify_receipt(f'superbpe-{size}', dest / 'stage2/tokenizer.json')
        print(f'verified {dest}', flush=True)
        return
    stage1, stage2 = dest / 'stage1', dest / 'stage2'
    stage1.mkdir(parents=True)
    stage2.mkdir()
    old_cwd = Path.cwd()
    def train(stage, pattern, vocab):
        os.chdir(stage)
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(pattern), behavior='isolated'),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=vocab, min_frequency=2, show_progress=False,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=[AddedToken(c, special=True, normalized=False) for c in CONTROLS])
        tok.train_from_iterator(corpus(fit), trainer)
        if tok.get_vocab_size() != vocab or [tok.token_to_id(c) for c in CONTROLS] != list(range(9)):
            raise ValueError('SuperBPE size or control mismatch')
        tok.save(str(stage / 'tokenizer.json'), pretty=True)
        return tok
    try:
        first = train(stage1, SUPER_STAGE1, size * 3 // 4)
        first.model.save(str(stage1))
        shutil.copyfile(stage1 / 'merges.txt', stage2 / 'merges.txt')
        train(stage2, SUPER_STAGE2, size)
    finally:
        os.chdir(old_cwd)
    if file_sha(fit) != FIT_SHA:
        raise ValueError('fit changed during training')
    (dest / 'receipt.json').write_text(json.dumps({
        'fit_sha256': FIT_SHA, 'normalizer': 'NFKD-ascii-ignore', 'vocab_size': size,
        'stage1_size': size * 3 // 4, 'tokenizer_sha256': file_sha(stage2 / 'tokenizer.json'),
        'stage1_regex': SUPER_STAGE1, 'stage2_regex': SUPER_STAGE2,
        'normalized_sha256': NORMALIZED_SHA,
        'fork_native_sha256': file_sha(Path(tokenizers.tokenizers.__file__)),
        'author_repo_commit': 'bbd09768fc28a875cef48e6bdd66e3a17454628e',
        'author_fork_commit': '757f2a55c0820ed47064e1fe473deea39b7b611b'}, indent=2) + '\n')


def percentile(values, fraction):
    return sorted(values)[max(0, math.ceil(fraction * len(values)) - 1)]


def load_candidate(path, unigram=False):
    if unigram:
        import sentencepiece as spm
        tok = spm.SentencePieceProcessor(model_file=str(path))
        controls = [tok.piece_to_id(x) for x in CONTROLS]
        def encode(text):
            ids = tok.encode(text, out_type=int)
            if tok.unk_id() in ids or set(ids) & set(controls) or tok.decode(ids) != text:
                raise ValueError(f'unigram text/control/roundtrip failure: {text[:80]!r}')
            return ids
        size = tok.get_piece_size()
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(path))
        tok.encode_special_tokens = True
        controls = [tok.token_to_id(x) for x in CONTROLS]
        def encode(text):
            ids = tok.encode(text, add_special_tokens=False).ids
            if set(ids) & set(controls) or tok.decode(ids, skip_special_tokens=False) != text:
                raise ValueError(f'BPE text/control/roundtrip failure: {text[:80]!r}')
            return ids
        size = tok.get_vocab_size()
    if controls != list(range(len(CONTROLS))):
        raise ValueError(f'control ABI mismatch in {path}')
    return encode, size


def screen_candidate(name, path, rows, unigram=False):
    encode, size = load_candidate(path, unigram)
    answers, prompts, total_bytes = [], [], 0
    for row in rows:
        answer, prompt = normalize(row['answer']), normalize(row['prompt'])
        answer_ids, prompt_ids = encode(answer), encode(prompt)
        answers.append(len(answer_ids))
        # BOS, USER, EOT, ASSISTANT: the actual G2-B chat prefix, no system turn.
        prompts.append(len(prompt_ids) + 4)
        total_bytes += len(answer.encode('ascii'))
    probes = {'alphabet': ''.join(chr(i) for i in range(32, 127)) * 8,
              'repeated': 'a' * 1024, 'alternating': 'a ' * 512,
              'punctuation': '!@#$%^&*()_+-=[]{};:,.?/' * 40,
              'controls': ' '.join(CONTROLS), 'whitespace': ' \n\t\r' * 128,
              'all_ascii': ''.join(chr(i) for i in range(128)) * 8}
    adversarial = {k: len(encode(normalize(v))) for k, v in probes.items()}
    return {'name': name, 'sha256': file_sha(path), 'vocab': size,
            'bytes_per_token': total_bytes / sum(answers),
            'answer_p50': percentile(answers, .5), 'answer_p95': percentile(answers, .95),
            'prompt_clip_count': sum(n > 256 for n in prompts), 'panel_count': len(rows),
            'head_bytes_estimate': int(33024 + 64.5 * size), 'adversarial_tokens': adversarial,
            'roundtrip_and_control_check': 'pass'}


def verify_receipt(name, path):
    dest = path.parent.parent if name.startswith('superbpe-') else path.parent
    receipt = json.loads((dest / 'receipt.json').read_text())
    if name.startswith('superbpe-'):
        if receipt['fit_sha256'] != FIT_SHA or receipt['tokenizer_sha256'] != file_sha(path):
            raise ValueError(f'SuperBPE receipt mismatch: {path}')
    else:
        key = 'model_sha256' if name.startswith('unigram-') else 'tokenizer_sha256'
        if (receipt['input'] != {'fit_sha256': FIT_SHA, 'normalizer': 'NFKD-ascii-ignore'}
                or receipt[key] != file_sha(path)):
            raise ValueError(f'candidate receipt mismatch: {path}')


def screen(output):
    rows = [json.loads(line) for line in (DATA / 'lockbox.jsonl').open(encoding='utf-8')]
    candidates = [('p1-16384', ROOT / 'g2b_tokenizer/p1_v1/tokenizer.json', False)]
    candidates += [(f'bpe-{n}', OUT / f'bpe-{n}/tokenizer.json', False)
                   for n in (4096, 8192, 12288, 16384, 24576, 32768)]
    candidates += [(f'unigram-{n}', OUT / f'unigram-{n}/tokenizer.model', True)
                   for n in (8192, 12288, 16384)]
    candidates += [(f'superbpe-{n}', OUT / f'superbpe-{n}/stage2/tokenizer.json', False)
                   for n in (8192, 16384, 24576) if (OUT / f'superbpe-{n}/receipt.json').exists()]
    results = []
    for name, path, unigram in candidates:
        if not name.startswith('p1-'):
            verify_receipt(name, path)
        print(f'screening {name}', flush=True)
        results.append(screen_candidate(name, path, rows, unigram))
    path = OUT / output
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps({'fit_sha256': FIT_SHA, 'panel_sha256': PANEL_SHA,
                                'results': results}, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sizes', nargs='+', type=int)
    parser.add_argument('--screen-output', default='screen-v2.json')
    parser.add_argument('--family', choices=('bpe', 'unigram', 'superbpe', 'screen'), default='bpe')
    args = parser.parse_args()
    fit, panel = DATA / 'fit.jsonl', DATA / 'lockbox.jsonl'
    if file_sha(fit) != FIT_SHA or file_sha(panel) != PANEL_SHA:
        raise ValueError('pinned fit or panel hash mismatch')
    if normalized_sha(fit) != NORMALIZED_SHA:
        raise ValueError('normalized corpus hash mismatch across Python/Unicode versions')
    OUT.mkdir(parents=True, exist_ok=True)
    if args.family == 'screen':
        screen(args.screen_output)
        return
    sizes = args.sizes or {'bpe': [4096, 8192, 12288, 16384, 24576, 32768],
                           'unigram': [8192, 12288, 16384],
                           'superbpe': [8192, 16384, 24576]}[args.family]
    for size in sizes:
        if args.family == 'superbpe':
            build_superbpe(fit, size)
            continue
        if args.family == 'unigram':
            build_unigram(fit, size)
            continue
        dest = OUT / f'bpe-{size}'
        if dest.exists():
            receipt = json.loads((dest / 'receipt.json').read_text())
            if (receipt['input'] != {'fit_sha256': FIT_SHA, 'normalizer': 'NFKD-ascii-ignore'}
                    or receipt['vocab_size'] != size
                    or receipt['tokenizer_sha256'] != file_sha(dest / 'tokenizer.json')):
                raise ValueError(f'existing candidate failed provenance checks: {dest}')
            print(f'verified {dest}', flush=True)
            continue
        print(f'building {dest}', flush=True)
        build_from_iterator(corpus(fit), dest,
                            {'fit_sha256': FIT_SHA, 'normalizer': 'NFKD-ascii-ignore'}, size)
        if file_sha(fit) != FIT_SHA:
            raise ValueError('fit changed during training')


if __name__ == '__main__':
    main()
