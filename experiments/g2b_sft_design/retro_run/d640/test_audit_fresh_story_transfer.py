import hashlib

import pytest

from experiments.g2b_sft_design.retro_run.d640 import audit_fresh_story_transfer as a


def test_terminal_receipt():
    job = a.JOB
    done = f"2026-11-18T20:20:39Z {job} rc=0\n"
    log = (f"[2026-11-18T20:15:31Z] START {job} CUDA_DEV=2\n"
           f"CUDA exact dot canary pass\n[2026-11-18T20:20:38Z] EXIT {job} rc=0\n")
    assert a.require_terminal(done, log) == "2026-11-18T20:20:39Z"
    for rows, output in [(done + done, log), (done.replace("rc=0", "rc=1"), log),
                         (done, log.replace(" canary pass", "")),
                         (done.replace(":39Z", ":37Z"), log),
                         (done.replace(":39Z", ":41Z"), log)]:
        with pytest.raises(ValueError):
            a.require_terminal(rows, output)


def test_terminal_hash_manifest_rejects_mutation(tmp_path):
    listing = []
    for name in a.RESULTS:
        payload = name.encode()
        (tmp_path/name).write_bytes(payload)
        listing.append(f"{hashlib.sha256(payload).hexdigest()}  {a.PAIR_PREFIX}{name}")
    (tmp_path/"pairs.sha256").write_text("\n".join(listing) + "\n")
    a.check_pair_listing(tmp_path)
    (tmp_path/"continued.jsonl").write_bytes(b"substitution")
    with pytest.raises(ValueError, match="pair listing"):
        a.check_pair_listing(tmp_path)


def test_token_tape_requires_exact_order_stop_and_decoding():
    class Tokenizer:
        def decode(self, ids, *, skip_special_tokens):
            assert skip_special_tokens
            return "/".join(map(str, ids))
    panel = [dict(id=str(i), prompt=f"Opening {i}") for i in range(12)]
    token = len(a.NAMES) + 1
    out = [dict(**p, ids=[token, a.e.EOS], stop="eos", text=str(token)) for p in panel]
    assert a.verify_answers(out, panel, Tokenizer()) == out
    for changes in (dict(ids=[token], stop=None), dict(ids=[a.e.EOS, token, a.e.EOS]),
                    dict(ids=[8192, a.e.EOS]), dict(text="fabricated"), dict(id="wrong")):
        with pytest.raises(ValueError):
            a.verify_answers([dict(out[0], **changes), *out[1:]], panel, Tokenizer())
