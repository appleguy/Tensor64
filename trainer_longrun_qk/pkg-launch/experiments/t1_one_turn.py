"""Stream a single CPU reply from a bound T1 512-token fit child."""
import argparse
from pathlib import Path
import sys


def prepare(lm, message, cap, context):
    message = message.strip()
    if not message or cap < 1:
        raise ValueError("Provide a message and a positive reply cap")
    ids = lm.tok_encode(f"Question: {message}\nAnswer:")
    if not 0 < len(ids) < context:
        raise ValueError(f"Prompt must leave room for a reply within {context} tokens")
    return ids, min(cap, context - len(ids))


class ReplyDecoder:
    """Keep EOS invisible and accept the streamer's scalar newline decoding."""

    def __init__(self, tokenizer, eos):
        self.tokenizer = tokenizer
        self.eos = eos

    def decode(self, ids, **options):
        if isinstance(ids, int):
            ids = [ids]
        visible = [token for token in ids if token != self.eos]
        return self.tokenizer.decode(visible, **options)


def sample(lm, message, cap, context):
    import torch
    from transformers import TextStreamer

    ids, budget = prepare(lm, message, cap, min(context, lm.max_length))
    tokens = torch.tensor([ids], dtype=torch.long, device=lm.device)
    decoder = ReplyDecoder(lm.tokenizer, lm.vocab.eos)
    streamer = TextStreamer(decoder, skip_prompt=True, skip_special_tokens=True)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        output = lm.model.model.generate(
            tokens, attention_mask=torch.ones_like(tokens), streamer=streamer,
            do_sample=True, temperature=0.7, top_p=0.9, top_k=0,
            max_new_tokens=budget, use_cache=False, return_dict_in_generate=False,
            eos_token_id=lm.vocab.eos, pad_token_id=lm.vocab.pad, suppress_tokens=[lm.vocab.pad],
        )
    return "eos" if int(output[0, -1]) == lm.vocab.eos else "limit"


def main(engine=None):
    from experiments.t1_arc_free import REPLY_PLANS, WINDOW512_CONTEXT, WINDOW512_FITS
    from experiments.t1_likelihood import load

    parser = argparse.ArgumentParser(description=__doc__)
    if engine is None:
        parser.add_argument("--engine", type=Path, required=True)
    for name in ("checkpoint", "tokenizer", "child"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--reply-arm", choices=WINDOW512_FITS, required=True)
    parser.add_argument("--step", choices=(12288, 15872), type=int, default=15872)
    parser.add_argument("--reply-input-pin", required=True)
    parser.add_argument("--message", help="One user message. Defaults to terminal input or stdin.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()
    message = args.message
    if message is None:
        message = input("You: ") if sys.stdin.isatty() else sys.stdin.read()
    if not message.strip() or args.max_new_tokens < 1:
        parser.error("Provide a message and a positive reply cap")
    args.branch = "control" if args.step == 12288 else "span2048"
    args.smoke = True  # The stock loader uses CPU in this mode. No score is run.
    args.batch_size = 1
    args.reply_input = REPLY_PLANS[args.reply_arm]
    lm, identity = load(args, engine)
    why = sample(lm, message, args.max_new_tokens, identity["child"]["adaptation"]["context"])
    if why == "limit":
        print(f"[Reply reached the token limit within {WINDOW512_CONTEXT} tokens.]", file=sys.stderr)


if __name__ == "__main__":
    main()
