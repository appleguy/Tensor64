"""G2-B candidate token templates. This alone is not a training replay."""
from pathlib import Path
from tokenizers import Tokenizer

NAMES = ("bos", "eos", "eot", "pad", "system", "user", "assistant", "think_start", "think_end")
BOS, EOS, EOT, PAD, SYSTEM, USER, ASSISTANT, THINK_START, THINK_END = range(9)
IGNORE = -100


def load_tokenizer(path: Path) -> Tokenizer:
    tok = Tokenizer.from_file(str(path))
    if [tok.token_to_id(f"<|t64_{name}|>") for name in NAMES] != list(range(9)):
        raise ValueError("invalid G2-B control ABI")
    tok.encode_special_tokens = True
    return tok


def text_ids(tok: Tokenizer, text: str) -> list[int]:
    # Set the policy on each call, including when the caller supplied a tokenizer.
    tok.encode_special_tokens = True
    return tok.encode(text, add_special_tokens=False).ids


def document(tok: Tokenizer, text: str) -> tuple[list[int], list[int]]:
    ids = [BOS, *text_ids(tok, text), EOS]
    return ids[:-1], ids[1:]


def chat(tok: Tokenizer, turns: list[tuple[str, str]], max_tokens: int | None = None) -> tuple[list[int], list[int]]:
    """Complete record; labels align with next-token inputs, never truncate.

    Assistant text in every turn and the final assistant EOS are supervised;
    role markers, nonfinal EOT, user and system text are masked.
    """
    if not turns or turns[-1][0] != "assistant":
        raise ValueError("chat must end with a complete assistant answer")
    roles = {"system": SYSTEM, "user": USER, "assistant": ASSISTANT}
    if turns[0][0] == "system":
        conversation = turns[1:]
    else:
        conversation = turns
    if not conversation or any(role != ("user" if i % 2 == 0 else "assistant")
                               for i, (role, _) in enumerate(conversation)):
        raise ValueError("chat requires alternating user and assistant turns")
    ids, labels = [BOS], [IGNORE]
    for index, (role, text) in enumerate(turns):
        if role not in roles or not isinstance(text, str):
            raise ValueError("invalid turn")
        body = text_ids(tok, text)
        final = index == len(turns) - 1
        ids.extend([roles[role], *body, EOS if final else EOT])
        labels.extend([IGNORE, *(body if role == "assistant" else [IGNORE] * len(body)),
                       EOS if final else IGNORE])
    if max_tokens is not None and len(ids) - 1 > max_tokens:
        raise ValueError("complete record exceeds window; no EOS may be invented for truncation")
    return ids[:-1], labels[1:]
