"""fit() from chat1m_tokenizer_table.py at 4f1e9095 (verbatim; the original script is not in this tree)."""
import json
from tokenizers import AddedToken, Tokenizer, models, trainers
from build_closure_fit import CONTROLS, byte_alphabet


def fit(texts, size, p1):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = Tokenizer.from_str(json.dumps(p1)).pre_tokenizer
    tr = trainers.BpeTrainer(vocab_size=size, min_frequency=2, show_progress=False,
                             special_tokens=[AddedToken(c, special=True, normalized=False) for c in CONTROLS],
                             initial_alphabet=sorted(byte_alphabet().values()))
    tok.train_from_iterator(texts, tr)
    m = json.loads(tok.to_str())['model']
    return dict(p1, model=dict(p1['model'], vocab=m['vocab'], merges=[list(x) if not isinstance(x, str) else x.split(' ', 1) for x in m['merges']]))
