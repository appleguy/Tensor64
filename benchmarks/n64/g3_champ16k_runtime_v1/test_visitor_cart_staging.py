"""Ensure opt-in staging produces a cart asset, not linked RDRAM tables."""
import hashlib
import tempfile
from pathlib import Path
from benchmarks.n64.g3_champ16k_runtime_v1.stage_visitor_tokenizer import stage
from benchmarks.n64.g3_champ16k_runtime_v1.visitor_cart_layout import HEADER, MAGIC

ROOT = Path(__file__).resolve().parents[3]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    tokenizer = ROOT/'experiments/g2b_tokenizer/p1_v1/tokenizer.json'
    controls = ROOT/'experiments/g2b_tokenizer/p1_v1/id_map.json'
    with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as tmp:
        tmp = Path(tmp); out = tmp/'source'; asset = tmp/'visitor_tok.bin'
        stage(tokenizer,sha(tokenizer),out,controls,sha(controls),asset)
        assert HEADER.unpack_from(asset.read_bytes())[0] == MAGIC
        assert (out/'visitor_controls.h').is_file()
        assert not (out/'tokenizer_data.h').exists()
        assert not (out/'visitor_tokenizer.c').exists()
        try: stage(tokenizer,'0'*64,tmp/'bad',controls,sha(controls),tmp/'bad.bin')
        except ValueError: pass
        else: raise AssertionError('bad tokenizer digest accepted')
    print('visitor cart staging PASS')


if __name__ == '__main__': main()
