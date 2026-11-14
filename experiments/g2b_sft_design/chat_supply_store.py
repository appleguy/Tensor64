"""Turn chat_supply_build.py output into a pinned source manifest + chat token store + receipts."""
import argparse, hashlib, json, re, sqlite3, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.g2b_sft_design import chat_supply_build as B
from experiments.g2b_sft_design.chat_token_store import build_manifest_chat_store
from experiments.g2b_sft_design.templates import chat, load_tokenizer
from experiments.g2b_sft_design.production_replay import receipt_dev_sha

P2 = Path('/Volumes/NVM/Tensor64-Private/working/corpus_admission_p2_v1')
LICENSE = {  # dataset-card level; per-subsource rights NOT reviewed
    'qa_factory_filter_v3_admitted': 'project-generated, reviewed (filter-v3); source passages P2-admitted',
    's4_screened_v1': 'HuggingFaceTB/smol-smoltalk rev f73fe857 (card: Apache-2.0; mixed subsource provenance, unreviewed)',
    's3_screened_v3': 'smoltalk subset (Apache-2.0 card; subsource provenance unreviewed)',
    'screened_existing_v3': 'smoltalk train0 (Apache-2.0 card; subsource provenance unreviewed)',
    's4_replay3k': 'smol-smoltalk s4 replay sample (as s4_screened_v1)',
    's2if2_screened_v3': 'smol-constraints / tulu-3 IF (card licences ODC-BY/Apache; unreviewed)',
    'ifc12_screened_v3': 'ifc1_artemis synthetic instruction-following set (provenance/licence unreviewed)',
    'clean_v4_strict': 'dolly15k CC-BY-SA-3.0 / no_robots CC-BY-NC-4.0 / oasst1 Apache-2.0 mix (NC clause: owner decision before use)',
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tok = load_tokenizer(Path(B.TOK))
    by, kept, over = {}, 0, 0
    for line in open(a.run / 'admitted.jsonl', encoding='utf8'):
        r = json.loads(line)
        try:
            chat(tok, r['turns'], max_tokens=256)
        except ValueError:
            over += 1
            continue
        fin = r['turns'][-1][1]
        strict = len(fin.split()) <= 60 and len(B.SENT.split(fin.strip())) <= 3
        rec = {'record_id': r['record_id'], 'role': 'TRAIN', 'accepted_for_training': True, 'source_family': r['source'],
               'turns': r['turns'], 'voice': r.get('voice'), 'tier': 'short' if strict else 'relaxed'}
        by.setdefault(r['source'], []).append(rec)
    sources = []
    for name, rows in sorted(by.items()):
        f = a.out / f'{name}.jsonl'
        f.write_text(''.join(json.dumps(x, ensure_ascii=False, sort_keys=True) + '\n' for x in rows), encoding='utf8')
        sources.append({'source_id': name, 'path': f.name, 'kind': 'chat', 'sha256': sha(f)})
    m = a.out / 'manifest.json'
    m.write_text(json.dumps({'version': 1, 'role': 'TRAIN', 'phase': 'sft', 'sources': sources,
                             'train_source_families': sorted(by)}, indent=2, sort_keys=True) + '\n')
    msha = sha(m)
    store = a.out / 'chat_store.sqlite'
    res = build_manifest_chat_store(m, msha, B.TOK, sha(B.TOK), receipt_dev_sha(P2), 256, store)
    db = sqlite3.connect(f'file:{store}?mode=ro', uri=True)
    n, labels = db.execute('select count(*), sum(n_labels) from chat').fetchone()
    short = sum(1 for rows in by.values() for x in rows if x['tier'] == 'short')
    summ = json.loads((a.run / 'summary.json').read_text())
    receipt = {'schema': 't64-chat-supply-receipt-v1', 'manifest_sha256': msha, 'store_sha256': res['store_sha256'],
               'store_path': str(store), 'records': n, 'supervised_labels_incl_eos_and_eot': labels,
               'unique_assistant_text_labels_tokens_incl_eos': summ['admitted_unique_labels_tokens_incl_eos'],
               'dropped_over_256_tokens': over, 'short_tier_records': short,
               'checks': {'dedupe': 'normalized assistant text + first prompt, global', 'style': f"max_words={summ['max_words']} max_sent={summ['max_sent']}, user<=300ch, refusal/AI-boilerplate/2002-frame/markup regexes",
                          'leakage': '13-gram + short-item containment + 5-gram Jaccard>=0.8 vs eval files; every turn'},
               'eval_files_sha256': summ['eval_files'], 'tokenizer_sha256': sha(B.TOK),
               'rights': {k: LICENSE[k] for k in by}, 'inventory': summ['inventory'],
               'limitations': 'lexical screens only; not the P2 Screens, not semantic review, rights NOT cleared per record; admission_verified=false'}
    (a.out / 'receipt.json').write_text(json.dumps(receipt, indent=1, sort_keys=True))
    print(json.dumps({k: receipt[k] for k in ('records', 'supervised_labels_incl_eos_and_eot', 'unique_assistant_text_labels_tokens_incl_eos', 'dropped_over_256_tokens', 'short_tier_records', 'store_sha256', 'manifest_sha256')}))


if __name__ == '__main__':
    main()
