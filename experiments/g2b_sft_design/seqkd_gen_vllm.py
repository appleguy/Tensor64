#!/usr/bin/env python3
"""Generate teacher answers with vLLM (thinking off, greedy). Usage: seqkd_gen_vllm.py MODEL IN.jsonl OUT.jsonl [--quant awq_marlin] [--gmu .97] [--max-len 1024]"""
import argparse, json, time
def main():
    a = argparse.ArgumentParser(); a.add_argument('model'); a.add_argument('inp'); a.add_argument('out')
    a.add_argument('--quant'); a.add_argument('--gmu', type=float, default=0.97); a.add_argument('--max-len', type=int, default=1024)
    a.add_argument('--max-tokens', type=int, default=128); a = a.parse_args()
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a.model)
    rows = [json.loads(l) for l in open(a.inp)]
    prompts = [tk.apply_chat_template(r['messages'], tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    llm = LLM(model=a.model, max_model_len=a.max_len, gpu_memory_utilization=a.gmu, max_num_seqs=24, quantization=a.quant, enable_prefix_caching=False)
    t0 = time.time()
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=a.max_tokens))
    with open(a.out, 'w') as o:
        for r, x in zip(rows, outs):
            c = x.outputs[0]
            o.write(json.dumps({'id': r['id'], 'answer': c.text, 'finish': c.finish_reason, 'n_tokens': len(c.token_ids)}) + '\n')
    print('done', len(rows), round(time.time() - t0, 1), 's')


if __name__ == '__main__':
    main()
