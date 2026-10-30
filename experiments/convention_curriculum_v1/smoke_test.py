#!/usr/bin/env python3
"""Run CPU-only authoring roundtrip using original hand-authored fixtures.

No model is executed. Fixtures cannot become training-eligible even when their
manually written sample reviews pass. Optional tokenizer measures real token counts.
"""
from pathlib import Path
import argparse,json,sys
import forge

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out-dir',type=Path,required=True)
    ap.add_argument('--tokenizer',type=Path);ap.add_argument('--tokenizer-sha256');args=ap.parse_args()
    forge.require(not args.out_dir.exists(),'new smoke directory required');args.out_dir.mkdir(parents=True)
    sys.path.insert(0,str(forge.ROOT/'tests'));from test_forge import ForgeTests
    fixture=ForgeTests();fixture.setUp();packet=fixture.packet;response=fixture.response
    forge.write_json(args.out_dir/'packet.json',packet);forge.new_write(args.out_dir/'prompt.txt',forge.packet_prompt(packet,fixture.instructions))
    forge.write_json(args.out_dir/'HAND_AUTHORED_response.json',response)
    drafts=forge.normalize_drafts(packet,response,'HAND_AUTHORED_FIXTURE_NO_LOCAL_MODEL')
    forge.write_json(args.out_dir/'normalized.json',drafts)
    forge.new_write(args.out_dir/'critic_prompt.txt',forge.review_prompt(drafts))
    reviewed,raw_reviews=fixture.review(drafts)
    forge.write_json(args.out_dir/'HAND_AUTHORED_review.json',raw_reviews);forge.write_json(args.out_dir/'reviewed.json',reviewed)
    counter,sha=forge.load_tokenizer(args.tokenizer,args.tokenizer_sha256)
    rows,report=forge.exports([reviewed],'train',counter,sha,allow_fixtures=True)
    forge.require(len(rows)==2,'fixture rows unexpectedly rejected')
    forge.require(not any(r['teacher_scoring_candidate'] for r in rows),'fixture eligible for scoring')
    forge.new_write(args.out_dir/'fixture_export.jsonl',''.join(forge.canonical(r)+'\n' for r in rows))
    report.update(smoke_test_passed=True,fixture_only=True,local_model_called=False,
        actual_tokenizer_sha256=sha,measured_answer_tokens=[r['assistant_tokens'] for r in rows])
    forge.write_json(args.out_dir/'SMOKE_RESULT.json',report)
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
