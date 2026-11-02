"""CPU synthetic: Qwen 248K head parsing, bounded lifecycle/restart/recovery.

No Qwen inference or model weights, no private source records. Failure
conditions must preserve partials and NOT write an accepted manifest.
"""
from __future__ import annotations
import argparse,hashlib,json,math
from pathlib import Path
from contextlib import contextmanager
from collections import Counter

from bounded_fullhead import normalize_response,run_bounded,sha

WIDTH=32
STUDENT=16
EOS=WIDTH-2
MAPPING=[2+(i%14) for i in range(WIDTH)]
MAPPING[EOS]=0
MAPPING[0]=STUDENT

def h(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()

def requests():
    return [{"row_index":i,"source_role":"synthetic",
             "source_sha256":h("SYNTH_SOURCE_"+str(i)),
             "prompt_sha256":h("SYNTH_PROMPT_"+str(i))}
            for i in range(16)]

def fake_response(width:int=WIDTH,kind:str="normal"):
    count=width-(1 if kind=="masked" else 0)
    values=[{"id":i,"logprob":-math.log(count)}
             for i in range(width)]
    if kind=="masked":
        values[0]["logprob"]=float("-inf")
    if kind=="truncate":
        values=values[:-1]
    if kind=="duplicate":
        values[-1]["id"]=values[0]["id"]
    if kind=="bad_prob":
        values[0]["logprob"]=-30.0
    if kind=="positive":
        values[0]["logprob"]=.01
    return {"completion_probabilities":[{"top_logprobs":values}]}

class Fake:
    def __init__(self,fail_global_at=None):
        self.started=0
        self.closed=0
        self.calls=Counter()
        self.total=0
        self.fail_global_at=fail_global_at
    @contextmanager
    def session(self,cycle):
        self.started+=1
        def invoke(req):
            self.calls[cycle]+=1
            if self.calls[cycle]>11 or self.fail_global_at==req["row_index"]:
                raise ConnectionResetError("FAKE_SERVER_RESET")
            self.total+=1
            return fake_response()
        try:yield invoke
        finally:self.closed+=1

def expect_error(call,error_type):
    try:call()
    except error_type:return True
    raise AssertionError("Negative test did not raise expected "+error_type.__name__)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    if a.out.exists():
        raise FileExistsError("Mock test root is create-only")
    a.out.mkdir(parents=True,mode=0o700)
    tests=Counter()
    # Direct Qwen-style numeric parser tests. Never substitute top-K for
    # 248K even when student top32 probability appears concentrated.
    for kind in ("truncate","duplicate","bad_prob","positive"):
        expect_error(lambda k=kind:normalize_response(
            fake_response(kind=k),MAPPING,width=WIDTH,
            student_width=STUDENT,answer_end_id=EOS),ValueError)
        tests[kind]+=1
    valid=normalize_response(fake_response(),MAPPING,
                             width=WIDTH,student_width=STUDENT,
                             answer_end_id=EOS)
    assert valid["Ultra_PAD1_mass"]==0
    assert abs(valid["projected_mass"]-1)<1e-12
    assert valid["explicit_residual_mass"]>0
    assert abs(normalize_response(fake_response(kind="masked"),MAPPING,
           width=WIDTH,student_width=STUDENT,answer_end_id=EOS)["projected_mass"]-1)<1e-12
    tests["valid_native_head"]+=1
    tests["masked_output_full_renormalization"]+=1
    invalid_map=MAPPING.copy()
    invalid_map[1]=1
    expect_error(lambda:normalize_response(fake_response(),invalid_map,
       width=WIDTH,student_width=STUDENT,answer_end_id=EOS),ValueError)
    tests["PAD_injected_mapping_rejected"]+=1
    invalid_map=MAPPING.copy()
    invalid_map[EOS]=STUDENT
    expect_error(lambda:normalize_response(fake_response(),invalid_map,
       width=WIDTH,student_width=STUDENT,answer_end_id=EOS),ValueError)
    tests["EOS_injected_mapping_rejected"]+=1
    req=requests()
    dup=req.copy()
    dup[2]=dict(dup[2],source_sha256=dup[1]["source_sha256"])
    expect_error(lambda:run_bounded(
       requests=dup,mapping=MAPPING,session_factory=Fake().session,
       output=a.out/"source_dup",source_map_sha256=h("map"),model_sha256=h("model"),
       width=WIDTH,student_width=STUDENT,answer_end_id=EOS),ValueError)
    tests["duplicate_source_rejected"]+=1
    wrong=req.copy()
    wrong[0]=dict(wrong[0],source_role="C1_UNCLEAN_TRAIN")
    expect_error(lambda:run_bounded(
       requests=wrong,mapping=MAPPING,session_factory=Fake().session,
       output=a.out/"wrong_role",source_map_sha256=h("map"),model_sha256=h("model"),
       width=WIDTH,student_width=STUDENT,answer_end_id=EOS),ValueError)
    tests["bad_source_role_rejected"]+=1
    # A long-lived mocked server has a deterministic 12th-request reset.
    fake=Fake()
    with fake.session(0) as invoke:
        for request in req[:11]:
            invoke(request)
        expect_error(lambda:invoke(req[11]),ConnectionResetError)
    assert fake.started==fake.closed==1 and fake.total==11
    tests["original_11_then_reset_positive_control"]+=1
    # Bounded max4 rows per server lives through 16 good source requests.
    good=Fake()
    ok=run_bounded(
         requests=req,mapping=MAPPING,session_factory=good.session,
         output=a.out/"bounded_success",
         source_map_sha256=h("map"),model_sha256=h("model"),
         max_rows_per_session=4,
         width=WIDTH,student_width=STUDENT,answer_end_id=EOS)
    assert ok["count"]==16 and ok["server_cycles"]==4
    assert good.started==good.closed==4 and max(good.calls.values())==4
    assert not (a.out/"bounded_success"/"FAILED_UNACCEPTED.json").exists()
    expect_error(lambda:run_bounded(
         requests=req,mapping=MAPPING,session_factory=Fake().session,
         output=a.out/"bounded_success",source_map_sha256=h("map"),
         model_sha256=h("model"),width=WIDTH,student_width=STUDENT,
         answer_end_id=EOS),FileExistsError)
    tests["bounded_success_16_rows_4_sessions"]+=1
    tests["overwrite_refused"]+=1
    # Inject permanent scorer/network failure: retain exactly 11 numeric
    # partial rows, fail and do not create any accepted file.
    bad=Fake(fail_global_at=11)
    expect_error(lambda:run_bounded(
         requests=req,mapping=MAPPING,session_factory=bad.session,
         output=a.out/"bounded_failed_partial",
         source_map_sha256=h("map"),model_sha256=h("model"),
         max_rows_per_session=8,width=WIDTH,
         student_width=STUDENT,answer_end_id=EOS),ConnectionResetError)
    failed=a.out/"bounded_failed_partial"
    evidence=json.loads((failed/"FAILED_UNACCEPTED.json").read_text(encoding="utf8"))
    assert evidence["complete_rows"]==11 and evidence["accepted"] is False
    assert not (failed/"ACCEPTED_FULL_BATCH.json").exists()
    assert len((failed/"PARTIAL_ROWS.jsonl").read_text(encoding="utf8").splitlines())==11
    tests["failed_11_partial_unaccepted"]+=1
    # One full real-width synthetic 248,320-class JSON response; validates
    # source transport shape and memory, no model inference.
    native_width=248320
    demo_map=[2+(i%(STUDENT-2)) for i in range(native_width)]
    demo_map[248046]=0
    demo_map[0]=STUDENT
    full=normalize_response(fake_response(width=native_width),
        demo_map,width=native_width,student_width=STUDENT,
        answer_end_id=248046)
    assert full["native_width"]==native_width
    assert full["full_248k_tail_retained"] is True
    assert full["Ultra_PAD1_mass"]==0
    tests["full_248320_class_memory_and_parser"]+=1
    out={
       "schema":"tensor64-qwen-bounded-fullhead-synthetic-transport-test-v1",
       "source_scope":"SYNTHETIC_ONLY","GPU_used":False,
       "actual_qwen_scoring_done":False,
       "cases":dict(tests),"passed":sum(tests.values()),
       "bounded_success_receipt_sha256":sha(a.out/"bounded_success"/"ACCEPTED_FULL_BATCH.json"),
       "partial_failure_receipt_sha256":sha(failed/"FAILED_UNACCEPTED.json"),
       "full_real_vocab_class_count":native_width,
       "required_next_step":"Supervisor integrate bounded sessions and run real Qwen source-pinned train-scoring qualification under task-scoped admission",
    }
    receipt=a.out/"MOCK_TRANSPORT_TEST_REPORT.json"
    with receipt.open("x",encoding="utf8") as f:
        json.dump(out,f,sort_keys=True,indent=2);f.write("\n")
    if json.loads(receipt.read_text(encoding="utf8"))!=out:
        raise IOError("Mock receipt changed during readback")
    print("QWEN_BOUNDED_TRANSPORT_MOCK_OK",json.dumps({
       "report_sha256":sha(receipt),
       "tests_passed":sum(tests.values()),
       "expected_16_rows_4_lifecycles":good.started,
       "failed_case_partial_rows":evidence["complete_rows"],
       "full_output_classes":native_width},sort_keys=True))

if __name__=="__main__":
    main()
