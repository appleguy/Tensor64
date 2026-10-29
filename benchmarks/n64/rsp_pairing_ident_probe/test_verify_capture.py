"""HOST synthetic captures only; no measured or emulator inputs."""
import copy
from functools import lru_cache
import json
import unittest
import zlib
from gen_cases import build_manifest
import verify_capture as v


def record(kind,**fields):
    return v.TOKEN+kind+","+",".join(f"{k}={val}" for k,val in fields.items())+"\n"


def checksum(lines):
    crc=zlib.crc32("".join(lines[:-1]).encode())
    kind,done=v.fields(lines[-1].strip())
    done["crc32"]=f"{crc:08x}"
    return lines[:-1]+[record(kind,**done)]


@lru_cache(maxsize=1)
def fixture_capture():
    manifest=build_manifest()[0]
    receipt=dict(schema="t64_rsp_pairing_build_receipt_v1",build_id="SYNTHETIC_HOST_ONLY",
                 source_commit="1"*40,freeze_commit="2"*40,rom_sha256="a"*64,
                 elf_sha256="b"*64,predictions_sha256="c"*64,preregistration_sha256="d"*64,
                 case_list_sha256=v.canonical_hash(manifest))
    lines=[record("START",rom=manifest["rom"]),record("META",schema="t64_rsp_pairing_capture_v1",
           build_id=receipt["build_id"],manifest=receipt["case_list_sha256"],seed=f'{manifest["seed"]:08x}',
           cases=len(manifest["cases"]),reps=manifest["reps"],usb=1,vi_control="00000000",
           clock="CP0_Count",interval="start_to_halt",source="UNBOUND")]
    seq=0
    for rep,order in enumerate(manifest["orders"]):
        for slot,cid in enumerate(order):
            c=manifest["cases"][cid]
            for pos,role in enumerate(manifest["role_orders"][rep][cid]):
                # Include a real uint32 wrap and negative target-minus-null
                # delta. These are synthetic integrity fixtures, not timing.
                start=(0xfffff000+seq*3000)&0xffffffff
                ticks=900 if role=="case" else 1000
                lines.append(record("SAMPLE",seq=seq,rep=rep,slot=slot,case=cid,name=c["name"],
                             role=role,order=pos,retired=c["retired_words"],start=start,
                             end=(start+ticks)&0xffffffff,ticks=ticks,
                             hash=c["roles"][role]["output_fnv1a32"],expected=c["roles"][role]["output_fnv1a32"],
                             sp_status="00000003",pc=f'{c["roles"][role]["break_pc"]+4:03x}',
                             load_ok=1,complete=1,timeout=0))
                seq+=1
    lines.append(record("DONE",status="passed",pairs=seq//2,rows=seq,crc32="00000000"))
    return "".join(checksum(lines)),manifest,receipt


class VerifyTests(unittest.TestCase):
    def setUp(self): self.capture,self.manifest,self.receipt=copy.deepcopy(fixture_capture())

    def test_accepts_complete_synthetic_wraps_and_negative_pairwise_deltas(self):
        r=v.verify(self.capture,self.manifest,self.receipt)
        self.assertEqual(r["evidence_class"],"HOST")
        self.assertEqual(r["sample_rows"],2156)
        self.assertTrue(all(x==[-100]*7 for x in r["paired_count_deltas"].values()))
        self.assertEqual(len(r["raw_rows"]),2156)

    def test_missing_done_marker_rejected(self):
        with self.assertRaisesRegex(v.VerifyError,"missing/extra marker"):
            v.verify("\n".join(self.capture.splitlines()[:-1])+"\n",self.manifest,self.receipt)

    def test_missing_start_marker_rejected(self):
        with self.assertRaises(v.VerifyError):
            v.verify("\n".join(self.capture.splitlines()[1:])+"\n",self.manifest,self.receipt)

    def test_reordered_rows_rejected_even_with_correct_crc(self):
        lines=self.capture.splitlines(keepends=True)
        lines[2],lines[3]=lines[3],lines[2]
        with self.assertRaisesRegex(v.VerifyError,"reordered"):
            v.verify("".join(checksum(lines)),self.manifest,self.receipt)

    def test_duplicate_row_rejected(self):
        with self.assertRaises(v.VerifyError):
            v.verify(self.capture+self.capture.splitlines()[2]+"\n",self.manifest,self.receipt)

    def test_rejects_field_corruptions_after_crc_is_repaired(self):
        changes=(("ticks=900","ticks=899","Count"),
                 ("load_ok=1","load_ok=0","load/completion"),
                 ("timeout=0","timeout=1","load/completion"),
                 ("complete=1","complete=0","load/completion"),
                 ("sp_status=00000003","sp_status=00000001","halt/break"),
                 ("pc=","pc=ffff","out-of-range"),
                 ("role=case","role=null","reordered"),
                 ("source=UNBOUND","source=PHYS","provenance"),
                 ("vi_control=00000000","vi_control=00000001","USB/VI"))
        for before,after,error in changes:
            with self.subTest(before=before):
                text=self.capture.replace(before,after,1)
                with self.assertRaisesRegex(v.VerifyError,error):
                    v.verify("".join(checksum(text.splitlines(keepends=True))),self.manifest,self.receipt)

    def test_output_mismatch_rejected(self):
        lines=self.capture.splitlines(keepends=True)
        kind,row=v.fields(lines[2].strip())
        row["hash"]="deadbeef"
        lines[2]=record(kind,**row)
        with self.assertRaisesRegex(v.VerifyError,"output hash"):
            v.verify("".join(checksum(lines)),self.manifest,self.receipt)

    def test_crc_rejects_changed_start_even_if_field_parses(self):
        # Change both Count endpoints by one while retaining arithmetic.
        lines=self.capture.splitlines(keepends=True)
        kind,row=v.fields(lines[2].strip())
        row["start"]=str((int(row["start"])+1)&0xffffffff)
        row["end"]=str((int(row["end"])+1)&0xffffffff)
        lines[2]=record(kind,**row)
        with self.assertRaisesRegex(v.VerifyError,"CRC32"):
            v.verify("".join(lines),self.manifest,self.receipt)

    def test_manifest_and_receipt_bindings_rejected(self):
        self.manifest["cases"][0]["name"]="changed"
        with self.assertRaisesRegex(v.VerifyError,"case-list binding"):
            v.verify(self.capture,self.manifest,self.receipt)

    def test_random_order_validated_independently_of_receipt(self):
        self.manifest["orders"][0].reverse()
        self.receipt["case_list_sha256"]=v.canonical_hash(self.manifest)
        with self.assertRaisesRegex(v.VerifyError,"randomization"):
            v.verify(self.capture,self.manifest,self.receipt)

    def test_rejects_guest_failure_duplicate_fields_unknown_record(self):
        for text in (self.capture.replace("status=passed","status=failed"),
                     self.capture.replace("load_ok=1","load_ok=1,load_ok=1",1),
                     self.capture.replace(",SAMPLE,",",ERROR,",1)):
            with self.assertRaises(v.VerifyError): v.verify(text,self.manifest,self.receipt)


if __name__=="__main__": unittest.main()
