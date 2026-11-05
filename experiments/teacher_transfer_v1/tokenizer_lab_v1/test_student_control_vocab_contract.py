#!/usr/bin/env python3
"""Synthetic future student control-ID layouts, not mutations to six baselines."""
import unittest
from student_control_vocab_contract import validate_layout

def make_case(extra_thinking=True):
    specials = {"bos": 0, "eos": 1, "pad": 2, "eot": 3,
                "role_user": 4, "role_assistant": 5}
    if extra_thinking:
        specials.update({"think_start": 6, "think_end": 7})
    offset = len(specials)
    return {
        "vocab_size": 16384,
        "student_special_ids": specials,
        "required_roles": ["bos", "eos", "eot", "role_user", "role_assistant"],
        "byte_base_token_ids": list(range(offset, offset + 256)),
        "learned_token_ids": list(range(offset + 256, 16384)),
    }

class StudentNativeTokenLayout(unittest.TestCase):
    def test_16k_with_thinking_and_chat_roles(self):
        got=validate_layout(make_case())
        self.assertEqual(got["reserved_special_ids"],8)
        self.assertEqual(got["ordinary_learned_ids"],16120)
        self.assertEqual(got["translation_weights"],0)
    def test_16k_without_thinking_channel(self):
        got=validate_layout(make_case(False))
        self.assertEqual(got["ordinary_learned_ids"],16122)
    def test_missing_necessary_eot_rejected(self):
        case=make_case()
        case["required_roles"].append("role_system")
        with self.assertRaises(ValueError):
            validate_layout(case)
    def test_duplicate_role_id_rejected(self):
        case=make_case()
        case["student_special_ids"]["think_end"]=case["student_special_ids"]["eot"]
        with self.assertRaises(ValueError):
            validate_layout(case)
    def test_do_not_expand_head_for_specials(self):
        case=make_case()
        case["learned_token_ids"].extend([16384,16385])
        with self.assertRaises(ValueError):
            validate_layout(case)
    def test_no_teacher_runtime_bridge(self):
        case=make_case()
        case["teacher_id_map"]={"source_eos":99}
        with self.assertRaises(ValueError):
            validate_layout(case)
    def test_no_external_translator_weight(self):
        case=make_case()
        case["runtime_translator_weights"]=1
        with self.assertRaises(ValueError):
            validate_layout(case)
    def test_byte_fallback_count_required(self):
        case=make_case()
        case["byte_base_token_ids"].pop()
        with self.assertRaises(ValueError):
            validate_layout(case)
    def test_no_fake_student_ids(self):
        case=make_case()
        case["byte_base_token_ids"][0]=True
        with self.assertRaises(ValueError):
            validate_layout(case)

if __name__=="__main__":
    unittest.main()
