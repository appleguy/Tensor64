"""Shared linked selector: per-invocation payload eligibility and replay."""
import unittest
from codesign.tick_e2e.imem_paging import Window
from codesign.tick_e2e.joint_homes import Page, page_actions
from codesign.tick_e2e.joint_programs import Invocation, choose_program


class ProgramInvocations(unittest.TestCase):
    windows=(Window('main',0,4096),)
    pages=(Page('rows','w',3408,'main',0),Page('attn','a',2160,'main',0))

    def solve(self,requests,**kw):
        return choose_program('example',self.windows,self.pages,requests,**kw)

    def test_n1_two_calls_same_page(self):
        # The historical 24-byte command is updated on both invocations.
        cmd=(0x5d7f0,0xf00,24)
        dots=Invocation('attn',{'command':(0xf00,0xf18),'operand':(0,1024)},
                        inputs=(cmd,(0x4d310,0,1024)))
        sums=Invocation('attn',{'command':(0xf00,0xf18),'operand':(0,512)},
                        inputs=(cmd,(0x4c910,0,512)))
        program=self.solve([[((dots,sums),None)]])
        hash(program)
        self.assertEqual(program.uses,(('attn','attn'),))
        first,second=page_actions(program)
        self.assertTrue(first['load'])
        self.assertFalse(second['load'])
        self.assertEqual(second['ticks'],0)
        self.assertEqual(first['payload_dma'],dots.inputs)
        self.assertEqual(second['payload_dma'],sums.inputs)
        self.assertEqual(second['dmem']['operand'],(0,512))
        self.assertEqual(page_actions(program,[('main','attn')])[0]['payload_dma'],dots.inputs)

    def test_later_conflict_changes_first_choice(self):
        def solve(end):
            a=Invocation('rows',{'raw':(0,48)})
            b=Invocation('attn',{'raw':(0,32)})
            blocked=Invocation('rows',{'raw':(0,end)},live=((32,48),))
            return self.solve([[((a,),1),((b,),201)],[((blocked,),1),((b,),201)]])
        self.assertEqual(solve(32).uses,(('rows',),('rows',)))
        self.assertEqual(solve(48).uses,(('attn',),('attn',)))
        self.assertEqual(solve(48).compute,(201,201))

    def test_invalid_transfer_and_partial_overlap(self):
        for transfer in ((3,0,8),(0,0,4),(0,8,16),(0x800000,0,8)):
            call=Invocation('rows',{'buf':(0,16)},inputs=(transfer,))
            with self.assertRaises(ValueError):
                self.solve([[((call,),None)]])
        blocked=Invocation('attn',{'x':(0,32)},live=((31,64),))
        with self.assertRaises(ValueError):
            self.solve([[((blocked,),None)]])

    def test_plain_replay_and_immutable_selected_data(self):
        ranges={'raw':(0,32)}
        call=Invocation('rows',ranges)
        result=self.solve([[((call,),None)]])
        ranges['raw']=(16,24)
        self.assertEqual(page_actions(result)[0]['dmem']['raw'],(0,32))
        plain=self.solve([[(('rows',),None)]])
        self.assertEqual(set(page_actions(plain)[0]),{'id','load','ticks','request'})

# Codex GPT-6 program_generalization · 01a2c377-692a-7e12-80d1-82a74a42227d · trial-r79.1
