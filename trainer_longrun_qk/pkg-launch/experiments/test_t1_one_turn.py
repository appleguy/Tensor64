"""Small model-free CPU checks of one-turn sampling and streaming."""
from contextlib import nullcontext
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from t1_one_turn import main, prepare, sample


class OneTurn(unittest.TestCase):
    def fixture(self):
        tok = SimpleNamespace(decode=Mock(side_effect=lambda tokens, **kwargs: "".join(map(chr, tokens))))
        model = SimpleNamespace(generate=Mock())
        lm = SimpleNamespace(tokenizer=tok, model=SimpleNamespace(model=model),
                             device="cpu", max_length=2048, vocab=SimpleNamespace(eos=1, pad=0),
                             tok_encode=Mock(return_value=[9] * 510))
        return lm, model

    def test_streams_newlines_skips_eos_and_leaves_no_context_overflow(self):
        lm, model = self.fixture()
        chunks = []

        class Streamer:
            def __init__(self, decoder, *, skip_prompt, skip_special_tokens):
                assert skip_prompt and skip_special_tokens
                self.decoder = decoder

            def put(self, ids):
                chunks.append(self.decoder.decode(ids, skip_special_tokens=True))

        def generate(tokens, **kw):
            self.assertEqual((len(tokens), len(tokens[0])), (1, 510))
            self.assertEqual((kw["temperature"], kw["top_p"], kw["top_k"]), (0.7, 0.9, 0))
            self.assertTrue(kw["do_sample"])
            self.assertEqual(kw["max_new_tokens"], 2)
            self.assertEqual((kw["eos_token_id"], kw["pad_token_id"], kw["suppress_tokens"]), (1, 0, [0]))
            kw["streamer"].put(ord("\n"))
            kw["streamer"].put([ord("A"), 1])
            return {(0, -1): kw["eos_token_id"]}

        model.generate.side_effect = generate
        torch = ModuleType("torch")
        torch.tensor = lambda ids, **kw: ids
        torch.ones_like = lambda tokens: [[1] * len(row) for row in tokens]
        torch.long = int
        torch.bfloat16 = object()
        torch.inference_mode = nullcontext
        torch.autocast = lambda device, dtype: nullcontext()
        transformers = ModuleType("transformers")
        transformers.TextStreamer = Streamer
        with patch.dict(sys.modules, torch=torch, transformers=transformers):
            self.assertEqual(sample(lm, " Hello ", 256, 512), "eos")
            model.generate.side_effect = None
            model.generate.return_value = {(0, -1): ord("A")}
            self.assertEqual(sample(lm, "Hello", 1, 512), "limit")
        lm.tok_encode.assert_called_with("Question: Hello\nAnswer:")
        self.assertEqual(chunks, ["\n", "A"])

    def test_cli_uses_stock_cpu_loader_for_one_child(self):
        package = ModuleType("experiments")
        arc = ModuleType("experiments.t1_arc_free")
        arc.WINDOW512_FITS = ("qa2-window512", "chat-qa2-window512", "chat1m-window512")
        arc.WINDOW512_CONTEXT = 512
        arc.REPLY_PLANS = dict.fromkeys(arc.WINDOW512_FITS[:2], "t1-chat-qa2-window512-v1")
        arc.REPLY_PLANS["chat1m-window512"] = "t1-chat1m-window512-v1"
        stock = ModuleType("experiments.t1_likelihood")
        lm = object()
        stock.load = Mock(return_value=(lm, {"child": {"adaptation": {"context": 512}}}))
        argv = ["t1_one_turn", "--engine", "engine", "--checkpoint", "parent", "--tokenizer", "pyra",
                "--child", "reply.pt", "--reply-arm", "chat-qa2-window512",
                "--reply-input-pin", "b" * 64, "--message", "Hi"]
        with (patch.dict(sys.modules, {"experiments": package, arc.__name__: arc, stock.__name__: stock}),
              patch.object(sys, "argv", argv), patch("t1_one_turn.sample", return_value="eos") as draw):
            main()
        args, engine = stock.load.call_args.args
        self.assertIsNone(engine)
        self.assertEqual((args.step, args.branch, args.smoke, args.batch_size), (15872, "span2048", True, 1))
        self.assertEqual((args.reply_arm, args.reply_input, args.reply_input_pin),
                         ("chat-qa2-window512", "t1-chat-qa2-window512-v1", "b" * 64))
        draw.assert_called_once_with(lm, "Hi", 256, 512)
        argv[argv.index("--reply-arm") + 1] = "chat1m-window512"
        with (patch.dict(sys.modules, {"experiments": package, arc.__name__: arc, stock.__name__: stock}),
              patch.object(sys, "argv", argv), patch("t1_one_turn.sample", return_value="eos")):
            main()
        self.assertEqual(stock.load.call_args.args[0].reply_input, "t1-chat1m-window512-v1")

    def test_rejects_replies_without_room_or_input(self):
        lm, _ = self.fixture()
        with self.assertRaisesRegex(ValueError, "positive"):
            prepare(lm, "", 12, 512)
        lm.tok_encode.return_value = [9] * 512
        with self.assertRaisesRegex(ValueError, "leave room"):
            prepare(lm, "Hello", 12, 512)


if __name__ == "__main__":
    unittest.main(verbosity=2)
