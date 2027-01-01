import contextlib
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import score_run
from score_run import later_mean, main, receipt, score


LOG = """timestamp TBDS,PHASE,i=0,ticks=46875
TBDS,PHASE,i=1,ticks=468750
TBDS,PHASE,i=2,ticks=234375
TBDS,PHASE,i=3,ticks=281250
TBDS,OP,i=1,op=1,wall=46875
TBDS,OP,i=1,op=2,wall=46875
TBDS,OP,i=1,op=3,wall=46875
TBDS,OP,i=1,op=4,wall=46875
TBDS,OP,i=1,op=5,wall=46875
TBDS,OP,i=1,op=6,wall=46875
TBDS,OP,i=1,op=7,wall=46875
TBDS,OP,i=1,op=8,wall=46875
TBDS,OP,i=1,op=9,wall=46875
TBDS,OP,i=1,op=10,wall=46875
TBDS,WAVE,i=1,l=0,next=01,fan=31
TBDS,WAVEQ,i=1,busy=281250,gap=46875,card=46875,landing=46875,wait=46875,step=46875
TBDS,CPU,i=1,op=2,cb=928492
TBDS,CPU,i=2,ticks=93750
TBDS,IDS,total=1078125
TBDS,END,prompt=4,steps=2,stop=1,bad=0,drain=1,release=1
"""


def span(resource, phase, kind, cause, duration, window="token:1"):
    return dict(resource=resource, phase=phase, kind=kind, cause=cause, window=window,
                duration_ns=duration*1_000_000)


class ScoreRunTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    def make_run(self, name, hour, log=LOG, prompt_id=None):
        path = self.base / name
        path.mkdir()
        (path / "capture.json").write_text(json.dumps(dict(
            target="sample-build", status="complete",
            started_utc=f"2025-12-31T{hour:02d}:00:00+00:00")))
        (path / "usb.log").write_text(log)
        if prompt_id:
            (path / "ground.json").write_text(json.dumps(dict(prompt_id=prompt_id)))
        return path

    def forecast(self, path, **override):
        document = dict(schema="ground.forecast.v1", mode="prospective",
                        made_at="2025-12-31T09:00:00+00:00", build="sample-build",
                        prompt=dict(tokens=4, fans=["31"]),
                        prediction=dict(spans=[
                            span("wall", "all", "wall", "elapsed", 11),
                            span("wall", "dense", "wall", "elapsed", 8),
                            span("pi", "service", "service", "other clock", 40),
                            span("pi", "all", "service", "guest_queue_busy", 5),
                            span("rdram", "all", "wait", "guest_landing_wait", 2),
                        ]))
        document.update(override)
        path.write_text(json.dumps(document))
        age = 1767000000  # Earlier than both the embedded timestamp and capture start.
        os.utime(path, (age, age))

    def rows(self):
        with (self.base / "run-scores.tsv").open() as stream:
            return list(csv.DictReader(stream, delimiter="\t"))

    def test_receipt_keeps_scope_and_units(self):
        run = receipt(LOG)
        first = run["tokens"][1]
        self.assertEqual((first["wall"], first["busy"], first["step"]), (10, 6, 1))
        self.assertEqual((first["dense"], first["experts"], first["output"]), (4, 4, 2))
        self.assertNotIn("cpu", first)
        self.assertEqual(first["cpu_upper"], 9)
        self.assertEqual(run["tokens"][2]["cpu"], 2)
        self.assertEqual(run["reply"], 23)
        self.assertEqual(receipt("T 0 55 0 1234 456.3\nS,err=none")["tokens"][1]["wall"], 456.3)
        self.assertFalse(receipt(LOG.replace("release=1","release=0"))["complete"])

    def test_pre_run_forecast_matches_build_prompt_and_exact_counter(self):
        directory = self.make_run("score-me", 10)
        forecasts = self.base / "forecasts"
        forecasts.mkdir()
        path = forecasts / "sample-build.json"
        self.forecast(path)
        previous = path.read_bytes(), path.stat().st_mtime_ns
        lines = score(directory, self.base)
        self.assertIn("First dense +4.00", next(line for line in lines if "First dense +" in line))
        self.assertEqual(previous, (path.read_bytes(), path.stat().st_mtime_ns))
        row, = self.rows()
        self.assertEqual(row["later_mean_ms"], "5.5")
        self.assertEqual(row["reply_ms"], "23.0")
        self.assertEqual(json.loads(row["errors_ms_json"]), {
            "1:wall": [1,1], "1:dense": [4,4], "1:busy": [-1,-1], "1:landing": [1,1]})
        self.assertLessEqual(len(lines), 12)

    def test_missing_late_and_wrong_prompt_forecasts_still_store_measurements(self):
        for name, overrides in (("late", {"made_at": "2025-12-31T10:00:00+00:00"}),
                                ("wrong-build", {"build": "another"}),
                                ("wrong-prompt", {"prompt": dict(tokens=4, fans=["21"])}),
                                ("backtest", {"mode": "backtest"}),
                                ("backdated", {})):
            directory = self.make_run(name, 10)
            path = directory / "forecast.json"
            self.forecast(path, **overrides)
            if name == "backdated":
                os.utime(path, (1767204000, 1767204000))
            self.assertIn("No forecast", score(directory, self.base))
        broken = self.make_run("broken", 10)
        malformed = broken / "forecast.json"
        malformed.write_text("{")
        os.utime(malformed, (1767000000,1767000000))
        self.assertIn("No forecast", score(broken, self.base))
        self.assertEqual(len(self.rows()), 6)

    def test_timing_versions_never_mix(self):
        old = "SC64,AT,x=1\n"
        new = "SC64,TIMING,version=console-1\nSC64,AT,x=1\n"
        self.assertEqual([score_run.timing_version(x) for x in ("TBDS,PHASE,i=1,ticks=5\n", old, new)],
                         [None, "old", "console-1"])
        with self.assertRaises(ValueError):
            score_run.check_timing_versions("old", "console-1")
        score_run.check_timing_versions(None, "console-1")
        row = dict(prompt="p", status="complete", started_utc="2026-12-31T01:00:00+00:00")
        now = dict(row, run="now", started_utc="2026-12-31T03:00:00+00:00", timing_version="console-1")
        rows = [dict(row, run="same", timing_version="console-1"),
                dict(row, run="other", started_utc="2026-12-31T02:00:00+00:00", timing_version="old")]
        self.assertEqual(score_run.prior_row(rows, now, None, None)["run"], "same")

    def test_emulated_builds_refuse_what_the_console_must_decide(self):
        def log(version="console-2", extra=" card_mhz=133", first=468750):
            return f"SC64,TIMING,version={version}{extra}\n" + LOG.replace("i=1,ticks=468750", f"i=1,ticks={first}")
        compare = score_run.compare_emulated
        near, far = log(first=468750-9*46875), log(first=468750+13*46875)
        self.assertIn("First token -9.00 (console decides)", compare(near, log()))
        self.assertIn("First token +13.00", compare(far, log()))
        slow = log(extra=" card_mhz=100")
        for new, old, options, message in (
                (slow, log(), {}, "card clocks differ"),
                (log(extra=""), log(), {}, "card clock unknown"),
                (log(), log(), dict(clocks=(100, 133)), "the log says 133"),
                (log("console-1"), log("console-1"), {}, "has not passed"),
                (log("words-only"), log("words-only"), {}, "has not passed"),
                (log(), log("console-1"), {}, "incompatible"),
                (LOG, log(), {}, "not a console log"),
                (log(), log().replace("prompt=4", "prompt=5"), {}, "same known prompt"),
                (log(), log().replace("bad=0", "bad=1"), {}, "must be complete")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                compare(new, old, **options)
        self.assertEqual(len(compare(log(extra=""), log(extra=""), clocks=(133, 133))), 4)

    def test_receipt_refuses_words_only(self):
        with self.assertRaisesRegex(ValueError, "words-only"):
            receipt("SC64,TIMING,version=words-only\n" + LOG)

    def test_handover_names_slower_steps_on_any_one_version(self):
        text = "SC64,TIMING,version=console-1 card_mhz=133\n" + LOG
        rows = [row for row in LOG.splitlines() if ",OP," in row and "i=1," in row]
        ticks = int(rows[0].split("wall=")[1].split(",")[0])
        for extra, flagged in ((2*46875, True), (-2*46875, False), (4687, False)):
            slower = text.replace(rows[0], rows[0].replace(f"wall={ticks}", f"wall={ticks+extra}"))
            lines = score_run.compare_emulated(slower, text, handover=True)
            self.assertIn("Not a forecast", lines[0])
            self.assertEqual(any("SLOWER" in line for line in lines), flagged)
        with self.assertRaisesRegex(ValueError, "incompatible"):
            score_run.compare_emulated(text, text.replace("console-1", "console-2"), handover=True)

    def test_nearest_earlier_prompt_and_idempotent_cli(self):
        first = self.make_run("old", 10)
        second = self.make_run("nearest", 12, LOG.replace("gap=46875","gap=93750"))
        future = self.make_run("future", 14)
        another = self.make_run("not-this-prompt", 13, LOG.replace("fan=31","fan=12"))
        for prior in (first, second, future, another):
            score(prior, self.base)
        current = self.make_run("current", 13)
        table = self.base / "run-scores.tsv"
        for _ in range(2):
            output = io.StringIO()
            with patch("sys.argv", ["score_run.py", str(current), "--table", str(table)]):
                with contextlib.redirect_stdout(output):
                    main()
            self.assertIn("First vs nearest", output.getvalue())
            self.assertIn("PI gap -1.00", output.getvalue())
        self.assertEqual(len(self.rows()), 5)


    def test_nearest_can_come_from_queue_before_any_backfill(self):
        older = self.make_run("scored", 10)
        score(older, self.base)
        self.make_run("archive", 11)
        self.make_run("other", 12, LOG.replace("fan=31","fan=12"))
        current = self.make_run("current", 13)
        index = self.base / "queue.tsv"
        index.write_text("time\trun\tstatus\n"
                         "2025-12-31T11:01:00+00:00\tarchive\tcomplete\n"
                         "2025-12-31T12:01:00+00:00\tother\tcomplete\n")
        lines = score(current, self.base, queue_results=index)
        self.assertTrue(any("First vs archive" in line for line in lines))
        self.assertEqual(len(self.rows()), 2)

    def test_long_reply_counts_phase_and_queue_in_their_own_windows(self):
        for steps in (36, 59):
            with self.subTest(steps=steps):
                n = steps-10
                lines = [f"TBDS,PHASE,i={i},ticks={10*46875}" for i in range(1, 11)]
                lines += [f"TBDS,WAVEQ,i={i},busy={4*46875},wait=46875,irqs=2"
                          for i in range(1, 12)]
                lines += [
                    f"TBDS,PHASE,i=11,ticks={n*20*46875}",
                    f"TBDS,PHASE,i=12,ticks={30*46875}",
                    f"TBDS,WAVEQ,i=12,busy={n*8*46875},wait={n*2*46875},irqs={n*3}",
                    "TBDS,OP,i=11,op=3,wall=46875",
                    f"TBDS,OP,i=12,op=3,wall={n*2*46875}",
                    f"TBDS,REPLY,steps={steps}",
                    f"TBDS,END,prompt=14,steps={steps},bad=0,drain=1,release=1",
                ]
                log = "\n".join(lines)
                parsed = receipt(log)
                tokens = parsed["tokens"]
                self.assertNotIn("wall", tokens[11])
                self.assertNotIn("busy", tokens[steps+1])
                self.assertEqual(tokens[steps+1]["wall"], 30)
                self.assertEqual(tokens[11]["busy"], 4)
                self.assertEqual(tokens[11]["operators"][3], 1)
                self.assertEqual(tokens["tail"]["operators"][3], n*2)
                self.assertEqual(tokens["tail"]["counts"]["irqs"], n*3)
                self.assertEqual(tokens["tail"]["phase_first"], 11)
                self.assertEqual(tokens["tail"]["queue_first"], 12)
                self.assertEqual(later_mean(tokens, "busy"), (40+n*8)/steps)
                self.assertEqual(later_mean(tokens, "wall", steady=True), 10)
                self.assertAlmostEqual(later_mean(tokens, "wall"), (90+n*20+30)/steps)
                directory = self.make_run(f"long-{steps}", 10, log)
                report = score(directory, self.base)
                self.assertIn(f"over {steps} tokens", report[0])
                self.assertTrue(any(f"Tail queue mean over {n} tokens" in line for line in report))
                self.assertLessEqual(len(report), 12)
        self.assertEqual([int(row["later_count"]) for row in self.rows()], [36, 59])

    def test_reply_at_last_slot_keeps_individual_measurements(self):
        phases = [f"TBDS,PHASE,i={i},ticks=46875" for i in range(1, 13)]
        log = "\n".join(phases + [
            "TBDS,WAVEQ,i=12,busy=46875,wait=0,irqs=2",
            "TBDS,REPLY,steps=11",
            "TBDS,END,prompt=14,steps=11,bad=0,drain=1,release=1",
        ])
        tokens = receipt(log)["tokens"]
        self.assertNotIn("tail", tokens)
        self.assertEqual(tokens[11]["wall"], 1)
        self.assertEqual(tokens[12]["busy"], 1)
