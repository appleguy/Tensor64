import contextlib
import csv
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from score_run import main, receipt, score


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
