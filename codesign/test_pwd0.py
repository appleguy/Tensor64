"""Every tool's stock cartridge bus setting is PWD0. Runs without the replay setting, in a clean process."""
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

REPO = Path(__file__).resolve().parents[1]
FLOOR = json.loads((REPO / "codesign/pwd0.json").read_text())["floor_MBps"] * 1e6

# module, expression for its stock rate in bytes a second
RATES = [
    ("codesign.event_sim.checkpoint_tick", "m.CURRENT_PI_BYTES_PER_SECOND"),
    ("codesign.event_sim.multi_position_v1", "m.CHAMPION_PI_PIPELINE_BYTES_PER_SEC"),
    ("codesign.event_sim.head_scan_price", "m.Q1_PI_RATE"),
    ("codesign.event_sim.g3_sim", "m.PI_BPS"),
    ("codesign.event_sim.recurrent_schedule", "m.PI_BPS"),
    ("codesign.event_sim.pebble_25m_tick", "min(m.PI_IDLE_Bps, m.PI_CPU_Bps, m.PI_SPDMA_Bps)"),
    ("codesign.capacity_1000.model", "46875000 / m.PI_SLOPE"),
    ("codesign.tick_e2e.analyze_path_2toks", "46875000 / m.PI_SLOPE"),
    ("codesign.tick_e2e.service_catalog", "65536 * 46875000 / m.pi_v2_ticks(65536)"),
    ("codesign.simulate_architectures", "46875000 / m.PI_TICKS_PER_BYTE"),
    ("codesign.simulate_512mb_architectures", "46875000 / m.PI_TICKS_PER_BYTE"),
    ("codesign.tools.capacity_candidates_v1", "m.PWD5_B_PER_MS * 1000"),
    ("codesign.tools.resource_codesign_sweep_v1", "m.PWD5_B_PER_MS * 1000"),
    ("codesign.tools.hf_real_checkpoint_shape_rooflines_v1", "m.PI_BPS"),
    ("codesign.tools.recalibrated_simulator_v2", "m.PI_PWD5_RATE_MB_S * 1e6"),
    ("codesign.tools.x5v4_phase_model_v1", "m.PI_BYTES_PER_MS * 1000"),
    ("codesign.tools.rdram_floorplan_visualizer", "m.PI_TRANSFER_RATE_MB_S * 1e6"),
    ("codesign.tools.real_checkpoint_execution_plan_v1", "m.PHYSICAL_PI_BYTES_PER_S"),
    ("codesign.poc_512mb_tri_engine", "m.PI_BUS_EFFECTIVE_MB_S * 1e6"),
    ("codesign.pi_bytes_750.ledger", "m.PI_MB_S * 1e6"),
    ("codesign.event_sim.projection_tick", "m.PI_MB_S * 1e6"),
    ("codesign.event_sim.image_c_sd", "m.IMAGE_C_PI_MB_S * 1e6"),
    ("codesign.event_sim.v6_rate_frontier", "m.PI_MB_S * 1e6"),
    ("scripts.tiny_n64_sizing", "m.PI_STEADY"),
]
PROBE = """
import importlib, json, sys
out = {}
for name, rate in json.loads(sys.argv[1]):
    try:
        m = importlib.import_module(name)
        out[name] = float(eval(rate))
    except Exception as e:
        out[name] = f"{type(e).__name__}: {e}"
print(json.dumps(out))
"""


def clean(code, *args, **extra):
    env = {k: v for k, v in os.environ.items() if k != "T64_BUS_REPLAY"} | {"PYTHONPATH": str(REPO)} | extra
    return subprocess.run([sys.executable, "-B", "-c", code, *args], cwd=REPO, env=env, text=True, capture_output=True)


class Default(unittest.TestCase):
    def test_every_stock_rate_is_pwd0(self):
        run = clean(PROBE, json.dumps(RATES))
        self.assertEqual(run.returncode, 0, run.stderr)
        rates = json.loads(run.stdout.splitlines()[-1])
        slow = {k: v for k, v in rates.items() if not isinstance(v, float) or v < FLOOR}
        self.assertEqual(slow, {})

    def test_an_old_rate_needs_its_name(self):
        code = "from codesign import pwd0; print(pwd0.rate('pwd5'))"
        self.assertGreater(float(clean(code).stdout), FLOOR)
        self.assertAlmostEqual(float(clean(code, T64_BUS_REPLAY="pwd5").stdout), 14_763_072)
        self.assertGreater(float(clean(code, T64_BUS_REPLAY="pwd4").stdout), FLOOR)
        self.assertNotEqual(clean(code, T64_BUS_REPLAY="slow").returncode, 0)

    def test_planner_refuses_a_slower_bus(self):
        code = """
import sys; sys.path.insert(0, 'codesign/planner/whole_token')
from prices import PriceTable
class P: rate_MBps = 19.5
PriceTable('old build')['weights'] = P
try: PriceTable()['weights'] = P
except ValueError: print('refused')
"""
        run = clean(code)
        self.assertEqual(run.stdout.strip(), "refused", run.stderr)

    def test_no_new_slow_default(self):
        """No bus-named constant, function default or command-line default may hold a slower literal."""
        recorded = {"codesign/event_sim/pebble_25m_tick.py EMU_PI_BPS"}  # what an old emulator run showed
        unit = ("BPS", "RATE", "MB_S", "MBPS", "BYTES_PER_S")
        found = []
        for path in sorted((REPO / "codesign").rglob("*.py")):
            if path.name.startswith("test_") or "candidates" in path.parts:
                continue
            try:
                tree = ast.parse(path.read_text())
            except SyntaxError:
                continue
            pairs = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    pairs += [(getattr(t, "id", ""), node.value) for t in node.targets]
                elif isinstance(node, ast.AnnAssign) and node.value is not None:
                    pairs.append((getattr(node.target, "id", ""), node.value))
                elif isinstance(node, (ast.FunctionDef, ast.Lambda)):
                    a = node.args
                    named = a.posonlyargs + a.args
                    pairs += [(x.arg, d) for x, d in zip(named[len(named) - len(a.defaults):], a.defaults)]
                    pairs += [(x.arg, d) for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]
                elif isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument" and node.args:
                    flag = getattr(node.args[0], "value", "")
                    pairs += [(str(flag).strip("-").replace("-", "_"), k.value) for k in node.keywords if k.arg == "default"]
            for name, value in pairs:
                name = name.upper()
                if not isinstance(value, ast.Constant) or type(value.value) not in (int, float):
                    continue
                bus = name.startswith(("PI_", "BUS_", "PWD")) or "_PI_" in name
                rate = value.value if value.value > 1000 else value.value * 1e6
                key = f"{path.relative_to(REPO)} {name}"
                if bus and any(u in name for u in unit) and 4e6 < rate < FLOOR and key not in recorded:
                    found.append(f"{key}={value.value} line {value.lineno}")
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
