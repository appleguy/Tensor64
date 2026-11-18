"""Run the host differential test for the decoder's SD chunk planner."""
from pathlib import Path
import subprocess


def test_falcon_sd_read_plan(tmp_path):
    source = Path(__file__).resolve().parents[1] / "benchmarks/n64/test_falcon_sd_read_plan.c"
    executable = tmp_path / "test_falcon_sd_read_plan"
    subprocess.run(
        ["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", str(source), "-o", str(executable)],
        check=True,
    )
    subprocess.run([str(executable)], check=True)
