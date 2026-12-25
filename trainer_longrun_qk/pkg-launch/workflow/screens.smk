"""Prepare fresh matched RTX 3070 screen arms and operator inputs. CPU only."""
from pathlib import Path
import sys

package = Path(workflow.basedir).resolve().parent
sys.path.insert(0, str(package))
from training.screen_recipe import Screens

screens = Screens(**config)
base = Path(screens.base)

rule all:
    input:
        screens.outputs

rule prepare:
    input:
        str(base / "resolved.json"), str(base / "model.keras.json")
    output:
        screens.outputs
    run:
        screens.prepare(Path.cwd())
