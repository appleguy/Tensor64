"""These suites check tools against recordings made before PWD0, so they name the recorded bus rates.
The default itself is checked without this setting in test_pwd0.py."""
import os

os.environ.setdefault("T64_BUS_REPLAY", "recorded")
