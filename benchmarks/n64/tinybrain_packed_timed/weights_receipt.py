"""The changing-weight receipt uses the binder ledger and its own witnesses."""
import sys


def validate(lines, *, physical=True):
    if "tinybrain_bound_log" in sys.modules:
        return sys.modules["tinybrain_bound_log"].validate(lines, physical=physical, weights=True)
    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path
    spec = spec_from_file_location("bound_receipt", Path(__file__).with_name("bound_receipt.py"))
    bound = module_from_spec(spec)
    spec.loader.exec_module(bound)
    return bound.validate(lines, physical=physical, weights=True)
