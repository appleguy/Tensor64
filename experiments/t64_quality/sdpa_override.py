"""Optional process-wide CUDA SDPA backend selection for parity experiments."""

_BACKENDS = {
    "flash": "flash",
    "efficient": "mem_efficient",
    "math": "math",
    "cudnn": "cudnn",
}


def parse_sdpa_override(value):
    """Return an explicit backend or None for unmodified PyTorch defaults."""
    if value is None or value == "default":
        return None
    if value not in _BACKENDS:
        raise ValueError("T64_SDPA_BACKEND must be default, efficient, flash, math, or cudnn")
    return value


def apply_sdpa_override(value, cuda_backend):
    """Set only the requested backend, failing closed if the API is missing."""
    selected = parse_sdpa_override(value)
    if selected is None:
        return None
    setters = {name: getattr(cuda_backend, "enable_" + suffix + "_sdp", None)
               for name, suffix in _BACKENDS.items()}
    if setters[selected] is None:
        raise ValueError("T64_SDPA_BACKEND=" + selected + " is unsupported by this PyTorch")
    for name, setter in setters.items():
        if setter is not None:
            setter(name == selected)
    return selected
