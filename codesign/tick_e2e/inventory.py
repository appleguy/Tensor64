"""G3 per-layer transfer geometry; no timing or heap allocation inference."""
from dataclasses import dataclass

from codesign.event_sim.g3_runtime import GROUP_BYTES, LAYERS_PER_GROUP

SOURCE = "codesign/event_sim/g3_runtime.py:GROUP_BYTES"


@dataclass(frozen=True)
class Quantity:
    value: int
    unit: str
    evidence_class: str
    source: str
    calibration_domain: str | None = None
    uncertainty: str | None = None

    def __post_init__(self):
        if type(self.value) is not int or self.value < 0:
            raise ValueError("quantity must be a nonnegative integer")
        if not all(isinstance(x, str) and x.strip() for x in (self.unit, self.evidence_class, self.source)):
            raise ValueError("quantity requires unit, evidence class and source")


@dataclass(frozen=True)
class Transfer:
    id: str
    size: Quantity


def g3_layer_inventory(groups: int, layers_per_group: int) -> tuple[Transfer, ...]:
    """G3 layer geometry repeated at a new layer count, with two visits reused.

    This describes logical phase traffic only, not full model storage or timing.
    """
    if any(type(x) is not int or x <= 0 for x in (groups, layers_per_group)):
        raise ValueError("group and layer counts must be positive integers")
    if any(v % LAYERS_PER_GROUP for v in GROUP_BYTES.values()):
        raise ValueError("source group geometry cannot be divided into layers")
    shared = sum(GROUP_BYTES[k] for k in ("attention", "shared_ffn", "norm_step")) // LAYERS_PER_GROUP
    expert = GROUP_BYTES["selected_expert"] // LAYERS_PER_GROUP
    return tuple(Transfer(f"group{g}.layer{l}.{phase}",
                          Quantity(size, "byte", "SIM-TICK", SOURCE))
                 for g in range(groups) for l in range(layers_per_group)
                 for phase, size in (("shared", shared), ("expert", expert)))


@dataclass(frozen=True)
class LayerComponent:
    """Logical selected-route component, not an inventory of all experts."""
    id: str
    phase: str
    size: Quantity


@dataclass(frozen=True)
class G3Inventory:
    components: tuple[LayerComponent, ...]
    transfers: tuple[Transfer, ...]


def compile_g3_inventory(groups: int, layers_per_group: int, visits: int) -> G3Inventory:
    """Expand G3's per-layer source geometry without claiming timing or packing.

    Only the source's two-visit reuse contract is represented. Selected-expert
    bytes are per route, not an enumeration of all expert backing assets.
    """
    if type(visits) is not int or visits != 2:
        raise ValueError("unsupported G3 visit reuse contract")
    transfers = g3_layer_inventory(groups, layers_per_group)
    phase_for = {'attention': 'shared', 'shared_ffn': 'shared',
                 'norm_step': 'shared', 'selected_expert': 'expert'}
    components = tuple(
        LayerComponent(f'group{g}.layer{layer}.{name}', phase_for[name],
                       Quantity(value // LAYERS_PER_GROUP, 'byte', 'SIM-TICK', SOURCE))
        for g in range(groups) for layer in range(layers_per_group)
        for name, value in GROUP_BYTES.items()
    )
    # Keep component reconciliation local to each phase; a matching grand
    # total alone would not detect a shared/expert accounting swap.
    counts = {t.id: 0 for t in transfers}
    for component in components:
        layer_id = component.id.rsplit('.', 1)[0]
        counts[f'{layer_id}.{component.phase}'] += component.size.value
    if any(counts[t.id] != t.size.value for t in transfers):
        raise ValueError('component and transfer bytes disagree')
    return G3Inventory(components, transfers)
