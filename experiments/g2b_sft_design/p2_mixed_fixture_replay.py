"""CPU fixture bridge from a P2 token store to existing synthetic chat.

The input fixture still supplies synthetic chat and the DEV fixture. This
bridge is stable-phase only, CPU-fixture only, and not source qualification.
"""
from experiments.g2b_sft_design.mapped_fixture_replay import MappedFixtureReplay
from experiments.g2b_sft_design.p2_general_replay import P2GeneralReplay


class P2MixedFixtureReplay(MappedFixtureReplay):
    def __init__(self, train, dev, tokenizer, seq_len, *, store, **kwargs):
        super().__init__(train, dev, tokenizer, seq_len, **kwargs)
        self.p2 = P2GeneralReplay(store, seq_len, train["manifest_sha256"],
                                  seed=kwargs.get("seed", 1996), left_len=self.left_len)

    def transition(self, phase, train, dev, tokenizer):
        raise RuntimeError("P2 mixed CPU fixture does not implement phase transitions")

    def _draw(self, kind):
        if kind != "general":
            return super()._draw(kind)
        if not self.p2.pool.remaining:
            return None
        row = self.p2.draw()
        self.ledger.consume_indexed_general(
            phase=self.phase, record_id=row["doc_id"], source_id=row["source"], role="TRAIN",
            content_sha256=row["original_sha256"], pool=self.p2.pool,
            ordinal=row["ordinal"], document=row["document"])
        count = row["stop"] - row["start"]
        return {"x": row["x"][:count].tolist(), "y": row["y"][:count].tolist(),
                "left": row["left"].tolist(), "key": f'p2:{row["ordinal"]}'}

    def state(self):
        state = super().state()
        p2_state = self.p2.state()
        p2_state["pool"]["exposures"] = p2_state["pool"]["exposures"].tobytes()
        p2_state["pool"]["active"] = p2_state["pool"]["active"].astype("<u4", copy=False).tobytes()
        state["p2_general"] = p2_state
        return state

    def set_state(self, state):
        import numpy as np
        if "p2_general" not in state:
            raise ValueError("fixture checkpoint lacks P2 replay state")
        p2_state = dict(state["p2_general"])
        p2_state["pool"] = dict(p2_state["pool"])
        pool = p2_state["pool"]
        pool["exposures"] = np.frombuffer(pool["exposures"], dtype=np.uint8).copy()
        pool["active"] = np.frombuffer(pool["active"], dtype="<u4").astype(np.uint32, copy=True)
        self.p2.set_state(p2_state)
        super().set_state(state)
        if self.ledger.counts["stable"]["general"] != self.p2.consumed_targets():
            raise ValueError("P2 replay exposures disagree with fixture ledger")
