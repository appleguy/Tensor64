import unittest

import guard


def tagged(op, tag, index):
    return f'  {op} ## L:{index} | 1 | @Barrier({tag}) work; ## Barrier: 0x1'


class Guard(unittest.TestCase):
    def test_directional_barrier_is_not_shared_ordering(self):
        lines = ["f: ## Regs: $v01", tagged("vmulf", '"sum"', 1),
                 tagged("vmacf", '"sum", before', 2)]
        with self.assertRaisesRegex(ValueError, "shared strict"):
            guard.check("\n".join(lines))

    def test_branch_join_checks_each_reaching_initializer(self):
        lines = ["f: ## Regs: $v01", tagged("vmudh", '"first"', 1),
                 "  beqz t0, join", "  nop", tagged("vmudh", '"second"', 2), "join:",
                 tagged("vmadh", '"second"', 3)]
        with self.assertRaisesRegex(ValueError, "line 1"):
            guard.check("\n".join(lines))

    def test_high_accumulator_chain_ignores_irrelevant_low_write(self):
        lines = ["f: ## Regs: $v01", tagged("vmudh", '"sum"', 1), "  vand",
                 tagged("vmadh", '"sum"', 2), tagged("vsar $v01, COP2_ACC_HI", '"sum"', 3)]
        guard.check("\n".join(lines))
        lines[-1] = lines[-1].replace("ACC_HI", "ACC_LO")
        with self.assertRaisesRegex(ValueError, "shared strict"):
            guard.check("\n".join(lines))
