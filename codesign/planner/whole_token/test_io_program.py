import unittest
from prices import CardPrice, TransferPrice, priced_banks
from io_program import run_program


class OutputProgramTest(unittest.TestCase):
    def test_two_dependent_passes_and_counted_starts(self):
        jobs = [
            dict(id="scan", resource="RSP", work_us=100),
            dict(id="short0", resource="PI", bytes=500, starts=2, pi_class="rows", after=["scan"]),
            dict(id="short1", resource="PI", bytes=500, starts=2, pi_class="rows"),
            dict(id="rank0", resource="RSP", work_us=30, after=["short0"]),
            dict(id="rank1", resource="RSP", work_us=30, after=["short1"]),
            dict(id="rows", resource="PI", bytes=1000, starts=1, pi_class="rows", after=["rank1"]),
        ]
        end, work, transfers = run_program(jobs, lambda k: TransferPrice(50, 5, 2, None))
        self.assertEqual([t[0] for t in transfers], [100, 112, 124, 136, 182])
        self.assertEqual(work, dict(CPU=0, RSP=160, PI=65, SD=0))
        self.assertEqual(end, 207)

    def test_sd_service_changes_when_either_transfer_crosses_a_bank(self):
        jobs = [
            dict(id="pi", resource="PI", bytes=1024, starts=1, pi_class="default",
                 cart_address=512),
            dict(id="sd", resource="SD", bytes=1024, starts=1, sd_class="default",
                 cart_address=512, bank_mask=1024, bank_samples=[8, 16, 10],
                 bank_pi_from=["pi"]),
        ]
        stop, work, _ = run_program(jobs, lambda _: TransferPrice(64, 0, 0, None),
                                    sd_price=lambda _: CardPrice(64, 0, 0))
        # Half the first SD sector is written in 8 us of same-bank PI.
        # The other half takes 5 us across banks. The second sector
        # uses 3 us at the same-bank rate and finishes with PI quiet.
        self.assertEqual(work["SD"], 22.5)
        self.assertEqual(stop, 22.5)

    def test_shared_profile_allows_quiet_and_small_command_service(self):
        pi = dict(id="pi", resource="PI", bytes=512, starts=1, pi_class="default",
                  cart_address=0)
        card = dict(id="sd",resource="SD",bytes=512,starts=1,sd_class="default",
                    bank_class="probe",bank_pi_from=["pi"],cart_address=0)
        machine = dict(sd_bank_overlap=dict(probe=dict(source="fixture",bank_mask=1024,
            idle_us_sector=8,same_us_sector=16,other_us_sector=10,
            small_same_bank=dict(max_pi_bytes=512,us_per_sector=12))))
        pi_price = lambda _: TransferPrice(32,0,0,None)
        sd_price = lambda _: CardPrice(32,0,0)
        _, work, _ = run_program([pi,priced_banks(card,machine)],pi_price,sd_price=sd_price)
        self.assertEqual(work["SD"],12)
        quiet = priced_banks(dict(card,bank_pi_from=[]),machine)
        _, work, _ = run_program([quiet],pi_price,sd_price=sd_price)
        self.assertEqual(work["SD"],8)
