"""Price by the same sector for shifted K144 reads, retaining the head prior."""
from dataclasses import dataclass
import unittest

from .v6_sector_service import by_sector
from .v6_schedule import K144


@dataclass(frozen=True)
class Donor:
    dat: tuple = tuple(range(40))
    gaps: tuple = tuple(range(100,140))


class SectorServiceTests(unittest.TestCase):
    def test_only_matching_lengths_and_offsets_move(self):
        before = Donor()
        self.assertEqual(by_sector(before,(0,0,0,0)), before)
        for depth in range(5):
            result = by_sector(before,(depth,)*4)
            for base in range(0,40,10):
                self.assertEqual(result.dat[base], before.dat[base])
                for j in range(1,10-depth):
                    donor = result.dat[base+j]
                    self.assertEqual(sum(K144[:j])+256*depth,sum(K144[:donor-base]))
                    self.assertEqual(K144[j],K144[donor-base])
            self.assertIs(result.gaps,before.gaps)
        self.assertEqual(before.dat,tuple(range(40)))

    def test_rank_and_sector_are_independent(self):
        data = by_sector(Donor(),(4,3,2,0)).dat
        self.assertEqual(data[:6],(0,5,6,7,8,9))
        self.assertEqual(data[10:17],(10,14,15,16,17,18,19))
        self.assertEqual(data[20:28],(20,23,24,25,26,27,28,29))
        self.assertEqual(data[30:],tuple(range(30,40)))

    def test_no_guessed_complete_coverage(self):
        for depths in ((10,0,0,0),(0,-1,0,0),(1,2,3),(2,2,0,1.5)):
            with self.assertRaises(ValueError):
                by_sector(Donor(),depths)
        with self.assertRaises(ValueError):
            by_sector(Donor((1,)*39),(1,1,0,0))

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.14.9
