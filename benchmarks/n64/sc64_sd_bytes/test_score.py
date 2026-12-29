"""Small made-up timestamps for the offline reader."""
import unittest
from score import READY, END, score


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.rows = [READY]
        for i in range(8):
            n = 3 if i<4 else 2
            v = 104448 if i<4 else 73728
            s = 13498844 if i<4 else 9217787
            start = 1000*i+1
            early = i%4 in (1,2)
            a = start+(20 if early else 150)
            self.rows.extend([
                f"TBSB,CASE,i={i},start={start},post={start+10},a0={a},a1={a+100},head={start+140},"
                f"raw=800{n}000{n},end={start+(145 if early else 260)},ready={start+300},hit={start+320},done={start+440}",
                f"TBSB,DATA,i={i},pi={85 if early else 75},warm=90,polls=2,bad=0,sum={s},bytes={v}"])
        self.rows.extend(["TBSB,STATE,c1=0,after=0,flags=7,aux=1",END])

    def test_good(self):
        data = score(self.rows)
        for item in data["effects"].values():
            self.assertAlmostEqual(item["interference_us"],10/46.875,places=4)
            self.assertAlmostEqual(item["saved_wall_us"],115/46.875,places=4)

    def test_bad(self):
        for i,old,new in ((1,"80030003","80020003"),(2,"13498844","0"),
                          (17,"after=0","after=1"),(18,"bad=0","bad=1")):
            changed = list(self.rows)
            changed[i] = changed[i].replace(old,new)
            with self.assertRaises(ValueError):
                score(changed)
        with self.assertRaises(ValueError):
            score(self.rows[1:])


if __name__ == "__main__":
    unittest.main()
