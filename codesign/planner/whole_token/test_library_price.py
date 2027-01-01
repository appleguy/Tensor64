import unittest

from launches import launch, price


class LibraryPrice(unittest.TestCase):
    def test_a_named_program_brings_time_and_standing(self):
        rsp = launch({"most": 1, "rsp_measured": {"1": "library:q8 tile 8x256"}}, 1)["rsp"]
        (key, us), = rsp.items()
        self.assertEqual(key, ("whole launch", "console: q8 tile 8x256"))
        self.assertGreater(us, 0)

    def test_unknown_names_stop(self):
        with self.assertRaises(KeyError):
            price("library:no such kernel")
        with self.assertRaises(ValueError):
            price("q8 tile")


if __name__ == "__main__":
    unittest.main()
