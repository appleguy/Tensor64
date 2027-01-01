import unittest

import router


class Router(unittest.TestCase):
    def test_v6_shape_is_the_v6_source(self):
        self.assertEqual(router.source(768, 24), router.SOURCE.read_text())

    def test_tables_stay_clear_of_pages_input_and_command(self):
        for columns, rows in ((768, 24), (512, 36), (512, 40), (256, 8)):
            shift, score, total = router.places(columns, rows)
            end = total + 6 * router.lanes(rows)
            self.assertTrue(shift >= 2 * columns and end <= router.PAGES or shift >= 0xe00 and end <= router.CONFIG)

    def test_a_shape_that_does_not_fit_stops(self):
        for columns, rows in ((768, 36), (500, 24), (832, 24)):
            with self.assertRaises(ValueError):
                router.source(columns, rows)


if __name__ == "__main__":
    unittest.main()
