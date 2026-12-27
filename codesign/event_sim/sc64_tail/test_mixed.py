import unittest

from .mixed import SIZE, PAGE, HYBRID, host_costs, pieces, serial_calibration


def calibration():
    bands, probes = [], []
    for i in range(64):
        origin = i*10000
        parts = [dict(offset=a, bytes=n, len_lo=origin+60+1000*j,
                      join_lo=origin+3800, join_hi=origin+3900, join_status=0)
                 for j, (a, n) in enumerate(pieces(i))]
        bands.append(dict(band=i, parts=parts, compute_lo=origin+10100, compute_hi=origin+13700,
                          join_hi=origin+3900))
        if len(parts) == 2:
            probes.append(dict(band=i, result="hit", lo=origin+1000))
    return dict(bands=bands, probes=probes, mode="retimed", ok=1, total=644000)


class MixedTest(unittest.TestCase):
    def test_diagnostic_uses_only_serial_controls(self):
        def control(name, delay):
            jobs = [dict(job=i, dat_ns=22030+(n-1)*20940+20*(delay+i))
                    for i, n in enumerate(HYBRID*3)]
            return dict(case=name, arm="serial", guest_count=3, dense_start=4,
                        trace=dict(jobs=jobs), dense=calibration())

        sample = dict(timing_usable=True, trace_usable=True, mode="image_c",
                      cases=[control("serial0", 100), dict(case="overlap1", arm="overlap"),
                             dict(case="overlap2", arm="overlap"), control("serial3", 104)])
        fit = serial_calibration(sample)
        self.assertEqual(fit["latencies"], list(range(102, 135)))
        self.assertEqual(len(fit["rows"]), 64)
        sample["cases"][0]["guest_count"] = 4
        with self.assertRaises(ValueError):
            serial_calibration(sample)

    def test_all_offsets_and_larger_first(self):
        self.assertEqual(sum(len(pieces(i)) for i in range(64)), 114)
        for i in range(64):
            chunks = pieces(i)
            self.assertEqual(chunks[0][1], max(n for _, n in chunks))
            end = 0
            for off, n in sorted(chunks):
                self.assertEqual(off, end)
                self.assertLessEqual((i*SIZE+off) % PAGE+n, PAGE)
                end += n
            self.assertEqual(end, SIZE)
        self.assertEqual(pieces(1), [(26624, 77824), (0, 26624)])

    def test_host_omits_initial_wait(self):
        case = calibration()
        rows, drain = host_costs(case)
        self.assertEqual(rows[0], (60, 0, 0, 0, 0, 0, 20))
        self.assertEqual(rows[1], (6160, 40, 3600, 900, 60, 100, 100))
        self.assertEqual(drain, 10100)
        case["bands"][0]["parts"][0]["join_lo"] = 100
        self.assertEqual(host_costs(case)[0], rows)

    def test_reject_changed_probe_and_address(self):
        for change in ("late", "miss", "timing", "address"):
            case = calibration()
            if change == "late":
                case["bands"][5]["parts"][-1]["join_status"] = 1
            if change == "miss":
                case["probes"][0]["result"] = "busy"
            if change == "timing":
                case["probes"][0]["lo"] = 0
            if change == "address":
                case["bands"][1]["parts"].reverse()
            with self.subTest(change=change), self.assertRaises(ValueError):
                host_costs(case)
