"""Test prefill, shrinking decode batches and stop accounting."""
import unittest
import torch
from experiments.t1_compact_routes import HalfStorage, Routes, SAVED, candidate_layout, short_weights, storage_report


class TestRoutes(unittest.TestCase):
    def test_mirrored_profiles_export_the_actual_lengths_through_decode(self):
        for profile, widths in (("early4", [4]*6+[2]*6), ("late4", [2]*6+[4]*6)):
            obs = Routes({"a":[1,2],"b":[3,4]}, True, 3, profile)
            for i, k in enumerate(widths):
                obs.hook(i)(None, (None, torch.arange(k).repeat(4,1)+i))
            obs.collect([[1,2],[3,4]], [1,5])
            for i, k in enumerate(widths):
                obs.hook(i)(None, (None, torch.arange(k).repeat(1,1)+i+1))
            obs.collect([[3,4,5]], [6], before=2)
            self.assertEqual(obs.positions["a"][0], [list(range(i,i+k)) for i,k in enumerate(widths)])
            self.assertEqual(obs.positions["b"][2], [list(range(i+1,i+1+k)) for i,k in enumerate(widths)])
            wrong = Routes({"a":[1]}, True, 3, profile)
            for i, k in enumerate(reversed(widths)):
                wrong.hook(i)(None, (None, torch.arange(k).repeat(1,1)))
            with self.assertRaises(ValueError):
                wrong.collect([[1]], [2])

    def test_trained_width_must_match_saved_recipe_and_real_expert_inputs(self):
        control = dict(adaptation=dict(arm="short", updates=325), comparator_zhash=SAVED)
        for k in (2, 3):
            child = dict(model={}, parent={}, adaptation=dict(control["adaptation"], fanout=k))
            self.assertIs(short_weights(child, {}, control, fanout=k), child["model"])
            with self.assertRaises(ValueError):
                short_weights(child, {}, control, fanout=5-k)
            for width in (k, 4):
                observer = Routes({"a": [1]}, cached=True, fanout=k)
                for layer in range(12):
                    observer.hook(layer)(None, (None, torch.arange(width).reshape(1, width)))
                if width != k:
                    with self.assertRaises(ValueError):
                        observer.collect([[1]], [2])
                else:
                    observer.collect([[1]], [2])
                    self.assertEqual(observer.positions["a"][0][0], list(range(k)))

    def test_teacher_uses_the_matching_36_visit_hard_control(self):
        saved = dict(adaptation=dict(arm="short-kd", updates=325, teacher={}), comparator_zhash=SAVED)
        for profile, control in ((None, "k3"), ("early4", "early4")):
            recipe = dict(saved["adaptation"], fanout=3,
                          teacher=dict(control_job=f"t1-12288-short-{control}-20261229"))
            if profile:
                recipe.update(profile=profile, layer_fanout=[4]*6 + [2]*6)
            child = dict(model={}, parent={}, adaptation=recipe)
            self.assertIs(short_weights(child, {}, saved, "short-kd", 3, profile), child["model"])
            other = "k3" if profile else "early4"
            recipe["teacher"]["control_job"] = f"t1-12288-short-{other}-20261229"
            with self.assertRaises(ValueError):
                short_weights(child, {}, saved, "short-kd", 3, profile)

    def test_half_storage_widens_reads_and_counts_changed_values(self):
        from transformers import MixtralConfig
        audit = {}
        cache = HalfStorage(MixtralConfig(num_hidden_layers=1, sliding_window=None), audit)
        keys = torch.tensor([1.0001, 1.0]).reshape(1, 1, 1, 2)
        values = torch.tensor([2.0**-26, 0.5], dtype=torch.bfloat16).reshape(1, 1, 1, 2)
        for length in (1, 2):
            k, v = cache.update(keys, values, 0)
            self.assertEqual(cache.layers[0].keys.dtype, torch.float16)
            self.assertEqual(cache.layers[0].values.dtype, torch.float16)
            self.assertEqual((k.dtype, v.dtype), (torch.float32, torch.float32))
            self.assertEqual(k.shape[-2], length)
            self.assertEqual(k.flatten().tolist(), [1., 1.] * length)
            self.assertEqual(v.flatten().tolist(), [0., 0.5] * length)
        report = storage_report(audit, 4)
        self.assertEqual(report["key"]["changed"], 2)
        self.assertEqual(report["value"]["changed"], 2)
        with self.assertRaises(ValueError):
            storage_report(audit, 5)

    def test_candidate_bands(self):
        for table, head in (("q6_k", 10324480), ("q4_k", 7274496)):
            layout = candidate_layout(table)
            def cost(groups):
                return sum(g["count"] * g["padded_bytes"] for g in groups)
            self.assertEqual(cost(layout["head"]), head)
            self.assertEqual(sum(map(cost, layout["per_expert"].values())), 686080)
            self.assertEqual(sum(map(cost, layout["per_layer"].values())), 917504)
            self.assertEqual(layout["per_layer"]["v"][0]["valid_bytes"], 28416)
        self.assertEqual(candidate_layout("q6_k")["head"][-1]["row_start"], 16328)

    def test_incremental_records_only_live_inputs(self):
        observer = Routes({"a":[1,2], "b":[3,4]}, cached=True)
        for layer in range(12):
            observer.hook(layer)(None, (None, torch.arange(4).repeat(4,1)))
        observer.collect([[1,2],[3,4]], [1,5])
        for layer in range(12):
            observer.hook(layer)(None, (None, torch.tensor([[9,7,3,4]])))
        observer.collect([[3,4,5]], [6], before=2)
        result = observer.finish([dict(id="a",prompt_ids=[1,2],ids=[1]),
                                  dict(id="b",prompt_ids=[3,4],ids=[5,6])])
        self.assertEqual(result["routes"]["b"][2][11], [9,7,3,4])
        self.assertEqual(result["decisions"]["b"][1],
                         dict(position=2,input_id=5,output_id=6,kv_before=2,kv_after=3))
        self.assertNotIn("route_changed_rows", result)

    def test_teacher_requires_its_own_arm_and_recipe(self):
        parent = {"step": 12288}
        recipe = dict(arm="short-kd", updates=325, teacher={"weight": 0.3})
        child = dict(parent=parent, adaptation=recipe, model={"weight": 1})
        saved = dict(adaptation=recipe, comparator_zhash=SAVED)
        self.assertIs(short_weights(child, parent, saved, "short-kd"), child["model"])
        with self.assertRaises(ValueError):
            short_weights(child, parent, saved, "short")
        with self.assertRaises(ValueError):
            other = dict(recipe, teacher={"weight": 0.5})
            short_weights(dict(child, adaptation=other), parent, saved, "short-kd")

    def test_short_child_matches_parent_and_saved_adaptation(self):
        parent = {"step": 12288}
        recipe = dict(arm="short", updates=325, betas=(0.9, 0.95))
        child = dict(parent=parent, adaptation=recipe, model={"weight": 1})
        saved = dict(adaptation=dict(recipe, betas=[0.9, 0.95]), comparator_zhash=SAVED)
        self.assertIs(short_weights(child, parent, saved), child["model"])
        with self.assertRaises(ValueError):
            short_weights(child, {"step": 6144}, saved)
        with self.assertRaises(ValueError):
            short_weights(dict(child, adaptation=dict(recipe, arm="short-kd")), parent, saved)

    def test_stops_drift_and_batch_shrink(self):
        observer = Routes({'a':[1,2], 'b':[3,4]})
        for n in (4,3):
            for i in range(12):
                selected = torch.arange(4).repeat(n, 1)
                if i == 3 and n == 3:
                    selected[0, 1] = 6
                    selected[2, 0] = 8
                observer.hook(i)(None, (None, selected))
            if n == 4:
                observer.collect([[1,2], [3,4]], [1,5])
            else:
                observer.collect([[3,4,5]], [6])
        result = observer.finish([dict(id='a', prompt_ids=[1,2], ids=[1]),
                                  dict(id='b', prompt_ids=[3,4], ids=[5,6])])
        self.assertEqual(result['route_revisions'], {'a':[0], 'b':[0,1]})
        self.assertEqual(len(result['routes']['a']), 2)
        self.assertEqual(len(result['routes']['b']), 3)
        self.assertEqual(result['routes']['b'][0][3], [0,1,2,3])
        self.assertEqual(result['routes']['b'][2][3], [8,1,2,3])

    def test_missing_layers(self):
        with self.assertRaises(ValueError):
            Routes({'a':[2]}).collect([[2]], [3])


if __name__ == '__main__':
    unittest.main()
