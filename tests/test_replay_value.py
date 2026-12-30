from unittest import TestCase
from unittest.mock import patch

import replay_value as value


class TestReplayValue(TestCase):
    def test_strict_crossover(self):
        self.assertEqual(value.first_win(-1, 2), 0)
        self.assertEqual(value.first_win(0, 2), 1)
        self.assertEqual(value.first_win(8, 2), 5)
        self.assertIsNone(value.first_win(10, 2))
        self.assertIsNone(value.first_win(0, 2, 0))
        for cost in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                value.first_win(1, cost)

    def test_shared_prefill_and_five_possible_reloads(self):
        build = {"seconds": {"prefill": 20, "replay": 18, "restore": 2, "encode_64": 2}}
        serve = {"questions": list(range(6)), "reps": 3}
        rows = {(arm, q, r): {"wall": sec} for arm, sec in (("full", 2), ("64", 3))
                for q in range(6) for r in range(3)}
        with patch.object(value, "data", return_value=(build, serve, rows)), \
             patch.object(value, "disk_costs", return_value={"full": 2}):
            out = value.calculate("unit")
        self.assertEqual((out["full"], out["current"], out["free"]), (32, 60, 42))
        self.assertEqual(out["full_recompute_once"], 52)
        self.assertEqual(out["full_reload_all"], 42)
        self.assertIsNone(out["free_wins_after_disk"])
        self.assertEqual(out["per_round"], [(2, 1)] * 3)
        self.assertEqual(out["one_miss_allowance"], 10)
