import unittest
from fractions import Fraction as F

from rollda.core import (
    dobrushin, emission, forward, peaked_prior, predict, revision_stats,
    sequence_weight, smooth, transition, tv, uniform_prior, window_smooth_tv,
    window_tv_all, window_tv_stats,
)


class TestModel(unittest.TestCase):
    def test_transition_rows_sum_to_one(self):
        for eps in (F(0), F(1, 10), F(1, 2), F(1)):
            for row in transition(eps):
                self.assertEqual(sum(row), 1)

    def test_full_mixing_is_uniform(self):
        for row in transition(F(1)):
            self.assertEqual(row, uniform_prior())

    def test_dobrushin_decreases_with_eps(self):
        vals = [dobrushin(transition(e)) for e in
                (F(0), F(1, 10), F(1, 4), F(1, 2), F(9, 10))]
        self.assertEqual(vals, sorted(vals, reverse=True))
        self.assertEqual(vals[0], 1)  # opposite states have disjoint support

    def test_emission_columns_sum_to_one(self):
        for kind in ("parity", "alarm", "exact"):
            emit = emission(kind, F(1, 10))
            for x in range(4):
                self.assertEqual(sum(emit[y][x] for y in range(len(emit))), 1)

    def test_predict_uniform_stays_uniform(self):
        self.assertEqual(predict(uniform_prior(), transition(F(1, 10))),
                         uniform_prior())


class TestFiltering(unittest.TestCase):
    def test_sequence_weights_sum_to_one(self):
        P = transition(F(1, 10))
        emit = emission("parity", F(1, 10))
        total = F(0)
        for bits in range(16):
            obs = {t + 1: (bits >> t) & 1 for t in range(4)}
            total += sequence_weight(P, emit, obs, uniform_prior())
        self.assertEqual(total, 1)

    def test_window_full_length_matches_full(self):
        exp_tv, max_tv = window_tv_stats(F(1, 10), 6, 6)
        self.assertEqual((exp_tv, max_tv), (F(0), F(0)))

    def test_window_tv_decreases_in_W(self):
        r = window_tv_all(F(1, 10), 8, [1, 2, 3, 5])
        exps = [r[W][0] for W in (1, 2, 3, 5)]
        self.assertEqual(exps, sorted(exps, reverse=True))
        self.assertGreater(exps[0], 0)

    def test_window_tv_decreases_in_eps(self):
        exps = [window_tv_stats(e, 8, 2)[0]
                for e in (F(0), F(1, 10), F(1, 2))]
        self.assertEqual(exps, sorted(exps, reverse=True))

    def test_peaked_restart_is_worse_than_uniform(self):
        uni = window_tv_stats(F(1, 10), 8, 2)[0]
        peaked = window_tv_stats(F(1, 10), 8, 2,
                                 restart_prior=peaked_prior(0, F(1)))[0]
        self.assertGreater(peaked, uni)

    def test_sparse_observations_slow_forgetting(self):
        dense = window_tv_stats(F(1, 10), 12, 4, k=1)[0]
        sparse = window_tv_stats(F(1, 10), 12, 4, k=4)[0]
        self.assertGreater(sparse, dense)


class TestSmoothing(unittest.TestCase):
    def test_smoother_at_final_time_equals_filter(self):
        P = transition(F(1, 10))
        emit = emission("parity", F(1, 10))
        obs = {1: 0, 2: 1, 3: 1, 4: 0}
        filt = forward(P, emit, obs, uniform_prior())
        sm = smooth(P, emit, obs, uniform_prior(), 0, 4)
        self.assertEqual(sm[4], filt[4])

    def test_revision_at_lag_zero_is_zero(self):
        r = revision_stats(F(1, 10), 6, 0)
        self.assertEqual(r["rev_tv"], 0)
        self.assertEqual(r["mass_filt"], r["mass_smooth"])

    def test_smoother_beats_filter_in_true_state_mass(self):
        r = revision_stats(F(1, 10), 7, 3)
        self.assertGreater(r["rev_tv"], 0)
        self.assertGreaterEqual(r["mass_smooth"], r["mass_filt"])
        self.assertGreaterEqual(r["map_smooth"], r["map_filt"])

    def test_window_smoother_full_window_is_exact(self):
        self.assertEqual(window_smooth_tv(F(1, 10), 6, 6, 3), 0)

    def test_frame_outside_window_keeps_revision_gap(self):
        inside = window_smooth_tv(F(1, 10), 8, 4, 2)
        outside = window_smooth_tv(F(1, 10), 8, 4, 6)
        self.assertGreater(outside, inside)

    def test_tv_bounds(self):
        self.assertEqual(tv(uniform_prior(), uniform_prior()), 0)
        self.assertEqual(tv(peaked_prior(0, F(1)), peaked_prior(1, F(1))), 1)


if __name__ == "__main__":
    unittest.main()
