import unittest

import numpy as np
from shapely.geometry import LineString

from v4_geometry import fixed_speed_limit, approach_profile, lane_sections, merge_profile, sample_stations, tile_runs


class RoadProfileTests(unittest.TestCase):
    def test_samples_retain_source_bends_and_interior_controls(self):
        source = LineString([(0, 0), (1, 0), (1, 5), (1, 5), (9, 5)])
        stations = sample_stations(source, np.linspace(0, source.length, 4), [0.5])
        sampled = LineString([source.interpolate(s) for s in stations])
        self.assertTrue(sampled.equals(source))
        self.assertIn(source.length / 2, stations)
        self.assertTrue(np.all(np.diff(stations) > 0))

    def test_merge_and_exit_keep_through_edge_and_rejoin_source(self):
        distances = np.arange(0., 202., 2.)
        for side, sign in [('right', 1), ('left', -1)]:
            for distance in (distances, distances[::-1]):
                with self.subTest(side=side, reverse=distance[0] > 0):
                    width, shift = merge_profile(distance, 14., 10.5, side)
                    seam = distance == 0
                    opening = distance <= 50
                    settled = distance >= 100
                    np.testing.assert_allclose(width[seam], 10.5)
                    np.testing.assert_allclose(shift[seam], 0)
                    np.testing.assert_allclose(shift[opening] - sign * width[opening] / 2,
                                               -sign * 10.5 / 2)
                    np.testing.assert_allclose(width[settled], 14.)
                    np.testing.assert_allclose(shift[settled], 0)

    def test_through_lanes_keep_their_width_at_one_sided_taper(self):
        widths = np.array([10.2, 13.6, 17.])
        right = lane_sections(widths, 17., 10.2, 5, 3, 'right')
        np.testing.assert_allclose(right[:, :3], 3.4)
        np.testing.assert_allclose(right[:, 3:], [[0., 0.], [1.7, 1.7], [3.4, 3.4]])
        np.testing.assert_allclose(right.sum(axis=1), widths)
        np.testing.assert_allclose(lane_sections(widths, 17., 10.2, 5, 3, 'left'), right[:, ::-1])

    def test_ramp_fit_preserves_anchors_and_bounds(self):
        stations = np.arange(0., 32., 4.)
        points = np.column_stack([stations * .96, stations * .28])
        heights = stations * .071 + 4.5
        widths = np.full(len(stations), 5.5)
        distance, fitted, deck, asphalt = approach_profile(stations, points, heights, widths,
                                                            np.array([1., 0.]), 22., .045)
        np.testing.assert_allclose(fitted[[0, -1]], points[[0, -1]])
        np.testing.assert_allclose(deck[[0, -1]], heights[[0, -1]])
        np.testing.assert_allclose(asphalt, 5.5)
        self.assertLess(abs(fitted[1, 1] - fitted[0, 1]) / distance[1], .03)
        actual = np.r_[0., np.cumsum(np.linalg.norm(np.diff(fitted, axis=0), axis=1))]
        fitted_grade = (np.interp(4., actual, deck) - deck[0]) / 4.
        self.assertLess(abs(fitted_grade - .045), .007)
        self.assertLessEqual(max(abs(deck - np.interp(distance, stations, heights))), .120001)

    def test_ribbon_tile_runs_preserve_segments_at_tile_and_batch_seams(self):
        points = [(-20., 2.), (-5., 2.), (0., 2.), (20., 2.), (40., 2.), (510., 2.), (530., 2.)]
        runs = list(tile_runs(points, 500., 2))
        self.assertEqual(runs, [(0, 3, (-1, 0)), (2, 5, (0, 0)), (4, 6, (0, 0)), (5, 7, (1, 0))])
        self.assertEqual([j for a, b, _ in runs for j in range(a, b - 1)], list(range(len(points) - 1)))

    def test_speed_limit_requires_an_explicit_unconditional_whole_road_rule(self):
        rule = {'max_speed': {'value': 80, 'unit': 'km/h'}}
        self.assertEqual(fixed_speed_limit([rule]), 80)
        for condition in ({'between': [0., .9]}, {'is_max_speed_variable': True},
                          {'when': {'heading': 'forward'}}):
            with self.subTest(condition=condition):
                self.assertIsNone(fixed_speed_limit([{**rule, **condition}]))
        self.assertIsNone(fixed_speed_limit([rule, {'max_speed': {'value': 50, 'unit': 'km/h'},
                                                   'between': [.3, .6]}]))


if __name__ == '__main__':
    unittest.main()
