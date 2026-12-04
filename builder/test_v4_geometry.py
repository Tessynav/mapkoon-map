import unittest

import numpy as np
from shapely.geometry import LineString

from v4_geometry import merge_profile, sample_stations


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


if __name__ == '__main__':
    unittest.main()
