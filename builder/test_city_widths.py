import unittest

from shapely.geometry import LineString, box

from city import widths


class CityWidthTests(unittest.TestCase):
    def test_continuation_is_order_independent_and_keeps_lane_changes(self):
        def run(reverse):
            roads = [
                dict(g=LineString([(x, 0), (x + length, 0)]), cls='primary',
                     sub=None, ow=True, nm='Main', ln=lanes, w=7.)
                for x, length, lanes in [
                    (-20, 20, 3), (0, 40, 2), (40, 10, 2), (50, 10, 2),
                    (60, 10, 2), (70, 10, 2), (80, 10, 2),
                ]
            ]
            if reverse:
                roads.reverse()
            widths(roads, box(-1, -5, 40, 5), log=lambda _: None)
            return {road['g'].coords[0][0]: (road['w'], road.get('wsrc')) for road in roads}

        forward = run(False)
        self.assertEqual(forward, run(True))
        self.assertEqual(forward[40], (10., 'city-next'))
        self.assertEqual(forward[70], (10., 'city-next'))
        self.assertEqual(forward[-20], (7., None))
        self.assertEqual(forward[80], (7., None))
