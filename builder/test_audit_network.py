import unittest
from shapely.geometry import LineString, box
from audit_network import metrics

class AuditTests(unittest.TestCase):
    def test_straight(self):
        m=metrics([(0,0),(20,0)],LineString([(0,0),(20,0)]),[0,0],box(-1,-2,21,2))
        self.assertEqual(m['source_max_m'],0)
        self.assertEqual(m['municipal_centerline_inside_fraction'],1)
    def test_artificial_curve(self):
        m=metrics([(0,0),(10,4),(20,0)],LineString([(0,0),(20,0)]),[0,0,0],box(-1,-2,21,2))
        self.assertGreater(m['source_max_m'],3)
        self.assertLess(m['municipal_centerline_inside_fraction'],1)
    def test_steep_ramp(self):
        m=metrics([(0,0),(10,0)],None,[0,6.5])
        self.assertEqual(m['max_grade'],.65)
        self.assertIsNone(m['source_max_m'])
        self.assertIsNone(m['municipal_centerline_inside_fraction'])

if __name__=='__main__': unittest.main()
