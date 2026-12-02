import unittest
from lane_transition import transition, candidate_side, anchored_transition

class LaneTransitions(unittest.TestCase):
    def test_counts_and_continuity(self):
        for a,b in [(1,2),(2,3),(4,2),(3,4),(3,3),(2,1)]:
            for side in ("left","right"):
                start=transition(a,b,side,100,0)
                end=transition(a,b,side,100,100)
                self.assertEqual(sum(x["width"]>0 for x in start),a)
                self.assertEqual(sum(x["width"]>0 for x in end),b)
                for d in range(101):
                    lanes=transition(a,b,side,100,d)
                    for i in range(min(a,b)):
                        self.assertEqual(lanes[i],start[i])
                    self.assertTrue(all(x["width"]>=0 for x in lanes))
                    for x,y in zip(lanes,lanes[1:]):
                        self.assertAlmostEqual(x["bounds"][1] if side=="left" else x["bounds"][0],
                                               y["bounds"][0] if side=="left" else y["bounds"][1])
    def test_smooth_endpoints(self):
        for a,b in [(1,2),(2,1)]:
            for d in (0,99.99):
                x=transition(a,b,"right",100,d)[-1]["width"]
                y=transition(a,b,"right",100,d+.01)[-1]["width"]
                self.assertLess(abs(x-y),1e-6)
    def test_unknown_side(self):
        with self.assertRaises(ValueError):
            transition(1,2,None,100,50)

    def test_ramp_side(self):
        self.assertEqual(candidate_side((1,0),[(1,0.3)]),"left")
        self.assertEqual(candidate_side((1,0),[(-1,-0.3)]),"right")
        self.assertEqual(candidate_side((0,1),[(0.3,1)]),"right")
        self.assertIsNone(candidate_side((1,0),[(1,.3),(1,-.3)]))
        self.assertIsNone(candidate_side((1,0),[(1,0)]))
        self.assertIsNone(candidate_side((1,0),[(0,1)]))
        self.assertIsNone(candidate_side((1,0),[]))
        self.assertIsNone(candidate_side((0,0),[(1,.3)]))

    def test_anchored_transition(self):
        for side in ('left','right'):
            for a,b in [([3.2,3.7],[3.2,3.7,3.4]),([3.2,3.7,3.4],[3.2,3.7])]:
                for d in range(101):
                    lanes=anchored_transition(a,b,side,100,d,-2,-2)
                    self.assertAlmostEqual(lanes[0]['width'],3.2)
                    self.assertAlmostEqual(lanes[1]['width'],3.7)
                    self.assertAlmostEqual(lanes[0]['center'],-2+(1 if side=='left' else -1)*1.6)
                    for x,y in zip(lanes,lanes[1:]):
                        self.assertAlmostEqual(x['bounds'][1 if side=='left' else 0],y['bounds'][0 if side=='left' else 1])
                for d,widths in [(0,a),(100,b)]:
                    lanes=anchored_transition(a,b,side,100,d,-2,-2)
                    self.assertEqual([x['width'] for x in lanes if x['width']>0],widths)
        self.assertAlmostEqual(anchored_transition([3],[4],'left',100,50,-2,-1)[0]['center'],.25)
        for a,b in [([], [3]),([0],[3]),([float('nan')],[3])]:
            with self.assertRaises(ValueError):
                anchored_transition(a,b,'left',100,50,0,0)

if __name__=="__main__":
    unittest.main()
