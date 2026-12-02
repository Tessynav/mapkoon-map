import unittest
from lane_transition import transition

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

if __name__=="__main__":
    unittest.main()
