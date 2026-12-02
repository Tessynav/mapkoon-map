import unittest
from road_topology import inventory, part_connectors, endpoint_index, projected_fraction

class TopologyTests(unittest.TestCase):
    def test_shared_and_interior(self):
        def road(id,cs):
            return dict(id=id,subtype="road",connectors=[dict(connector_id=k,at=a) for k,a in cs])
        c,g=inventory([road("a",[("x",0),("y",.5)]),road("b",[("y",1)]),road("c",[("z",0)]),road("d",[])])
        self.assertEqual(c["shared_connectors"],1)
        self.assertEqual(c["interior_occurrences"],1)
        self.assertEqual(c["roads_without_connectors"],1)
        self.assertEqual(g["y"],[("a",.5),("b",1.)])
        self.assertNotIn(("c",0.),g["x"])
    def test_invalid(self):
        c,g=inventory([dict(id="a",subtype="road",connectors=[dict(connector_id="x",at=2)])])
        self.assertEqual(c["invalid_connectors"],1)
        self.assertEqual(g,{})

    def test_split_identity(self):
        cs=[dict(connector_id="a",at=0),dict(connector_id="b",at=.75),dict(connector_id="c",at=1)]
        p=part_connectors("road",cs,0,.5)
        q=part_connectors("road",cs,.5,1)
        idx=endpoint_index([("p",p),("q",q)])
        self.assertEqual(idx[("split","road",.5)],{("p",1),("q",0)})
        self.assertIn((("source","b"),.5),q)
        self.assertNotIn(("source","b"),idx)
    def test_connector_at_split(self):
        cs=[dict(connector_id="junction",at=.5)]
        p=part_connectors("road",cs,0,.5)
        q=part_connectors("road",cs,.5,1)
        r=part_connectors("ramp",[dict(connector_id="junction",at=0)],0,1)
        idx=endpoint_index([("p",p),("q",q),("r",r)])
        self.assertEqual(idx[("source","junction")],{("p",1),("q",0),("r",0)})
    def test_unrelated_split(self):
        p=part_connectors("bridge",[],0,.5)
        q=part_connectors("ground",[],.5,1)
        self.assertFalse(set(k for k,a in p)&set(k for k,a in q))

    def test_projected_fraction(self):
        from pyproj import Geod
        geo=[(-73.6,45.4),(-73.5,45.4),(-73.5,45.5)]
        planar=[(0,0),(100,0),(100,200)]
        g=Geod(ellps="WGS84")
        a=g.inv(*geo[0],*geo[1])[2]
        b=g.inv(*geo[1],*geo[2])[2]
        self.assertAlmostEqual(projected_fraction(a/(a+b),geo,planar),1/3)
        self.assertAlmostEqual(projected_fraction((a+b/2)/(a+b),geo,planar),2/3)
        self.assertEqual(projected_fraction(0,geo,planar),0)
        self.assertEqual(projected_fraction(1,geo,planar),1)
