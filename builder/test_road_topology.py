import unittest
from road_topology import inventory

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
