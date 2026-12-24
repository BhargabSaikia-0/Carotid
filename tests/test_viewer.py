import json
import unittest
from unittest.mock import Mock
import numpy as np
import app
import viewer


class ViewerTests(unittest.TestCase):
    def test_edges(self):
        x = np.full((300, 400), .5)
        x[105:180] = 0
        for seed in (None,140):
            points = viewer.edges(x, (.08,.08), seed)
            self.assertLessEqual(abs(points[:,1]-105).max(),2)
            self.assertLessEqual(abs(points[:,2]-180).max(),2)
        with self.assertRaises(ValueError):
            viewer.edges(np.zeros_like(x), (.08,.08))

    def test_restrict_preview(self):
        handler = Mock(path="/preview?case=../bad",headers={"Host":"127.0.0.1:8765"})
        app.Handler.do_GET(handler)
        self.assertIn("error",json.loads(handler.send.call_args.args[0]))

    def test_thickness(self):
        x = np.zeros((200, 180))
        x[50:60] = 1
        cols = np.arange(30, 150)
        lines = np.column_stack((cols, cols*0+60, cols*0+145))
        m = viewer.near_wall(x, (.07,.12), lines)
        self.assertAlmostEqual(m['mean'], .70, delta=.08)
        with self.assertRaises(ValueError):
            viewer.near_wall(x*0, (.07,.12), lines)
        m = viewer.wall_summary(cols, cols+0.25, cols+7.75, .08)
        self.assertAlmostEqual(m['mean'], .6)
        self.assertAlmostEqual(m['median'], .6)
