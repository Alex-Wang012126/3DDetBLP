import unittest
import numpy as np
from evaluate import score
from geometry import decode, backproject, project, fit, iou


def cuboid(x=0., angle=0.):
    c, s = np.cos(angle), np.sin(angle)
    return dict(center=[x, 2, 0], size=[2, 1, 1], label="bed",
                basis=[[c, s, 0], [-s, c, 0], [0, 0, 1]])


class Tests(unittest.TestCase):
    def test_depth(self):
        raw = np.array([[0, 8000, 1, 65535]], dtype=np.uint16)
        np.testing.assert_allclose(decode(raw), [[0, 1, 8, 8]])

    def test_geometry(self):
        K = np.array([[400, 0, 100], [0, 400, 120], [0, 0, 1]])
        tilt = np.array([[1, 0, 0], [0, .8, -.6], [0, .6, .8]])
        p = backproject(np.array([99, 299]), np.array([119, 219]), np.array([1, 2]), K, tilt)
        np.testing.assert_allclose(p, [[0, .8, .6], [1, 1.9, .8]])
        np.testing.assert_allclose(project(p, K, tilt), [[99, 119], [299, 219]])

    def test_invalid_depth(self):
        self.assertIsNone(fit([0,0,8,8], np.zeros((8,8)), np.eye(3), np.eye(3)))

    def test_overlap(self):
        self.assertAlmostEqual(iou(cuboid(), cuboid()), 1.)
        self.assertEqual(iou(cuboid(), cuboid(4)), 0.)
        self.assertAlmostEqual(iou(cuboid(), cuboid(1)), 1/3)
        self.assertAlmostEqual(iou(cuboid(), cuboid(angle=np.pi/2)), 1/3)

    def test_masked_background(self):
        y,x=np.indices((40,40))
        d=np.where(x<20,1+y*.01,6+y*.01)
        mask=x<20
        camera=np.diag([100.,100.,1.])
        box=fit([0,0,40,40],d*mask,camera,np.eye(3))
        self.assertEqual(box["points"],800)
        self.assertLess(box["center"][1],2.)
        self.assertGreater(fit([0,0,40,40],d,camera,np.eye(3))["center"][1],3.)
        self.assertIsNone(fit([0,0,40,40],d*(x+y<5),camera,np.eye(3)))
        wide=fit([0,0,40,40],d*mask,camera,np.eye(3),trim=1)
        self.assertTrue(np.all(np.array(wide["size"])>=box["size"]))

    def test_mask_roundtrip(self):
        mask=np.random.default_rng(0).random((3,20,35))>.5
        bits=np.packbits(mask,axis=-1)
        np.testing.assert_array_equal(mask,np.unpackbits(bits,axis=-1,count=35))

    def test_ranking(self):
        gt = {"a":[cuboid()]}
        pred = {"a":[dict(label="bed", score=s, box=cuboid(x))
                     for s, x in [(.2, 0), (.8, 4), (.6, 0)]]}
        m = score(gt, pred, "bed", .25)
        self.assertEqual(m["tp"], 1)
        self.assertEqual(m["AP"], .5)
        self.assertIsNone(score(gt, pred, "sofa", .25)["AP"])
        self.assertEqual(score(gt, {"a":[]}, "bed", .25)["AP"], 0.)


if __name__ == "__main__":
    unittest.main()
