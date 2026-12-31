import unittest
import numpy as np
from evaluate import score
from prompts import frame_prompts,DEFAULT_PROMPT_MODE
from geometry import decode, backproject, project, fit, iou


def cuboid(x=0., angle=0.):
    c, s = np.cos(angle), np.sin(angle)
    return dict(center=[x, 2, 0], size=[2, 1, 1], label="bed",
                basis=[[c, s, 0], [-s, c, 0], [0, 0, 1]])


class Tests(unittest.TestCase):
    def test_prompts(self):
        frames=[dict(id="000001",sequence="a"),dict(id="000002",sequence="b")]
        names=["chair","bed","night_stand"]
        def meta():
            return [(1,dict(sequenceName="a",groundtruth3DBB=[
                       dict(classname=x) for x in ("night_stand","lamp","chair","chair")])),
                    (2,dict(sequenceName="b",groundtruth3DBB=dict(classname="lamp")))]
        def forbidden():
            self.fail("A must not read GT")
        a=frame_prompts(frames,names,DEFAULT_PROMPT_MODE,forbidden)
        self.assertEqual(a["000001"]["text"],"chair. bed. night stand.")
        self.assertEqual(a["000001"],a["000002"])
        b=frame_prompts(frames,names,"B",meta)
        self.assertEqual(b["000001"],dict(labels=["chair","night_stand"],text="chair. night stand."))
        self.assertEqual(b["000002"],dict(labels=[],text=""))
        full=frame_prompts(frames,None,"B",meta)
        self.assertEqual(full["000001"]["text"],"chair. lamp. night stand.")
        self.assertEqual(full["000002"]["labels"],["lamp"])
        empty=frame_prompts(frames[:1],None,"B",lambda:[(1,dict(sequenceName="a",groundtruth3DBB=[]))])
        self.assertEqual(empty["000001"],dict(labels=[],text=""))
        with self.assertRaises(ValueError):
            frame_prompts(frames,None,"A",forbidden)
        with self.assertRaises(ValueError):
            frame_prompts([dict(id="000001",sequence="b")],names,"B",meta)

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

    def test_small_box_overlap(self):
        # Frame 007890:8. The old float32 clipping gave a physically impossible IoU of 1.
        a=dict(center=[-.00216615577,1.11085284,-.261352035],size=[.0553724,.01344604,.06073188],
               basis=[[-.9858047893,-.1678955549,0],[.1678955549,-.9858047893,0],[0,0,1]])
        b=dict(center=[-.01818181818,1.08181818,-.268181818],size=[.09136251,.06428243,.10909091],
               basis=[[.99503719,.09950372,0],[-.14142136,.98994949,0],[0,0,1]])
        self.assertAlmostEqual(iou(a,b),.05805,places=5)
        self.assertAlmostEqual(iou(a,b),iou(b,a),places=10)
        reversed_basis=[[-v for v in b["basis"][0]],*b["basis"][1:]]
        self.assertAlmostEqual(iou(a,dict(b,basis=reversed_basis)),iou(a,b))
        self.assertEqual(iou(a,dict(b,size=[.1,.2,0])),0.)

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
