"""SUN RGB-D upright depth coordinates, metres. Box basis vectors are rows."""
import numpy as np


def decode(raw):
    if raw.dtype != np.uint16 or raw.ndim != 2:
        raise ValueError("Expected a SUN RGB-D uint16 depth image")
    return np.minimum(((raw >> 3) | (raw << 13)).astype(float)/1000, 8)


def backproject(x, y, depth, K, tilt):
    # SUNRGBDtoolbox uses 1-based pixel centres.
    points = np.column_stack(((x+1-K[0, 2])*depth/K[0, 0], depth,
                              -(y+1-K[1, 2])*depth/K[1, 1]))
    return points @ tilt.T


def project(points, K, tilt):
    x, z, neg_y = (points @ tilt).T
    if np.any(z <= 0):
        return None
    return np.column_stack((x*K[0, 0]/z+K[0, 2]-1, -neg_y*K[1, 1]/z+K[1, 2]-1))


def fit(xyxy, depth, K, tilt, trim=5):
    x0, y0 = np.floor(xyxy[:2]).astype(int)
    x1, y1 = np.ceil(xyxy[2:]).astype(int)
    y, x = np.nonzero(depth[y0:y1, x0:x1] > 0)
    if len(x) < 30:
        return None
    x, y = x+x0, y+y0
    p = backproject(x, y, depth[y, x], K, tilt)
    # Caller sets excluded pixels to zero. Estimate yaw in the horizontal plane.
    u, v = np.linalg.eigh(np.cov(p[:, :2], rowvar=False))[1][:, -1]
    basis = np.array([[u, v, 0], [-v, u, 0], [0, 0, 1]])
    lo, hi = np.percentile(p @ basis.T, [trim, 100-trim], axis=0)
    if np.any(hi-lo < 1e-5):
        return None
    return dict(center=(((lo+hi)/2) @ basis).tolist(), size=(hi-lo).tolist(),
                basis=basis.tolist(), points=len(x))


def corners(box):
    signs = np.array([[a, b, c] for c in (-1, 1)
                      for a, b in [(-1,-1), (1,-1), (1,1), (-1,1)]])
    return box["center"] + (signs * np.asarray(box["size"])/2) @ np.asarray(box["basis"])


def intersection_area(p, q):
    """Double-precision convex clipping, including nearly parallel edges."""
    def cross(u,v):
        return u[0]*v[1]-u[1]*v[0]
    if (p.max(axis=0)<=q.min(axis=0)).any() or (q.max(axis=0)<=p.min(axis=0)).any():
        return 0.
    orientation=cross(q[1]-q[0],q[2]-q[0])
    if not orientation:
        return 0.
    sign=1 if orientation>0 else -1
    for j,end in enumerate(q):
        origin=q[j-1]
        edge=end-origin
        clipped=[]
        prev=p[-1]
        d=sign*cross(edge,prev-origin)
        for pt in p:
            e=sign*cross(edge,pt-origin)
            if (d>=0)!=(e>=0):
                clipped.append(prev+(pt-prev)*(d/(d-e)))
            if e>=0:
                clipped.append(pt)
            prev,d=pt,e
        if len(clipped)<3:
            return 0.
        p=clipped
    return abs(sum(cross(p[i-1]-p[0],p[i]-p[0]) for i in range(2,len(p))))*.5


def iou(a, b):
    if min(a["size"])<=0 or min(b["size"])<=0:
        return 0.
    pa, pb = corners(a), corners(b)
    height = min(pa[:, 2].max(), pb[:, 2].max()) - max(pa[:, 2].min(), pb[:, 2].min())
    if height <= 0:
        return 0.
    area = intersection_area(pa[:4,:2], pb[:4,:2])
    volume = np.prod(a["size"])+np.prod(b["size"])
    inter = max(0., area)*height
    return float(np.clip(inter/(volume-inter), 0., 1.))
