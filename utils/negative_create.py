from sklearn.neighbors import NearestNeighbors
import numpy as np
from scipy.spatial import cKDTree

def compute_vector_sum(points, k = 8):
    nn = NearestNeighbors(n_neighbors=k+1).fit(points)
    _, idx = nn.kneighbors(points)
    vector_cal = np.zeros_like(points, dtype=np.float32)
    for i in range(points.shape[0]):
        neigh_pts = points[idx[i, 1:]]
        vector_cal[i] = (neigh_pts - points[i]).sum(0)
    magnitudes = np.linalg.norm(vector_cal, axis=1)
    return vector_cal, magnitudes


def estimate_spacing(points, percentile = 50):
    nn = NearestNeighbors(n_neighbors=2).fit(points)
    dists, _ = nn.kneighbors(points)
    nearest = dists[:, 1]
    return np.percentile(nearest, percentile)


def sample_outside_points(points, vector_cal, magnitudes, dis, levels = (1, 3, 5, 7, 9), mag_thresh = None):
    if mag_thresh is None:
        mag_thresh = magnitudes.max() / 100.0
    elif isinstance(mag_thresh, str) and mag_thresh.endswith("p"):
        mag_thresh = np.percentile(magnitudes, float(mag_thresh[:-1]))

    mask = magnitudes > mag_thresh
    sel_points = points[mask]                                       
    sel_vectors = -vector_cal[mask]
    sel_vectors /= np.linalg.norm(sel_vectors, axis=1, keepdims=True) + 1e-9

    new_pts = []
    for step in levels:
        new_pts.append(sel_points + sel_vectors * (step * dis))
    return sel_points, np.vstack(new_pts)


def filter_new_points(new_pts, original, dis_ref, box_low = -1.0, box_high = 1.0):

    in_box = np.all((new_pts >= box_low) & (new_pts <= box_high), axis=1)
    nn = NearestNeighbors(n_neighbors=1).fit(original)
    dists, _ = nn.kneighbors(new_pts)
    far_enough = dists[:, 0] > 2.0 * dis_ref

    keep = in_box & far_enough
    return new_pts[keep]


def sample_outside_points_iterable(points, vector_cal, magnitudes, dis, levels=(5, 200, 5), mag_thresh=None):

    if not hasattr(levels, "__iter__"):
        raise TypeError("levels should be format: (start, end, interval)")

    if len(levels) == 3 and all(isinstance(x, (int, float)) for x in levels):
        start, end, interval = levels
        if interval == 0:
            raise ValueError("interval cannot be 0")
        levels = np.arange(start, end + interval * 0.5, interval) 
    else:
        levels = np.asarray(levels, dtype=float)

    if mag_thresh is None:
        mag_thresh = magnitudes.max() / 100.0
    elif isinstance(mag_thresh, str) and mag_thresh.endswith("p"):
        mag_thresh = np.percentile(magnitudes, float(mag_thresh[:-1]))

    mask = magnitudes > mag_thresh
    sel_points  = points[mask]
    sel_vectors = -vector_cal[mask]
    sel_vectors /= np.linalg.norm(sel_vectors, axis=1, keepdims=True) + 1e-9

    new_pts = [sel_points + sel_vectors * (step * dis) for step in levels]
    return sel_points, np.vstack(new_pts)



def sample_outside_points_fast(points,
                               vectors,
                               magnitudes,
                               dis,
                               levels=(1, 3, 5, 7, 9),         
                               box_low=-1.0,
                               box_high=1.0,
                               mag_thresh="percent@90",
                               nn_mul=2.0):

    if not hasattr(levels, "__iter__"):
        raise TypeError(
            "levels must be (start, end, interval) or an iterable such as [1, 3, 5]"
        )

    if len(levels) == 3 and all(isinstance(x, (int, float)) for x in levels):
        start, end, interval = levels
        if interval == 0:
            raise ValueError("interval must not be 0")
        levels = np.arange(start, end + interval * 0.5, interval, dtype=float)
    else:
        levels = np.asarray(levels, dtype=float)

    if isinstance(mag_thresh, str) and mag_thresh.startswith("percent@"):
        p = float(mag_thresh.split("@")[1])
        thr = np.percentile(magnitudes, p)
    else:
        thr = float(mag_thresh)

    mask = magnitudes > thr                   
    sel_pts = points[mask]
    sel_vec = -vectors[mask]

    sel_vec /= np.linalg.norm(sel_vec, axis=1, keepdims=True) + 1e-9

    tree = cKDTree(points) 
    r2 = (nn_mul * dis) ** 2 

    new_accum = []
    r = np.sqrt(r2)

    for p0, v in zip(sel_pts, sel_vec):
        for k in levels:
            q = p0 + v * (k * dis)

            if (q < box_low).any() or (q > box_high).any():
                break

            if tree.query_ball_point(q, r=r):
                break

            new_accum.append(q)

    new_pts = np.vstack(new_accum).astype(np.float32) if new_accum else np.empty((0, 3), dtype=np.float32)
    return sel_pts.astype(np.float32), new_pts



def _parse_levels(levels):
    if hasattr(levels, "__iter__") and len(levels) == 3 and all(isinstance(x, (int, float)) for x in levels):
        start, end, step = levels
        if step == 0:
            raise ValueError("levels step must not be 0")
        return np.arange(start, end + step*0.5, step, dtype=float)
    arr = np.asarray(levels, dtype=float)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("levels must be a three-item tuple or a one-dimensional array")
    return arr

def sample_outside_points_first_outside(
    points, vectors, magnitudes, dis,
    levels=(1,3,5,7,9),
    box_low=-1.0, box_high=1.0,
    mag_thresh="percent@90",
    nn_mul=2.0,
    k_local=8,
):
    L = _parse_levels(levels)
    if isinstance(mag_thresh, str) and mag_thresh.startswith("percent@"):
        p = float(mag_thresh.split("@")[1])
        thr = np.percentile(magnitudes, p)
    else:
        thr = float(mag_thresh)

    mask = magnitudes > thr
    anchors = points[mask]
    dirs = -vectors[mask]
    if anchors.size == 0:
        return np.empty((0,3), np.float32), np.empty((0,3), np.float32)

    nrm = np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs = dirs / (nrm + 1e-9)

    tree = cKDTree(points)

    k_local = max(1, min(int(k_local), points.shape[0]-1))
    nn = NearestNeighbors(n_neighbors=k_local+1).fit(points)
    dloc, _ = nn.kneighbors(anchors)
    dis_local = dloc[:, 1:].mean(axis=1)
    radii = nn_mul * dis_local

    cal_edgs = []
    first_outside = []

    for i, (p0, v) in enumerate(zip(anchors, dirs)):
        r_i = radii[i]
        prev_q = p0
        edge_found = False

        for k in L:
            q = p0 + v * (k * float(dis))
            if (q < box_low).any() or (q > box_high).any():
                break

            d = tree.query(q, k=1)[0]  # 最近距离
            if d > r_i:
                cal_edgs.append(prev_q)
                first_outside.append(q)
                edge_found = True
                break
            prev_q = q

        if not edge_found:
            cal_edgs.append(prev_q)
            first_outside.append(prev_q)

    return np.asarray(cal_edgs, np.float32), np.asarray(first_outside, np.float32)


