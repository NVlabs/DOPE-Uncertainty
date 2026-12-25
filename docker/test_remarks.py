"""Small tests behind the remarks of docker/REPLICATION_LOG.md.

  python docker/test_remarks.py               # tests 1 to 3, needs no weights
  python docker/test_remarks.py --networks    # also test 4, needs /weights (CPU=1 without a GPU)

1. Pose of the authors' stored keypoints, with tiny noise and with other PnP methods.
2. Pearson and Spearman of the authors' tracked results.
3. Centre of the GUAPO samples of one synthetic peak.
4. GUAPO correlation over random seeds, as released and with the centre changed.
The authors' files are used as they are; tests 3 and 4 also use a changed copy.
"""
import argparse
import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import warnings
from types import SimpleNamespace

import cv2
import numpy as np
import yaml
from scipy.stats import pearsonr, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
UQ = os.path.join(ROOT, "uncertainty_quantification")
DOPE = os.path.join(ROOT, "src", "dope", "inference")
sys.path[:0] = [HERE, DOPE]

from check import PAIR, add, load, read_mesh  # noqa: E402
from cuboid import Cuboid3d  # noqa: E402
from cuboid_pnp_solver import CuboidPNPSolver  # noqa: E402

CENTRE = ("""np.array([p[1] + mu_x + OFFSET_DUE_TO_UPSAMPLING,
                            p[0] - mu_y + OFFSET_DUE_TO_UPSAMPLING])""",
          """np.array([p[0] - ran + mu_x + OFFSET_DUE_TO_UPSAMPLING,
                            p[1] - ran + mu_y + OFFSET_DUE_TO_UPSAMPLING])""")
COVARIANCE = ("np.array([[std_x,0],[0,std_y]])", "np.array([[std_x*std_x,0],[0,std_y*std_y]])")


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    found = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(found)
    return found


def detector(name, changes=()):
    """The authors' detector.py, or a temporary copy with some text replaced."""
    path = os.path.join(DOPE, "detector.py")
    if not changes:
        return module(name, path).ObjectDetector
    with open(path) as handle:
        text = handle.read()
    for old, new in changes:
        head, tail = text.rsplit(old, 1)
        text = head + new + tail
    with tempfile.TemporaryDirectory() as folder:
        copy = os.path.join(folder, name + ".py")
        with open(copy, "w") as handle:
            handle.write(text)
        return module(name, copy).ObjectDetector


def config():
    with open(os.path.join(ROOT, "config", "config_pose_webcam_visii.yaml")) as handle:
        return yaml.safe_load(handle)


def solver_for(frame, name="Corn"):
    """The authors' PnP solver with the camera of one demo image, as in inference.py."""
    cfg = config()
    camera = load(UQ, "output", "test", frame + ".json")["camera_data"]
    k = camera["intrinsics"]
    matrix = np.array([[k["fx"], 0, k["cx"]], [0, k["fy"], k["cy"]], [0, 0, 1.0]])
    matrix[:2] *= min(1.0, cfg["downscale_height"] / camera["height"])
    return CuboidPNPSolver(name, matrix, Cuboid3d(cfg["dimensions"]["Corn"]))


def correlations(raw, mesh, moved=None):
    """{network: (Spearman, Pearson)} of the disagreement and the ADD error."""
    moved = moved or {}
    names = sorted(raw)
    pose = {m: [moved.get((n, m), (raw[n][m]["loc"], raw[n][m]["quat"])) for n in names] for m in PAIR}
    gap = [add(mesh, a, b) for a, b in zip(pose[PAIR[0]], pose[PAIR[1]])]
    out = {}
    for m in PAIR:
        err = [add(mesh, p, (raw[n][m]["loc gt"], raw[n][m]["quat gt"]))
               for n, p in zip(names, pose[m])]
        out[m] = (spearmanr(gap, err)[0], pearsonr(gap, err)[0])
    return out


def quat_out(quaternion):
    """inference.py with --transform_visii: rot * Rz(-1.57) * Ry(-1.57), y and z negated."""
    def product(a, b):
        w, v, u, t = a[0], a[1:], b[0], b[1:]
        return np.concatenate([[w * u - v @ t], w * t + u * v + np.cross(v, t)])
    x, y, z, w = quaternion
    c, s = np.cos(-0.785), np.sin(-0.785)
    turned = product(product(np.array([w, x, y, z]), np.array([c, 0, 0, s])), np.array([c, 0, s, 0]))
    return (turned * [1, 1, -1, -1]).tolist()


def test_pnp(raw, mesh, trials):
    print("== 1. PnP on the authors' stored keypoints (OpenCV %s)" % cv2.__version__)
    rng = np.random.default_rng(0)
    methods = {"EPnP": cv2.SOLVEPNP_EPNP, "ITERATIVE": cv2.SOLVEPNP_ITERATIVE}
    if hasattr(cv2, "SOLVEPNP_SQPNP"):
        methods["SQPnP"] = cv2.SOLVEPNP_SQPNP
    poses, loose, steady = {}, {}, {}
    print("   range of the distance to the camera (m) with noise of 1e-5 pixels, %d trials" % trials)
    print("   frame  network    points  stored   EPnP    range     true     error (m) of " + ", ".join(methods))
    for name in sorted(raw):
        frame = name[:-4]
        stored = load(UQ, "output", "test_result", frame + ".json")["objects"]
        solver = solver_for(frame)
        for m in PAIR:
            points = min((o for o in stored if o["class"] == m),
                         key=lambda o: o["reprojection_error"])["raw_cuboid"]
            known = sum(p is not None for p in points)
            truth = np.array(raw[name][m]["loc gt"])
            here = solver.solve_pnp(points)
            tries = []
            for _ in range(trials):
                noisy = [None if p is None else (np.array(p) + rng.normal(0, 1e-5, 2)).tolist()
                         for p in points]
                got = solver.solve_pnp(noisy)
                if got[0] is not None:
                    tries.append((0.01 * np.array(got[0]), quat_out(np.array(got[1]))))
            depth = [t[0][2] for t in tries]
            spread = np.ptp(depth)
            poses[name, m] = (0.01 * np.array(here[0]), quat_out(np.array(here[1])))
            loose[name, m] = tries
            if "SQPnP" in methods:
                other = solver.solve_pnp(points, cv2.SOLVEPNP_SQPNP)
                if other[0] is not None:
                    steady[name, m] = (0.01 * np.array(other[0]), quat_out(np.array(other[1])))
            if spread > 1e-4 or known < 8:
                errors = []
                for flag in methods.values():
                    try:
                        loc = solver.solve_pnp(points, flag)[0]
                    except cv2.error:
                        loc = None
                    errors.append("  none" if loc is None else
                                  "%6.3f" % np.linalg.norm(0.01 * np.array(loc) - truth))
                print("   %s  %-9s %4d   %8.4f %7.4f %8.4f %8.4f    %s" % (
                    frame, m, known, raw[name][m]["loc"][2], poses[name, m][0][2], spread,
                    truth[2], " ".join(errors)))
                if "SQPnP" in methods:
                    other = [solver.solve_pnp(
                        [None if p is None else (np.array(p) + rng.normal(0, 1e-5, 2)).tolist()
                         for p in points], cv2.SOLVEPNP_SQPNP)[0] for _ in range(trials)]
                    other = [0.01 * o[2] for o in other if o is not None]
                    if other:
                        print("          the same range with SQPnP: %.1e m" % np.ptp(other))
    far = [np.linalg.norm(poses[k][0] - raw[k[0]][k[1]]["loc"]) for k in poses]
    print("   stored positions met within 1 micrometre: %d of %d" % (sum(f < 1e-6 for f in far), len(far)))
    calm = max(np.ptp([t[0][2] for t in loose[k]]) for k in loose if k[1] != "Corn" or k[0][:5] not in ("00000", "00100"))
    print("   largest range in the other frames: %.1e m" % calm)
    seen = {m: [] for m in PAIR}
    for i in range(trials):
        now = correlations(raw, mesh, {k: v[i] for k, v in loose.items() if i < len(v)})
        for m in PAIR:
            seen[m].append(now[m])
    for m in PAIR:
        low, high = np.min(seen[m], axis=0), np.max(seen[m], axis=0)
        print("   %-9s with this noise: Spearman %.3f to %.3f, Pearson %.3f to %.3f" % (
            m, low[0], high[0], low[1], high[1]))
    if steady:
        for label, chosen in (("EPnP", poses), ("SQPnP", steady)):
            rho = correlations(raw, mesh, chosen)
            off = {m: np.median([np.linalg.norm(chosen[k][0] - raw[k[0]][m]["loc gt"])
                                 for k in chosen if k[1] == m]) for m in PAIR}
            print("   all frames with %-5s (%d poses): " % (label, len(chosen)) + "; ".join(
                "%s Spearman %.3f, Pearson %.3f, median position error %.4f m" % ((m,) + rho[m] + (off[m],))
                for m in PAIR))


def test_few_points(trials):
    """Perfect keypoints of a known pose: how much does noise of 1e-5 pixels move the result?"""
    print("   perfect keypoints of a known pose (0.88 m), range of the distance (m), median of 50 random subsets")
    solver = solver_for("00100")
    solid = np.array(solver._cuboid3d.get_vertices(), dtype=float)
    rng = np.random.default_rng(0)
    rvec, tvec = np.array([0.4, 0.7, 0.2]), np.array([-6.0, 2.0, 88.0])
    exact = cv2.projectPoints(solid, rvec, tvec, solver._camera_intrinsic_matrix, np.zeros(4))[0][:, 0]
    flags = {"EPnP": cv2.SOLVEPNP_EPNP}
    if hasattr(cv2, "SOLVEPNP_SQPNP"):
        flags["SQPnP"] = cv2.SOLVEPNP_SQPNP
    for count in (4, 5, 6, 7, 9):
        spread = {k: [] for k in flags}
        for _ in range(50):
            keep = rng.permutation(9)[:count]
            for k, flag in flags.items():
                depth = []
                for _ in range(trials // 10):
                    noisy = exact[keep] + rng.normal(0, 1e-5, (count, 2))
                    ok, _, t = cv2.solvePnP(solid[keep], noisy, solver._camera_intrinsic_matrix,
                                            np.zeros(4), flags=flag)
                    if ok:
                        depth.append(0.01 * t[2, 0])
                spread[k].append(np.ptp(depth) if depth else np.nan)
        print("     %d points: %s" % (count, ", ".join(
            "%s %.1e" % (k, np.nanmedian(v)) for k, v in spread.items())))


def test_summary(raw, mesh):
    print("== 2. The authors' tracked results")
    summary = load(UQ, "output", "test_result", "correlation_summary.json")
    calm = {n: raw[n] for n in raw if n[:5] not in ("00000", "00100")}
    for m in PAIR:
        s, p = correlations(raw, mesh)[m]
        s2, p2 = correlations(calm, mesh)[m]
        print("   %-9s ensemble in the summary %.3f; Pearson %.3f, Spearman %.3f; without the two "
              "frames Pearson %.3f, Spearman %.3f; score %.3f, GUAPO %.3f" % (
                  m, float(summary[m]["Corn, Corn_full"]), p, s, p2, s2,
                  float(summary[m]["score"]), float(summary[m]["GUAPO (loc)"])))


def test_centre():
    import torch
    print("== 3. GUAPO samples of one synthetic peak at column 30, row 12 (50 x 50 map)")
    rows, cols = np.mgrid[0:50, 0:50]
    peak = np.exp(-((cols - 30) ** 2 + (rows - 12) ** 2) / (2 * 2.0 ** 2))
    maps = torch.zeros(9, 50, 50)
    maps[8] = torch.tensor(peak)
    settings = SimpleNamespace(sigma=3, thresh_map=0.01, thresh_points=0.1, thresh_angle=0.5, threshold=0.5)
    for label, changes in (("as released", ()), ("centre changed", (CENTRE,))):
        np.random.seed(0)
        found = detector("one", changes).find_objects(
            maps, torch.zeros(16, 50, 50), settings, run_sampling=True, num_sample=20000,
            OFFSET_DUE_TO_UPSAMPLING=0)[0][0]
        print("   %-15s keypoint (x, y) = (%.2f, %.2f), mean of the samples (%.2f, %.2f)" % (
            (label,) + tuple(found[0]) + tuple(found[4][-1].mean(axis=0))))


def test_seeds(raw, mesh, weights, seeds):
    print("== 4. GUAPO on the 21 demo images, %d random seeds (Spearman with the ADD error)" % seeds)
    if os.environ.get("CPU", "0") == "1":
        module("cpu_mode", os.path.join(HERE, "cpu", "sitecustomize.py"))
    # torchvision's VGG19 is asked for when the "full" network is built (see fetch_weights.sh)
    import torch
    hub = tempfile.mkdtemp()
    os.makedirs(os.path.join(hub, "checkpoints"))
    os.symlink(os.path.join(weights, "vgg19-dcbb9e9d.pth"), os.path.join(hub, "checkpoints", "vgg19-dcbb9e9d.pth"))
    torch.hub.set_dir(hub)
    base = module("base", os.path.join(DOPE, "detector.py"))
    variants = {"as released": base.ObjectDetector,
                "centre changed": detector("centre", (CENTRE,)),
                "centre and covariance": detector("both", (CENTRE, COVARIANCE))}
    cfg = config()
    settings = SimpleNamespace(run_sampling=True, threshold=0.5, **{
        k: cfg[k] for k in ("thresh_angle", "thresh_map", "sigma", "thresh_points")})
    replay = base.ObjectDetector.find_object_poses
    for m in PAIR:
        with contextlib.redirect_stdout(io.StringIO()):
            net = base.ModelData(m, os.path.join(weights, m + ".pth"))
            net.load_net_model()
        kept, names = [], sorted(raw)
        base.ObjectDetector.find_object_poses = staticmethod(
            lambda *a, _kept=kept, **k: _kept.append((a, k)) or [])
        for name in names:
            image = cv2.imread(os.path.join(UQ, "output", "test", name))[..., ::-1].copy()
            size = cfg["downscale_height"]
            image = cv2.resize(image, (size, size))
            base.ObjectDetector.detect_object_in_image(
                net.net, solver_for(name[:-4], m), image, settings, full="full" in m, run_sampling=True)
        base.ObjectDetector.find_object_poses = staticmethod(replay)
        err = [add(mesh, (raw[n][m]["loc"], raw[n][m]["quat"]),
                   (raw[n][m]["loc gt"], raw[n][m]["quat gt"])) for n in names]
        for label, which in variants.items():
            rho = []
            for seed in range(seeds):
                np.random.seed(seed)
                spread = []
                for args, kwargs in kept:
                    with contextlib.redirect_stdout(io.StringIO()):
                        found = which.find_object_poses(*args, **kwargs)
                    best = min(found, key=reprojection)
                    spread.append(sum(best["uncertainty"][:3]))
                rho.append(spearmanr(spread, err)[0])
            print("   %-9s %-22s mean %.2f, from %.2f to %.2f" % (
                m, label, np.mean(rho), min(rho), max(rho)), flush=True)


def reprojection(found):
    return sum(np.linalg.norm(np.array(a) - np.array(b))
               for a, b in zip(found["projected_points"], found["raw_points"]) if b is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--networks", action="store_true", help="also test 4")
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--seeds", type=int, default=20)
    opt = parser.parse_args()
    warnings.filterwarnings("ignore")
    raw = load(UQ, "output", "test_result", "raw_data.json")
    mesh = read_mesh(os.path.join(ROOT, "content/models/grocery/Corn/google_16k/textured_simple.obj"))
    test_pnp(raw, mesh, opt.trials)
    test_few_points(opt.trials)
    test_summary(raw, mesh)
    test_centre()
    if opt.networks:
        test_seeds(raw, mesh, os.environ.get("WEIGHTS", "/weights"), opt.seeds)


if __name__ == "__main__":
    main()
