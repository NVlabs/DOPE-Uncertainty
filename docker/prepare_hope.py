"""Convert HOPE-Image validation files to the input layout of inference.py.

Keeps the images with exactly one instance of the object (the paper's rule).
Usage: python prepare_hope.py <hope valid dir> <output dir> [object]
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image
from pyquaternion import Quaternion


def main():
    src, dst = sys.argv[1:3]
    wanted = sys.argv[3] if len(sys.argv) > 3 else "Corn"
    os.makedirs(dst, exist_ok=True)
    count = 0
    for path in sorted(glob.glob(os.path.join(src, "scene_*", "*.json"))):
        with open(path) as handle:
            note = json.load(handle)
        found = [o for o in note["objects"] if o["class"] == wanted]
        if len(found) != 1:
            continue
        pose = np.array(found[0]["pose"])
        # Project the rotation on SO(3): the annotations are slightly rounded
        u, _, vt = np.linalg.svd(pose[:3, :3])
        quat = Quaternion(matrix=u @ vt)
        cam = note["camera"]["intrinsics"]
        out = {
            "camera_data": {"intrinsics": {"fx": cam[0][0], "fy": cam[1][1],
                                           "cx": cam[0][2], "cy": cam[1][2]}},
            "objects": [{"class": wanted, "location": pose[:3, 3].tolist(),
                         "quaternion_xyzw": [quat.x, quat.y, quat.z, quat.w]}]}
        scene = os.path.basename(os.path.dirname(path))
        name = scene + "_" + os.path.basename(path)[:-5]
        with open(os.path.join(dst, name + ".json"), "w") as handle:
            json.dump(out, handle, indent=1)
        Image.open(path[:-5] + "_rgb.jpg").save(os.path.join(dst, name + ".png"))
        count += 1
    print("[hope] %d images with one %s" % (count, wanted))


if __name__ == "__main__":
    main()
