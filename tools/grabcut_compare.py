"""Compare the C# GrabCut port (GrabCutLite) with OpenCV's GrabCut on saved scenes.

Usage (from the repo root, after tools/grabcut_test/build.ps1):
    python tools/grabcut_compare.py data/quest_mug_simple data/quest_spoon_simple --work-side 256
For every hand-drawn box: runs OpenCV (the Python pipeline's GrabCut) and the C# port on the same crop,
then reports IoU vs. the hand-traced outline for both, IoU between the two, and C# time.
"""
import argparse
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mrhighlight.dataset import Scene
from mrhighlight.evaluate import iou
from mrhighlight.geometry import largest_component
from mrhighlight.segmenters.grabcut import GrabCutSegmenter

UNITY = Path(r"C:\Program Files\Unity\Hub\Editor\6000.0.66f2\Editor\Data\NetCoreRuntime\dotnet.exe")
DLL = Path(__file__).parent / "grabcut_test" / "bin" / "grabcut_test.dll"


def prep(image, box, margin, work_side):
    """Same crop / downscale as GrabCutSegmenter.segment, returns what the C# side needs."""
    h, w = image.shape[:2]
    box = box.clip(w, h)
    cb = box.pad(margin, w, h)
    crop = image[cb.y0:cb.y1, cb.x0:cb.x1]
    s = min(1.0, work_side / max(crop.shape[:2]))
    if s < 1.0:
        crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    rect = (round((box.x0 - cb.x0) * s), round((box.y0 - cb.y0) * s), max(2, round(box.w * s)), max(2, round(box.h * s)))
    return box, cb, s, crop, rect


def post(fg, image_shape, box, cb, s):
    h, w = image_shape[:2]
    if s < 1.0:
        fg = cv2.resize(fg, (cb.w, cb.h), interpolation=cv2.INTER_NEAREST)
    full = np.zeros((h, w), np.uint8)
    full[cb.y0:cb.y1, cb.x0:cb.x1] = fg
    out = np.zeros((h, w), np.uint8)
    out[box.y0:box.y1, box.x0:box.x1] = full[box.y0:box.y1, box.x0:box.x1]
    return largest_component(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", nargs="+")
    ap.add_argument("--work-side", type=int, default=256)
    ap.add_argument("--iterations", type=int, default=5)
    ap.add_argument("--margin", type=float, default=0.10)
    a = ap.parse_args()

    jobs, meta = [], []
    cv_seg = GrabCutSegmenter(iterations=a.iterations, margin=a.margin, work_side=a.work_side)
    for sp in a.scene:
        sc = Scene(sp)
        for ann in sc.load_annotations():
            gt = sc.load_gt(ann)
            if gt is None:
                continue
            img = sc.load_frame(ann.frame)
            box, cb, s, crop, rect = prep(img, ann.box, a.margin, a.work_side)
            if box.w < 8 or box.h < 8:
                continue
            jobs.append((crop, rect))
            meta.append((sp, ann, img, gt, box, cb, s))
    print(f"{len(jobs)} boxes with ground truth")

    tmp = Path(tempfile.mkdtemp())
    with open(tmp / "in.bin", "wb") as f:
        f.write(struct.pack("<i", len(jobs)))
        for crop, rect in jobs:
            h, w = crop.shape[:2]
            f.write(struct.pack("<7i", w, h, *rect, a.iterations))
            f.write(np.ascontiguousarray(crop).tobytes())
    subprocess.run([str(UNITY), str(DLL), str(tmp / "in.bin"), str(tmp / "out.bin")], check=True)

    rows = []
    poly_iou, poly_n = [], []
    with open(tmp / "out.bin", "rb") as f:
        for (crop, rect), (sp, ann, img, gt, box, cb, s) in zip(jobs, meta):
            ok, ms = struct.unpack("<2i", f.read(8))
            h, w = crop.shape[:2]
            m = np.frombuffer(f.read(w * h), np.uint8).reshape(h, w)
            npts = struct.unpack("<i", f.read(4))[0]
            poly = np.frombuffer(f.read(npts * 8), np.float32).reshape(-1, 2) if npts else np.zeros((0, 2), np.float32)
            # polygon quality: filled polygon vs the largest blob of the raw mask (holes filled)
            ref = largest_component(m)
            ref_filled = ref.copy()
            cnts, _ = cv2.findContours(ref, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(ref_filled, cnts, -1, 255, -1)
            pm = np.zeros_like(m)
            if npts >= 3:
                cv2.fillPoly(pm, [np.round(poly - 0.5).astype(np.int32)], 255)
            poly_iou.append(iou(pm, ref_filled)); poly_n.append(npts)
            cs = post(m, img.shape, box, cb, s) if ok else np.zeros(gt.shape, np.uint8)
            cvm = cv_seg.segment(img, ann.box)
            rows.append((Path(sp).name, ann.key, iou(cvm, gt), iou(cs, gt), iou(cs, cvm), ms))

    by_scene = {}
    for r in rows:
        by_scene.setdefault(r[0], []).append(r)
    print(f"{'scene':26s} {'n':>3s} {'cv2 vs GT':>10s} {'C# vs GT':>10s} {'C# vs cv2':>10s} {'C# ms':>7s}")
    for sc, rs in by_scene.items():
        print(f"{sc:26s} {len(rs):3d} {np.mean([r[2] for r in rs]):10.3f} {np.mean([r[3] for r in rs]):10.3f} "
              f"{np.mean([r[4] for r in rs]):10.3f} {np.mean([r[5] for r in rs]):7.0f}")
    print(f"{'ALL':26s} {len(rows):3d} {np.mean([r[2] for r in rows]):10.3f} {np.mean([r[3] for r in rows]):10.3f} "
          f"{np.mean([r[4] for r in rows]):10.3f} {np.mean([r[5] for r in rows]):7.0f}")
    print(f"outline polygon vs mask: IoU {np.mean(poly_iou):.3f}, {np.mean(poly_n):.0f} points on average")
    print(f"C# time: median {np.median([r[5] for r in rows]):.0f} ms, max {max(r[5] for r in rows)} ms (desktop CPU, not the Quest)")


if __name__ == "__main__":
    main()
