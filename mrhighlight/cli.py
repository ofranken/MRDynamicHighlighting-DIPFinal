from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from . import evaluate, pipeline, synthetic
from .dataset import Scene
from .segmenters import REGISTRY
from .sources import VideoSource, resize_max_side

DEFAULT_METHODS = ["canny", "canny_tuned", "grabcut"]


def cmd_extract(a):
    scene = Scene(a.scene)
    scene.init(condition=a.condition, source=str(a.video))
    src = VideoSource(int(a.video) if a.video.isdigit() else a.video, a.every, a.max_frames)
    n = 0
    for fr in src:
        cv2.imwrite(str(scene.frames_dir / fr.name), resize_max_side(fr.image, a.max_side))
        n += 1
    print(f"wrote {n} frames to {scene.frames_dir}")


def cmd_boxes(a):
    from .boxeditor import annotate_boxes
    annotate_boxes(Scene(a.scene), a.ids)


def cmd_masks(a):
    from .annotate import annotate_masks
    annotate_masks(Scene(a.scene), redo=a.redo, back=a.back)


def cmd_run(a):
    for s in a.scene:
        pipeline.run_scene(Scene(s), a.methods)


def cmd_eval(a):
    rows = []
    for s in a.scene:
        rows += pipeline.evaluate_scene(Scene(s), a.methods, a.tol)
    if not rows:
        raise SystemExit("nothing to evaluate (need gt masks and `run` output)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    evaluate.write_csv(rows, out / "per_object.csv")
    summary = evaluate.summarize(rows)
    evaluate.write_csv(summary, out / "summary.csv")
    print(evaluate.format_table(summary))
    print(f"\nwrote {out / 'per_object.csv'} and {out / 'summary.csv'}")


def cmd_tune(a):
    from . import tune
    rep = tune.run_tuning(a.scene, a.out, a.workers)
    print(tune.format_report(rep))


def cmd_viewer(a):
    from .viewer import build_viewer
    page = build_viewer(a.scene, a.methods, a.out, a.tol)
    if a.open:
        import webbrowser
        webbrowser.open(page.resolve().as_uri())


def cmd_sweep(a):
    from . import sweep
    rows = sweep.run_sweep(a.scene, a.methods, a.slops, a.repeats, a.seed, a.tol, a.workers)
    if not rows:
        raise SystemExit("nothing to sweep (need boxes' ground-truth masks)")
    sweep.write_outputs(rows, a.out)
    print(sweep.format_table(sweep.summarize(rows), a.methods, a.slops))
    print(f"\nwrote {a.out}/slop_sweep_summary.csv and slop_sweep_raw.csv")


def cmd_synth(a):
    for cond in ("simple", "cluttered"):
        synthetic.make_scene(Path(a.out) / f"synthetic_{cond}", cond, a.frames, seed=a.seed)
    print(f"wrote synthetic_simple and synthetic_cluttered under {a.out}")


def build_parser():
    p = argparse.ArgumentParser(prog="mrhighlight", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("extract", help="pull frames from a video (or webcam index) into a scene folder")
    s.add_argument("video")
    s.add_argument("scene")
    s.add_argument("--condition", choices=["simple", "cluttered", "occluded"], default="simple")
    s.add_argument("--every", type=int, default=15, help="keep every Nth frame")
    s.add_argument("--max-frames", type=int, default=20)
    s.add_argument("--max-side", type=int, default=1280, help="downscale so the longest side <= this (0 = off)")
    s.set_defaults(fn=cmd_extract)

    s = sub.add_parser("annotate-boxes", help="draw the stand-in detector boxes by hand")
    s.add_argument("scene")
    s.add_argument("--ids", nargs="+", help="object ids (keys 1-9 pick one); default <scene prefix>1, e.g. bottle1")
    s.set_defaults(fn=cmd_boxes)

    s = sub.add_parser("annotate-masks", help="hand-label ground-truth outlines (polygon clicks)")
    s.add_argument("scene")
    s.add_argument("--redo", action="store_true", help="start from the first object instead of the first unlabeled")
    s.add_argument("--back", type=int, default=0, help="start N objects before the first unlabeled one")
    s.set_defaults(fn=cmd_masks)

    s = sub.add_parser("run", help="segment every box with each method; writes masks, overlays, JSON packets")
    s.add_argument("scene", nargs="+")
    s.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=sorted(REGISTRY))
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("evaluate", help="IoU / boundary-F1 vs. ground truth, grouped by simple vs cluttered")
    s.add_argument("scene", nargs="+")
    s.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=sorted(REGISTRY))
    s.add_argument("--tol", type=float, default=3.0, help="boundary-F1 tolerance in pixels")
    s.add_argument("--out", default="results")
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("tune", help="grid-search Canny params; cross-validated by object (bottle vs pencil)")
    s.add_argument("scene", nargs="+")
    s.add_argument("--out", default="results")
    s.add_argument("--workers", type=int, default=None)
    s.set_defaults(fn=cmd_tune)

    s = sub.add_parser("viewer", help="HTML page: all methods' outlines side by side per object")
    s.add_argument("scene", nargs="+")
    s.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=sorted(REGISTRY))
    s.add_argument("--out", default="results/viewer")
    s.add_argument("--tol", type=float, default=3.0)
    s.add_argument("--open", action="store_true", help="open in your default browser")
    s.set_defaults(fn=cmd_viewer)

    s = sub.add_parser("sweep", help="box-slop sweep: accuracy vs. how loosely the box fits (from GT tight boxes)")
    s.add_argument("scene", nargs="+")
    s.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=sorted(REGISTRY))
    s.add_argument("--slops", nargs="+", type=float, default=[0.0, 0.05, 0.10, 0.20],
                   help="max edge shift as a fraction of box size")
    s.add_argument("--repeats", type=int, default=3, help="random boxes per object per slop level")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--tol", type=float, default=3.0)
    s.add_argument("--workers", type=int, default=None)
    s.add_argument("--out", default="results")
    s.set_defaults(fn=cmd_sweep)

    s = sub.add_parser("synth", help="generate synthetic scenes (with ground truth) to smoke-test the pipeline")
    s.add_argument("--out", default="data")
    s.add_argument("--frames", type=int, default=4)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_synth)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    a.fn(a)
    return 0
