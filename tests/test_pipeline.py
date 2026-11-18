import json

import numpy as np

from mrhighlight import evaluate, export, pipeline, synthetic
from mrhighlight.dataset import Scene
from mrhighlight.geometry import BBox, mask_to_contours, polygon_to_mask
from mrhighlight.segmenters import make


def test_bbox_pad_and_clip():
    b = BBox(10, 10, 50, 30).pad(0.5, 60, 40)
    assert b == BBox(0, 0, 60, 40)


def test_metrics_basic():
    a = polygon_to_mask([(0, 0), (9, 0), (9, 9), (0, 9)], 20, 20)
    assert evaluate.iou(a, a) == 1.0
    assert evaluate.boundary_f1(a, a) == 1.0
    assert evaluate.iou(a, np.zeros_like(a)) == 0.0
    shifted = np.roll(a, 1, axis=1)
    assert 0.5 < evaluate.iou(a, shifted) < 1.0
    assert evaluate.boundary_f1(a, shifted, tol_px=2) == 1.0


def test_segmenters_return_contained_masks(tmp_path):
    scene = synthetic.make_scene(tmp_path / "s", "simple", n_frames=2)
    for method in ("canny", "grabcut", "watershed", "chanvese"):
        seg = make(method)
        for a in scene.load_annotations():
            img = scene.load_frame(a.frame)
            m = seg.segment(img, a.box)
            assert m.shape == img.shape[:2] and m.dtype == np.uint8
            assert not (m[a.box.mask(img.shape[1], img.shape[0]) == 0] > 0).any()
            assert evaluate.iou(m, scene.load_gt(a)) > 0.7, (method, a.key)


def test_end_to_end_and_packet_schema(tmp_path):
    scene = synthetic.make_scene(tmp_path / "s", "cluttered", n_frames=2)
    pipeline.run_scene(scene, ["canny"])
    rows = pipeline.evaluate_scene(scene, ["canny"])
    assert len(rows) == 4
    summary = evaluate.summarize(rows)
    assert summary[0]["condition"] == "cluttered"
    pkt = json.loads(next((tmp_path / "s" / "runs" / "canny" / "packets").glob("*.json")).read_text())
    assert pkt["version"] == export.SCHEMA_VERSION
    for o in pkt["objects"]:
        assert all(0 <= v <= 1 for v in o["box"])
        assert all(0 <= x <= 1 and 0 <= y <= 1 for c in o["contours"] for x, y in c)


def test_empty_mask_is_not_ok():
    pkt = export.object_packet("a", "a", "m", BBox(0, 0, 5, 5), np.zeros((10, 10), np.uint8), 1.0)
    assert pkt["ok"] is False and pkt["contours"] == []
    assert mask_to_contours(np.zeros((10, 10), np.uint8)) == []


def test_box_editor_draw_resize_move():
    from mrhighlight.boxeditor import BoxEditor
    ed = BoxEditor(scale=0.5)
    size = (400, 600)
    ed.press(100, 100); ed.drag(200, 300, size); ed.release()          # draw
    assert ed.box == [100, 100, 200, 300] and ed.valid()
    ed.press(200, 200); ed.drag(250, 200, size); ed.release()          # drag right edge
    assert ed.box == [100, 100, 250, 300]
    ed.press(150, 200); ed.drag(170, 220, size); ed.release()          # move inside
    assert ed.box == [120, 120, 270, 320]
    ed.press(270, 320); ed.drag(100, 100, size); ed.release()          # corner dragged past -> normalizes
    assert ed.box[0] < ed.box[2] and ed.box[1] < ed.box[3]
    assert ed.to_bbox(800, 1200).x0 == round(ed.box[0] / 0.5)
    ed.press(399, 599); ed.drag(5000, 5000, size); ed.release()        # new box, drag clamped to view
    assert ed.box[2] <= 399 and ed.box[3] <= 599


def test_canny_options_and_viewer(tmp_path):
    from mrhighlight.segmenters import CannyMorphSegmenter
    from mrhighlight.viewer import build_viewer
    scene = synthetic.make_scene(tmp_path / "s", "simple", n_frames=2)
    a = scene.load_annotations()[0]
    img = scene.load_frame(a.frame)
    for kw in ({"colorspace": "lab"}, {"fallback": "hull", "min_fill": 0.35}):
        m = CannyMorphSegmenter(**kw).segment(img, a.box)
        assert m.shape == img.shape[:2]
    pipeline.run_scene(scene, ["canny", "grabcut"])
    page = build_viewer([str(tmp_path / "s")], ["canny", "grabcut"], str(tmp_path / "v"))
    assert page.exists() and len(list((tmp_path / "v" / "s").glob("*.jpg"))) == 4 * 4


def test_slop_sweep(tmp_path):
    from mrhighlight import sweep
    scene = synthetic.make_scene(tmp_path / "s", "simple", n_frames=2)
    rows = sweep.run_sweep([str(tmp_path / "s")], ["canny"], (0.0, 0.1), repeats=2, workers=1)
    assert {r["slop"] for r in rows} == {0.0, 0.1}
    assert len([r for r in rows if r["slop"] == 0.0]) == 4 and len([r for r in rows if r["slop"] == 0.1]) == 8
    # same seed -> same perturbed boxes -> identical results
    rows2 = sweep.run_sweep([str(tmp_path / "s")], ["canny"], (0.0, 0.1), repeats=2, workers=1)
    assert [r["iou"] for r in rows] == [r["iou"] for r in rows2]
    a = scene.load_annotations()[0]
    b = sweep.perturb(sweep.tight_box(scene.load_gt(a)), 0.2, np.random.default_rng(1), 640, 480)
    assert b.w >= 8 and b.h >= 8
