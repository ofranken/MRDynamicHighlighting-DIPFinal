"""Interactive OpenCV tool for the hand-labeled ground-truth outlines (boxes: boxeditor.py).

These need a display, so they are not covered by the automated tests.
"""
from __future__ import annotations

import cv2
import numpy as np

from .dataset import Scene
from .geometry import polygon_to_mask

WIN = "mrhighlight"


def annotate_masks(scene: Scene, redo: bool = False, back: int = 0) -> None:
    """Outline each boxed object with polygon clicks.

    Left-click: add vertex | right-click / BACKSPACE: undo vertex | ENTER: save polygon
    (overwrites any existing mask) | n or s: next, keeping the existing mask | b: previous | q: quit.
    The view is zoomed to the box; an already-saved mask is shown as a green tint.
    Masks are written to disk the moment you press ENTER. Starts at the first unlabeled
    object (minus `back` objects, or at the very first with redo=True).
    """
    anns = scene.load_annotations()
    if not anns:
        return
    first_todo = next((k for k, a in enumerate(anns) if not scene.gt_path(a).exists()), len(anns))
    i = 0 if redo else max(0, first_todo - back)
    cv2.namedWindow(WIN)
    try:
        while 0 <= i < len(anns):
            res = _trace(scene, anns[i], f"{i + 1}/{len(anns)}")
            if res == "quit":
                break
            i = max(0, i - 1) if res == "back" else i + 1
    finally:
        cv2.destroyAllWindows()


def _trace(scene: Scene, ann, progress: str) -> str:
    img = scene.load_frame(ann.frame)
    h, w = img.shape[:2]
    cb = ann.box.pad(0.2, w, h)
    crop = img[cb.y0:cb.y1, cb.x0:cb.x1]
    zoom = max(1.0, min(1400 / crop.shape[1], 900 / crop.shape[0]))
    view = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)

    existing = scene.load_gt(ann)
    if existing is not None:  # show the saved mask so a revisit is informed
        m = cv2.resize(existing[cb.y0:cb.y1, cb.x0:cb.x1], (view.shape[1], view.shape[0]), interpolation=cv2.INTER_NEAREST)
        tint = view.copy()
        tint[m > 0] = (0.65 * tint[m > 0] + 0.35 * np.array((0, 255, 0))).astype(np.uint8)
        view = tint

    pts: list[tuple[int, int]] = []
    status = "saved mask shown in green" if existing is not None else "no mask yet"
    help_line = "click=vertex  ENTER=save  BKSP/right-click=undo  n=next  b=back  q=quit"

    def render():
        vis = view.copy()
        if pts:
            cv2.polylines(vis, [np.array(pts, np.int32)], False, (0, 0, 255), 2)
            for p in pts:
                cv2.circle(vis, p, 3, (0, 255, 255), -1)
        for row, t in enumerate((f"{ann.key}  ({progress})  {status}", help_line)):
            cv2.putText(vis, t, (8, 22 + 22 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
            cv2.putText(vis, t, (8, 22 + 22 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow(WIN, vis)

    def on_mouse(event, mx, my, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append((mx, my))
        elif event == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()
        render()

    cv2.setMouseCallback(WIN, on_mouse)
    render()
    while True:
        k = cv2.waitKey(30) & 0xFF
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            return "quit"
        if k == 8 and pts:
            pts.pop()
            render()
        elif k in (13, 10) and len(pts) >= 3:
            full = [(cb.x0 + px / zoom, cb.y0 + py / zoom) for px, py in pts]
            scene.save_gt(ann, polygon_to_mask(np.round(full).astype(int), w, h))
            return "next"
        elif k in (ord("n"), ord("s")):
            return "next"
        elif k == ord("b"):
            return "back"
        elif k == ord("q"):
            return "quit"
