"""Box labeling tool: draw, resize and move boxes on a screen-fitted view.

Mouse: drag on empty space = new box | drag an edge/corner = resize | drag inside = move.
Keys:  ENTER/SPACE = save box | 1-9 = pick object id | u = undo last saved box |
       r = reset current box | n = next frame | b = previous frame | q/ESC = quit (everything saved so far is kept).
The `BoxEditor` state machine has no GUI calls, so it is unit-tested with fake mouse events.
"""
from __future__ import annotations

import cv2
import numpy as np

from .dataset import Annotation, Scene
from .geometry import BBox

WIN = "mrhighlight boxes"
GRAB = 10  # px (display space) within which an edge/corner counts as grabbed


class BoxEditor:
    """Edits one box in display coordinates; `scale` maps display -> image pixels."""

    def __init__(self, scale: float):
        self.scale = scale
        self.box: list[float] | None = None   # [x0, y0, x1, y1] display coords
        self._mode: str | None = None
        self._anchor = (0.0, 0.0)
        self._grab_off = (0.0, 0.0)

    def _hit(self, x, y):
        if self.box is None:
            return None
        x0, y0, x1, y1 = self.box
        if not (x0 - GRAB <= x <= x1 + GRAB and y0 - GRAB <= y <= y1 + GRAB):
            return None
        edges = set()
        if abs(x - x0) <= GRAB: edges.add("l")  # noqa: E701
        if abs(x - x1) <= GRAB: edges.add("r")  # noqa: E701
        if abs(y - y0) <= GRAB: edges.add("t")  # noqa: E701
        if abs(y - y1) <= GRAB: edges.add("b")  # noqa: E701
        if edges:
            return "edge:" + "".join(sorted(edges))
        return "move" if x0 < x < x1 and y0 < y < y1 else None

    def press(self, x, y):
        hit = self._hit(x, y)
        if hit is None:
            self.box, self._mode, self._anchor = [x, y, x, y], "new", (x, y)
        elif hit == "move":
            self._mode, self._grab_off = "move", (x - self.box[0], y - self.box[1])
        else:
            self._mode = hit

    def drag(self, x, y, size):
        if self._mode is None or self.box is None:
            return
        w, h = size
        x, y = min(max(x, 0), w - 1), min(max(y, 0), h - 1)
        if self._mode == "new":
            ax, ay = self._anchor
            self.box = [min(ax, x), min(ay, y), max(ax, x), max(ay, y)]
        elif self._mode == "move":
            bw, bh = self.box[2] - self.box[0], self.box[3] - self.box[1]
            nx = min(max(x - self._grab_off[0], 0), w - 1 - bw)
            ny = min(max(y - self._grab_off[1], 0), h - 1 - bh)
            self.box = [nx, ny, nx + bw, ny + bh]
        else:
            e = self._mode.split(":")[1]
            if "l" in e: self.box[0] = x  # noqa: E701
            if "r" in e: self.box[2] = x  # noqa: E701
            if "t" in e: self.box[1] = y  # noqa: E701
            if "b" in e: self.box[3] = y  # noqa: E701

    def release(self):
        if self.box is not None:
            x0, y0, x1, y1 = self.box
            self.box = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
        self._mode = None

    def valid(self) -> bool:
        return self.box is not None and (self.box[2] - self.box[0]) >= 4 and (self.box[3] - self.box[1]) >= 4

    def to_bbox(self, img_w: int, img_h: int) -> BBox:
        s = self.scale
        return BBox(*[round(v / s) for v in self.box]).clip(img_w, img_h)

    def reset(self):
        self.box, self._mode = None, None


def _fit_scale(h: int, w: int, max_h: int = 900, max_w: int = 1500) -> float:
    return min(1.0, max_h / h, max_w / w)


def annotate_boxes(scene: Scene, ids: list[str] | None = None) -> None:
    ids = ids or [scene.root.name.split("_")[0] + "1"]
    anns = scene.load_annotations()
    names = scene.frame_names()
    done = {a.frame for a in anns}
    # start at the first frame without boxes; 'b'/'n' move freely through all frames
    i = next((k for k, n in enumerate(names) if n not in done), len(names))
    print(f"{scene.root.name}: {len(names) - len(done)} frames to label ({len(done)} already done). ids: {ids}")
    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    try:
        while 0 <= i < len(names):
            res = _edit_frame(scene, anns, names[i], ids, f"{i + 1}/{len(names)}")
            if res == "quit":
                break
            i = max(0, i - 1) if res == "back" else i + 1
    finally:
        cv2.destroyAllWindows()
        scene.save_annotations(anns)
        print(f"saved {len(anns)} boxes to {scene.boxes_path}")


def _edit_frame(scene: Scene, anns: list, name: str, ids: list[str], progress: str) -> str:
    img = scene.load_frame(name)
    ih, iw = img.shape[:2]
    s = _fit_scale(ih, iw)
    view = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
    vh, vw = view.shape[:2]
    ed = BoxEditor(s)
    cur = [0]

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            ed.press(x, y)
        elif event == cv2.EVENT_MOUSEMOVE and flags & cv2.EVENT_FLAG_LBUTTON:
            ed.drag(x, y, (vw, vh))
        elif event == cv2.EVENT_LBUTTONUP:
            ed.drag(x, y, (vw, vh))
            ed.release()

    cv2.setMouseCallback(WIN, on_mouse)
    while True:
        vis = view.copy()
        for a in (x for x in anns if x.frame == name):
            p0, p1 = (round(a.box.x0 * s), round(a.box.y0 * s)), (round(a.box.x1 * s), round(a.box.y1 * s))
            cv2.rectangle(vis, p0, p1, (0, 200, 0), 2)
            cv2.putText(vis, a.id, (p0[0], max(15, p0[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
        if ed.box is not None:
            b = [round(v) for v in ed.box]
            cv2.rectangle(vis, (b[0], b[1]), (b[2], b[3]), (0, 255, 255), 2)
        lines = [f"{name}  ({progress})   id: {ids[cur[0]]}",
                 "drag=new/resize/move  ENTER=save  u=undo  r=reset  b=back  n=next  q=quit"]
        for i, t in enumerate(lines):
            cv2.putText(vis, t, (8, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4)
            cv2.putText(vis, t, (8, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow(WIN, vis)
        k = cv2.waitKey(20) & 0xFF
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            return "quit"
        if k in (13, 10, 32) and ed.valid():
            anns.append(Annotation(name, ids[cur[0]], ids[cur[0]], ed.to_bbox(iw, ih)))
            scene.save_annotations(anns)
            ed.reset()
        elif k == ord("u"):
            mine = [a for a in anns if a.frame == name]
            if mine:
                anns.remove(mine[-1])
                scene.save_annotations(anns)
        elif k == ord("r"):
            ed.reset()
        elif k == ord("n"):
            return "next"
        elif k == ord("b"):
            return "back"
        elif k in (ord("q"), 27):
            return "quit"
        elif ord("1") <= k <= ord("9") and k - ord("1") < len(ids):
            cur[0] = k - ord("1")
