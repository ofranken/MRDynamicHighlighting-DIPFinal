# Unity / Quest integration (deferred)

The Python code is the *research* implementation. These are the seams that keep it
compatible with a later Unity client; nothing here needs to be built yet.

## Seams already in place

| Concern | Where | Notes |
|---|---|---|
| Frame input | `sources.FrameSource` / `Frame` | Any producer of BGR frames works. `Frame.camera` is reserved for intrinsics + pose (needed for the 3D stretch goal). |
| Detector stand-in | `boxes.json` / `BBox` | Hand-drawn boxes today; a YOLO detector later emits the same `(x0,y0,x1,y1)` pixels. |
| Segmenter contract | `segmenters/base.py` | `(BGR image, box) -> uint8 mask`, mask inside box, empty = failure. Small enough to re-implement in C# (OpenCVForUnity has `Imgproc.Canny`, `Imgproc.grabCut`, `morphologyEx`, `findContours`). |
| Output to the headset | `export.py` | Per-frame JSON "highlight packet" in normalized coords; contours are Douglas-Peucker simplified. |

## Two ways to run it from Unity

1. **Sidecar (fastest to try):** Unity sends a JPEG + box over a local socket/HTTP to a
   small Python server wrapping `make(method).segment(...)` + `export.object_packet(...)`,
   and draws the returned contour. Latency is fine for validating the idea; not for shipping.
2. **Port:** reimplement the Canny+morphology method in C# with OpenCVForUnity (it is a
   short function: per-channel Canny, closing, flood fill from the border). GrabCut is also
   in OpenCV, but ~30 ms/object on desktop will be slower on a Quest.

## Things to handle on the Unity side

* **y flip:** packets use a top-left origin; Unity textures use bottom-left. Use `y' = 1 - y`.
* **Passthrough Camera API frames** have their own resolution, lens distortion and a
  pose at capture time. Keep the capture timestamp so the outline can be reprojected to the
  correct head pose (overlay latency is the main practical problem for real-time highlight).
* **Rendering:** draw the contour as a `LineRenderer` on a quad at the object's depth, or use
  the 3D step (box + depth/scene mesh) once that exists.
* Run segmentation on a background thread; process only when the detector box changes
  substantially, and smooth contours over time to reduce flicker.
