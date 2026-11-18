# MRDynamicHighlighting-DIPFinal

Classical image-processing outlines for mixed-reality instruction: given a bounding box
(what an object detector would give), compute the object's pixel-level outline in a
camera frame, and measure how well that works in simple vs. cluttered scenes.
See `DIP Final Project Proposal.pdf`. This repo covers proposal steps 1-4 on placeholder
footage (phone/online video); Unity/Quest hookup is deferred (see `docs/unity-integration.md`).

## Setup (Windows)

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Workflow

```powershell
$py = ".\.venv\Scripts\python.exe"

# 0. Smoke test with synthetic scenes (no footage needed) -> data/synthetic_*
& $py -m mrhighlight synth
& $py -m mrhighlight run data/synthetic_simple data/synthetic_cluttered
& $py -m mrhighlight evaluate data/synthetic_simple data/synthetic_cluttered

# 1. Capture: pull frames from a video (or a webcam index) into a scene
& $py -m mrhighlight extract my_clip.mp4 data/bottles_simple --condition simple --every 20 --max-frames 15

# 2. Stand-in detector: draw boxes by hand (drag, ENTER, type an id)
& $py -m mrhighlight annotate-boxes data/bottles_simple

# 2b. Answer key: click polygon outlines of each boxed object (zoomed to the box)
& $py -m mrhighlight annotate-masks data/bottles_simple

# 3. Outline: run the methods on every box (masks, overlays, JSON packets -> data/<scene>/runs/<method>/)
& $py -m mrhighlight run data/bottles_simple --methods canny grabcut

# 4. Evaluate: IoU, Dice, precision/recall, boundary-F1, runtime, grouped by condition x method
& $py -m mrhighlight evaluate data/bottles_simple data/bottles_cluttered --out results
```

```powershell
# 5. Compare methods visually: all outlines for the same object side by side
& $py -m mrhighlight viewer data/bottle_simple data/pencil_simple --methods canny canny_tuned grabcut --open

# 6. Tune Canny (2-fold cross-validation by object: bottle <-> pencil), writes segmenters/tuned_canny.json
& $py -m mrhighlight tune data/bottle_simple data/bottle_cluttered data/bottle_holding data/pencil_simple data/pencil_cluttered
& $py -m mrhighlight run data/<scene> --methods canny_tuned
```

```powershell
# 7. Box-slop sweep: accuracy vs. box error, boxes derived from the GT masks (tight box, then random edge shifts)
& $py -m mrhighlight sweep data/bottle_simple data/pencil_simple --methods canny_tuned grabcut --slops 0 0.05 0.1 0.2 0.3 --repeats 3
```

`run` and `evaluate` take several scenes; `evaluate` groups by the `condition`
set at `extract` time (`simple` / `cluttered`). Inspect `runs/<method>/overlays/` to see
*why* a method failed; `results/per_object.csv` has the per-object scores.

## Layout

```
mrhighlight/
  sources.py      FrameSource: video / image folder (Quest feed later)
  dataset.py      scene folder layout, boxes + masks I/O
  annotate.py     OpenCV box + polygon labeling tools (need a display)
  segmenters/     canny (+canny_tuned), grabcut, watershed (box-seeded markers), chanvese (region-based active contour), sam2 (optional, untested scaffold)
  evaluate.py     IoU / Dice / P / R / boundary-F1, summaries
  pipeline.py     run + evaluate over a scene, overlay rendering
  export.py       Unity-friendly per-frame JSON packet (normalized coords)
  synthetic.py    synthetic scenes with perfect ground truth
tests/            pytest
```

Add a method: subclass `Segmenter` (`segmenters/base.py`) and register it in
`segmenters/__init__.py`.

## Status / next steps

- Done: pipeline, two classical methods, metrics, labeling tools, export schema, tests.
- The annotation GUIs have not been exercised (no display in my environment) -- try them first.
- Canny method is a first pass tuned only on synthetic data; expect to tune thresholds,
  margin and closing sizes on real footage.
- Ideas: auto-box via a detector (YOLO), box propagation across video frames, SAM 2
  comparison, temporal smoothing of outlines, 3D projection of the box (stretch).
