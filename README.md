# MRDynamicHighlighting-DIPFinal

Outlines objects in a camera frame from a bounding box (what a detector would give), compares
classical methods (Canny, watershed, Chan-Vese, GrabCut), and shows the best one on a Meta Quest 3.

- `mrhighlight/`, `data/`, `results/`: Python image analysis
- `DynamicMROutlines/`: Unity Quest 3 app

## Python setup

Needs Python 3.10+.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run from the repo root:

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m pytest                                          # check the install
& $py -m mrhighlight run data/pencil_simple --methods canny grabcut
& $py -m mrhighlight evaluate data/pencil_simple data/pencil_cluttered --out results
& $py -m mrhighlight viewer data/pencil_simple --methods canny grabcut --open
```

Use your own footage:

```powershell
& $py -m mrhighlight extract clip.mp4 data/my_scene --condition simple   # frames from video
& $py -m mrhighlight annotate-boxes data/my_scene                        # draw boxes (stand-in detector)
& $py -m mrhighlight annotate-masks data/my_scene                        # trace outlines (answer key)
```

Then `run` and `evaluate` as above. Results land in `results/` (`summary.csv`, `per_object.csv`).
`python -m mrhighlight --help` lists the other commands (`tune`, `sweep`, `synth`).

## Unity setup

1. Install Unity **6000.0.66f2** with the **Android Build Support** module.
2. Open `DynamicMROutlines/` in Unity Hub (the first import takes a while).
3. Switch the build target to Android (File > Build Profiles). Meta XR SDK and the Inference Engine
   are already in `Packages/manifest.json`.
4. On the Quest: enable Developer Mode, connect by USB, then File > Build and Run.
   Scene order is MainMenu, MRPassthroughDataCollector, MROutlining.
5. On first launch, accept the camera permission prompts.

## Using the app

The app opens to a text menu with two options:

- **DATA COLLECTION**: records Quest passthrough frames
- **MR BOXES**: detects objects and draws 3D boxes or GrabCut outlines

**Menu:** push either thumbstick up/down to move the `>` caret, press **A** (right) or **X** (left)
to choose. In either mode, **hold both thumbstick clicks** to return to the menu.

**Data Collection:** **A** saves one frame; **B** starts or stops recording (a frame every 0.25 s).
Files are saved on the headset under the app's data folder (`rec_001`, `rec_002`, ...).

**MR Boxes:**

| Input | Action |
|---|---|
| Right index trigger | Switch Box view (3D wireframe) / Outline view (GrabCut) |
| Right thumbstick up | Show or hide Meta's original detection rectangles |
| Grip (either hand) | Freeze the current boxes and outlines; press again to resume |
| Right thumbstick click | Save a snapshot (frame, boxes, detections) for the Python tools |

To detect only one object type (for example `cup`), set the class filter on the detection
object in the MROutlining scene before building.

More detail on the Unity side: `docs/unity-integration.md`.

## AI Use Statement
Claude Sonnet 5.5 assisted with the implementation of the data-labeling GUI, porting OpenCV’s GrabCut to C# after finding that OpenCV for Unity required a paid license, and revising the report's wording and formatting in select areas. All Part 1 data were manually collected, labeled, and analyzed without AI. All Part 1 image processing methods were manually implemented. The Unity project and related packages for Quest 3 data collection in Part 1 and spatial outline display in Part 2 were manually implemented, except for the AI assistance with the GrabCut port. The presentation slide deck was designed in Canva without AI assistance.
