using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Threading.Tasks;
using Meta.XR;
using MRHighlight;
using PassthroughCameraSamples.MultiObjectDetection;
using UnityEngine;

/// <summary>
/// Outline view: runs GrabCut (GrabCutLite, plain C#) on the passthrough frame inside each detector box and draws
/// the resulting closed outline in the world, flat on the plane at the object's measured distance.
/// Only active in ViewMode.Outline. One GrabCut job runs at a time on a background thread; when the headset is
/// frozen (grip) no new jobs start and the outline stays. Outer outline only (holes are filled).
/// </summary>
public class DetectionOutlines : MonoBehaviour
{
    [SerializeField] SentisInferenceUiManager uiInference;          // auto-found
    [SerializeField] PassthroughCameraAccess cam;                   // auto-found
    [SerializeField] EnvironmentRayCastSampleManager raycast;       // auto-found
    [Tooltip("An unlit material (same one as the wireframes works). Required in builds.")]
    [SerializeField] Material lineMaterial;
    [SerializeField] Color color = new Color(1f, 0.85f, 0.1f);
    [SerializeField] float lineWidth = 0.004f;                      // metres
    [Header("GrabCut")]
    [Tooltip("Longest side of the cropped image GrabCut works on. Smaller = faster, coarser.")]
    [SerializeField] int workSide = 256;
    [SerializeField] int iterations = 5;
    [Tooltip("Crop margin around the detector box (fraction of box size).")]
    [SerializeField, Range(0f, 0.5f)] float margin = 0.10f;
    [Tooltip("Outline simplification in work-image pixels.")]
    [SerializeField] float simplifyPixels = 1.5f;
    [SerializeField] float cooldownSeconds = 0.25f;
    [SerializeField, Range(1, 4)] int maxObjectsPerPass = 2;
    [Tooltip("An outline disappears this long after its detection stops (when not frozen).")]
    [SerializeField] float persistSeconds = 3f;

    sealed class Job
    {
        public int classId;
        public Vector4 uvBox;                    // u0, v0, u1, v1 of the detector box (v up)
        public float u0, v0, u1, v1;             // crop region in camera UV
        public int w, h, rx, ry, rw, rh;         // work image size and the box inside it
        public byte[] rgb;
        public Pose pose;                        // camera pose of the sampled frame
        public Vector3 hit;                      // world point on the object (depth raycast)
        public float[] poly;                     // result: x,y pairs in work-image pixels
        public int ms;
        public bool failed;
    }

    sealed class Outline
    {
        public GameObject go;
        public LineRenderer line;
        public int classId;
        public Vector4 uvBox;
        public float last;
    }

    readonly List<Outline> _outlines = new();
    readonly ConcurrentQueue<List<Job>> _done = new();
    Material _material;
    bool _warned, _busy, _wasFrozen, _frozenTried;
    float _nextAllowed;

    // last detector result, kept so an outline can still be made if you freeze in Box view and then switch
    List<(int classId, Vector4 boundingBox)> _lastDetections;
    Vector2 _lastInput;
    Pose _lastPose;

    void OnEnable() => SentisInferenceUiManager.DetectionsReceived += OnDetections;

    void OnDisable()
    {
        SentisInferenceUiManager.DetectionsReceived -= OnDetections;
        foreach (var o in _outlines) if (o.go != null) o.go.SetActive(false);
    }

    void OnDestroy()
    {
        foreach (var o in _outlines) if (o.go != null) Destroy(o.go);
        _outlines.Clear();
        if (_material != null) Destroy(_material);
    }

    void Start()
    {
        if (cam == null) cam = FindAnyObjectByType<PassthroughCameraAccess>();
        if (raycast == null) raycast = FindAnyObjectByType<EnvironmentRayCastSampleManager>();
    }

    void OnDetections(IReadOnlyList<(int classId, Vector4 boundingBox)> detections, Vector2 inputSize, Pose pose)
    {
        _lastDetections = new List<(int, Vector4)>(detections.Count);
        foreach (var d in detections) _lastDetections.Add(d);
        _lastInput = inputSize;
        _lastPose = pose;

        if (DetectionView.Mode != ViewMode.Outline || SentisInferenceUiManager.Frozen) return;
        TryStartPass(_lastDetections, inputSize, pose);
    }

    void Update()
    {
        bool frozen = SentisInferenceUiManager.Frozen;
        if (_wasFrozen && !frozen) ClearOutlines();                       // resumed: old outlines go, detection restarts
        if (frozen != _wasFrozen) _frozenTried = false;
        _wasFrozen = frozen;

        // finished jobs -> world-space outlines
        while (_done.TryDequeue(out var jobs))
        {
            _busy = false;
            _nextAllowed = Time.unscaledTime + cooldownSeconds;
            int shown = 0, ms = 0;
            foreach (var job in jobs)
            {
                ms = Mathf.Max(ms, job.ms);
                if (job.failed || job.poly == null || job.poly.Length < 6) continue;
                if (ApplyOutline(job)) shown++;
            }
            DetectionView.OutlineStatus = shown > 0 ? $"outline ok ({ms} ms)" : $"no outline found ({ms} ms)";
        }

        // frozen in Box view, then switched to Outline: make one outline from the last detections
        if (DetectionView.Mode == ViewMode.Outline && frozen && !_busy && !_frozenTried && _lastDetections != null && _outlines.Count == 0)
        {
            _frozenTried = true;
            TryStartPass(_lastDetections, _lastInput, _lastPose);
        }

        bool show = DetectionView.Mode == ViewMode.Outline;
        for (int i = _outlines.Count - 1; i >= 0; i--)
        {
            var o = _outlines[i];
            if (o.go == null) { _outlines.RemoveAt(i); continue; }
            if (!frozen && Time.unscaledTime - o.last > persistSeconds)
            {
                Destroy(o.go);
                _outlines.RemoveAt(i);
                continue;
            }
            if (o.go.activeSelf != show) o.go.SetActive(show);
        }
    }

    void ClearOutlines()
    {
        foreach (var o in _outlines) if (o.go != null) Destroy(o.go);
        _outlines.Clear();
        DetectionView.OutlineStatus = "";
    }

    // ------------------------------------------------------------------ capture (main thread) + GrabCut (background)
    void TryStartPass(List<(int classId, Vector4 boundingBox)> detections, Vector2 inputSize, Pose infPose)
    {
        if (_busy || Time.unscaledTime < _nextAllowed) return;
        if (cam == null || raycast == null || !cam.IsPlaying || cam.GetTexture() == null) return;
        if (detections.Count == 0) return;

        var jobs = new List<Job>();
        foreach (var det in detections)
        {
            if (jobs.Count >= maxObjectsPerPass) break;
            var job = BuildJob(det.classId, det.boundingBox, inputSize, infPose);
            if (job != null) jobs.Add(job);
        }
        if (jobs.Count == 0)
        {
            DetectionView.OutlineStatus = "waiting for depth hit";
            return;
        }

        _busy = true;
        DetectionView.OutlineStatus = "computing outline...";
        int iters = iterations;
        float eps = simplifyPixels;
        Task.Run(() =>
        {
            foreach (var job in jobs)
            {
                try
                {
                    var sw = System.Diagnostics.Stopwatch.StartNew();
                    byte[] mask = GrabCutLite.Run(job.rgb, job.w, job.h, job.rx, job.ry, job.rw, job.rh, iters);
                    job.poly = mask != null ? OutlineGeometry.Extract(mask, job.w, job.h, eps) : null;
                    job.ms = (int)sw.ElapsedMilliseconds;
                }
                catch (Exception)
                {
                    job.failed = true;
                }
                job.rgb = null;
            }
            _done.Enqueue(jobs);
        });
    }

    Job BuildJob(int classId, Vector4 b, Vector2 inputSize, Pose infPose)
    {
        Vector2Int res = cam.CurrentResolution;
        // detector box (model-input pixels, y down) -> camera UV (v up)
        float bu0 = Mathf.Clamp01(b[0] / inputSize.x), bu1 = Mathf.Clamp01(b[2] / inputSize.x);
        float bv0 = 1f - Mathf.Clamp01(b[3] / inputSize.y), bv1 = 1f - Mathf.Clamp01(b[1] / inputSize.y);
        if ((bu1 - bu0) * res.x < 8f || (bv1 - bv0) * res.y < 8f) return null;

        // where the object is: same depth raycast as the sample (box centre, pose of the inference)
        var ray = cam.ViewportPointToRay(new Vector2((bu0 + bu1) * 0.5f, (bv0 + bv1) * 0.5f), infPose);
        Vector3? hit = raycast.Raycast(ray);
        if (!hit.HasValue) return null;

        // crop region around the box
        float mu = (bu1 - bu0) * margin, mv = (bv1 - bv0) * margin;
        float u0 = Mathf.Max(0f, bu0 - mu), u1 = Mathf.Min(1f, bu1 + mu);
        float v0 = Mathf.Max(0f, bv0 - mv), v1 = Mathf.Min(1f, bv1 + mv);
        float cw = (u1 - u0) * res.x, ch = (v1 - v0) * res.y;
        float s = Mathf.Min(1f, workSide / Mathf.Max(cw, ch));
        int W = Mathf.Max(16, Mathf.RoundToInt(cw * s)), H = Mathf.Max(16, Mathf.RoundToInt(ch * s));

        // pose of the frame we are about to sample (so the outline is projected consistently)
        Pose camPose = cam.GetCameraPose();
        Texture src = cam.GetTexture();

        // render just the crop into a small texture and read it back (row 0 = bottom = v0)
        var rt = RenderTexture.GetTemporary(W, H, 0, RenderTextureFormat.ARGB32);
        Graphics.Blit(src, rt, new Vector2(u1 - u0, v1 - v0), new Vector2(u0, v0));
        var prev = RenderTexture.active;
        RenderTexture.active = rt;
        var tex = new Texture2D(W, H, TextureFormat.RGB24, false);
        tex.ReadPixels(new Rect(0, 0, W, H), 0, 0);
        byte[] rgb = tex.GetRawTextureData();
        RenderTexture.active = prev;
        RenderTexture.ReleaseTemporary(rt);
        Destroy(tex);

        float du = u1 - u0, dv = v1 - v0;
        return new Job
        {
            classId = classId,
            uvBox = new Vector4(bu0, bv0, bu1, bv1),
            u0 = u0, u1 = u1, v0 = v0, v1 = v1,
            w = W, h = H,
            rx = Mathf.RoundToInt((bu0 - u0) / du * W),
            ry = Mathf.RoundToInt((bv0 - v0) / dv * H),
            rw = Mathf.Max(2, Mathf.RoundToInt((bu1 - bu0) / du * W)),
            rh = Mathf.Max(2, Mathf.RoundToInt((bv1 - bv0) / dv * H)),
            rgb = rgb,
            pose = camPose,
            hit = hit.Value,
        };
    }

    // ------------------------------------------------------------------ result -> world
    bool ApplyOutline(Job job)
    {
        Vector3 toHit = job.hit - job.pose.position;
        if (toHit.sqrMagnitude < 1e-6f) return false;
        var plane = new Plane(toHit.normalized, job.hit);   // flat plane at the object's distance, facing the camera

        int n = job.poly.Length / 2;
        var pts = new Vector3[n];
        for (int i = 0; i < n; i++)
        {
            float u = job.u0 + job.poly[i * 2] / job.w * (job.u1 - job.u0);
            float v = job.v0 + job.poly[i * 2 + 1] / job.h * (job.v1 - job.v0);
            var ray = cam.ViewportPointToRay(new Vector2(u, v), job.pose);
            if (!plane.Raycast(ray, out float t)) return false;
            pts[i] = ray.GetPoint(t);
        }

        var o = FindMatch(job);
        if (o == null)
        {
            o = CreateOutline();
            if (o == null) return false;
            _outlines.Add(o);
        }
        o.classId = job.classId;
        o.uvBox = job.uvBox;
        o.last = Time.unscaledTime;
        o.line.positionCount = n;
        o.line.SetPositions(pts);
        o.go.SetActive(DetectionView.Mode == ViewMode.Outline);
        return true;
    }

    Outline FindMatch(Job job)
    {
        Outline best = null; float bestIou = 0.1f;
        foreach (var o in _outlines)
        {
            if (o.go == null || o.classId != job.classId) continue;
            float iou = Iou(o.uvBox, job.uvBox);
            if (iou > bestIou) { bestIou = iou; best = o; }
        }
        return best;
    }

    static float Iou(Vector4 a, Vector4 b)
    {
        float iw = Mathf.Min(a.z, b.z) - Mathf.Max(a.x, b.x), ih = Mathf.Min(a.w, b.w) - Mathf.Max(a.y, b.y);
        if (iw <= 0f || ih <= 0f) return 0f;
        float inter = iw * ih;
        float union = (a.z - a.x) * (a.w - a.y) + (b.z - b.x) * (b.w - b.y) - inter;
        return union > 0f ? inter / union : 0f;
    }

    Outline CreateOutline()
    {
        if (_material == null)
        {
            Material source = lineMaterial;
            if (source == null)
            {
                var shader = Shader.Find("Sprites/Default");
                if (shader == null)
                {
                    if (!_warned) Debug.LogError("DetectionOutlines: assign an unlit Line Material in the Inspector.");
                    _warned = true;
                    return null;
                }
                if (!_warned) Debug.LogWarning("DetectionOutlines: no Line Material assigned; using Sprites/Default. Assign an unlit material for reliable builds.");
                _warned = true;
                source = new Material(shader);
            }
            _material = new Material(source) { color = color };
        }

        var go = new GameObject("DetectionOutline");
        var lr = go.AddComponent<LineRenderer>();
        lr.useWorldSpace = true;
        lr.loop = true;
        lr.widthMultiplier = lineWidth;
        lr.numCornerVertices = 2;
        lr.sharedMaterial = _material;
        lr.startColor = lr.endColor = color;
        lr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
        lr.receiveShadows = false;
        return new Outline { go = go, line = lr };
    }
}
