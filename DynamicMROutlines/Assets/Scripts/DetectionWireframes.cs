using System.Collections.Generic;
using PassthroughCameraSamples.MultiObjectDetection;
using UnityEngine;

/// <summary>
/// Draws a level (floor-aligned) 3D wireframe box around every detection that Meta's MultiObjectDetection sample
/// is showing. Centered on the detection; width/height from the detector box, depth = min(w,h) x depthRatio.
/// Position, size and yaw are smoothed so per-inference noise doesn't make the box jitter.
/// Each box is 6 line renderers (front loop, back loop, 4 side edges): no backtracking, so no line artifacts.
/// </summary>
public class DetectionWireframes : MonoBehaviour
{
    [SerializeField] SentisInferenceUiManager uiInference;    // auto-found if left empty
    [Tooltip("An unlit material, e.g. a new Material using Universal Render Pipeline/Unlit. Required in builds.")]
    [SerializeField] Material lineMaterial;
    [SerializeField] Color color = new Color(0.1f, 1f, 0.3f);
    [SerializeField] float lineWidth = 0.004f;                 // metres
    [Tooltip("Box depth = smaller of width/height x this value (the detector does not measure depth extent).")]
    [SerializeField, Range(0.1f, 3f)] float depthRatio = 1f;
    [Tooltip("Higher = follows the detector faster but jitters more. Lower = steadier but lags.")]
    [SerializeField, Range(1f, 30f)] float smoothing = 6f;

    public float DepthRatio => depthRatio;

    class Wire
    {
        public LineRenderer[] lines;
        public bool visible;
        public Vector3 center;
        public float w, h, yaw;
        public GameObject root;
    }

    readonly Dictionary<SentisInferenceUiManager.BoundingBoxData, Wire> _wires = new();
    readonly HashSet<SentisInferenceUiManager.BoundingBoxData> _seen = new();
    Material _material;
    bool _warned;

    void Update()
    {
        if (uiInference == null)
        {
            uiInference = FindAnyObjectByType<SentisInferenceUiManager>();
            if (uiInference == null) return;
        }

        if (DetectionView.Mode != ViewMode.Box)
        {
            // Outline view is active: hide the boxes (the sample keeps tracking them underneath)
            foreach (var kv in _wires)
                if (kv.Value.root != null && kv.Value.visible) SetVisible(kv.Value, false);
            return;
        }

        float k = 1f - Mathf.Exp(-smoothing * Time.deltaTime);

        foreach (var box in uiInference.m_boxDrawn)
        {
            var rt = box.BoxRectTransform;
            if (rt == null || !rt.gameObject.activeInHierarchy) continue;

            if (!_wires.TryGetValue(box, out var wire) || wire.root == null)
            {
                wire = CreateWire();
                if (wire == null) return;
                _wires[box] = wire;
            }
            _seen.Add(box);
            UpdateWire(wire, rt, k);
        }

        // hide wireframes whose box is no longer drawn (the sample expires boxes after 3 s)
        foreach (var kv in _wires)
        {
            if (kv.Value.root != null && !_seen.Contains(kv.Key)) SetVisible(kv.Value, false);
        }
        _seen.Clear();
    }

    void OnDisable()
    {
        foreach (var kv in _wires)
            if (kv.Value.root != null) SetVisible(kv.Value, false);
    }

    void OnDestroy()
    {
        foreach (var kv in _wires)
            if (kv.Value.root != null) Destroy(kv.Value.root);
        _wires.Clear();
        if (_material != null) Destroy(_material);
    }

    static void SetVisible(Wire wire, bool on)
    {
        wire.root.SetActive(on);
        wire.visible = on;
    }

    Wire CreateWire()
    {
        if (_material == null)
        {
            Material source = lineMaterial;
            if (source == null)
            {
                var shader = Shader.Find("Sprites/Default");
                if (shader == null)
                {
                    if (!_warned) Debug.LogError("DetectionWireframes: assign an unlit Line Material in the Inspector.");
                    _warned = true;
                    return null;
                }
                if (!_warned) Debug.LogWarning("DetectionWireframes: no Line Material assigned; using Sprites/Default. Assign an unlit material for reliable builds.");
                _warned = true;
                source = new Material(shader);
            }
            _material = new Material(source) { color = color };
        }

        var wire = new Wire { root = new GameObject("DetectionWireframe"), lines = new LineRenderer[6] };
        for (int i = 0; i < 6; i++)
        {
            var go = new GameObject("edge" + i);
            go.transform.SetParent(wire.root.transform, false);
            var lr = go.AddComponent<LineRenderer>();
            lr.useWorldSpace = true;
            lr.loop = i < 2;                    // 0 = front loop, 1 = back loop, 2-5 = side edges
            lr.positionCount = i < 2 ? 4 : 2;
            lr.widthMultiplier = lineWidth;
            lr.numCornerVertices = 0;
            lr.numCapVertices = 0;
            lr.sharedMaterial = _material;
            lr.startColor = lr.endColor = color;
            lr.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
            lr.receiveShadows = false;
            wire.lines[i] = lr;
        }
        return wire;
    }

    void UpdateWire(Wire wire, RectTransform rt, float k)
    {
        // The sample sets sizeDelta in metres; lossyScale keeps this right if a parent is scaled.
        Vector2 sd = rt.sizeDelta;
        Vector3 s = rt.lossyScale;
        float tw = sd.x * s.x, th = sd.y * s.y;
        if (tw <= 0.001f || th <= 0.001f)
        {
            if (wire.visible) SetVisible(wire, false);
            return;
        }

        // Level box: vertical axis = world up (floor), yawed to face the viewer. Centered on the detection.
        Vector3 fwd = Vector3.ProjectOnPlane(rt.forward, Vector3.up);
        if (fwd.sqrMagnitude < 0.01f) fwd = Vector3.ProjectOnPlane(rt.up, Vector3.up);   // looking straight down
        float tYaw = Mathf.Atan2(fwd.x, fwd.z) * Mathf.Rad2Deg;
        Vector3 tc = rt.position;

        if (!wire.visible)
        {
            // new or reused box: snap, don't glide in from the last place it was
            wire.center = tc; wire.w = tw; wire.h = th; wire.yaw = tYaw;
            SetVisible(wire, true);
        }
        else
        {
            wire.center = Vector3.Lerp(wire.center, tc, k);
            wire.w = Mathf.Lerp(wire.w, tw, k);
            wire.h = Mathf.Lerp(wire.h, th, k);
            wire.yaw = Mathf.LerpAngle(wire.yaw, tYaw, k);
        }

        float d = Mathf.Min(wire.w, wire.h) * depthRatio;
        Quaternion q = Quaternion.Euler(0f, wire.yaw, 0f);
        Vector3 hx = q * Vector3.right * (wire.w * 0.5f);
        Vector3 hy = Vector3.up * (wire.h * 0.5f);
        Vector3 hz = q * Vector3.forward * (d * 0.5f);
        Vector3 c = wire.center;

        Vector3 f0 = c - hx - hy - hz, f1 = c + hx - hy - hz, f2 = c + hx + hy - hz, f3 = c - hx + hy - hz;   // front face
        Vector3 k0 = c - hx - hy + hz, k1 = c + hx - hy + hz, k2 = c + hx + hy + hz, k3 = c - hx + hy + hz;   // back face

        wire.lines[0].SetPositions(new[] { f0, f1, f2, f3 });
        wire.lines[1].SetPositions(new[] { k0, k1, k2, k3 });
        wire.lines[2].SetPositions(new[] { f0, k0 });
        wire.lines[3].SetPositions(new[] { f1, k1 });
        wire.lines[4].SetPositions(new[] { f2, k2 });
        wire.lines[5].SetPositions(new[] { f3, k3 });
    }
}
