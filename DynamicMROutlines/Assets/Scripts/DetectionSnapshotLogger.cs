using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using Meta.XR;
using PassthroughCameraSamples.MultiObjectDetection;
using UnityEngine;

/// <summary>
/// Right thumbstick click = snapshot (the index trigger now switches Box/Outline view). On the next detector result it saves:
///   frames/NNNNNN.png        the passthrough camera frame (same resolution as the data collector)
///   quest_meta/NNNNNN.json   timestamp, intrinsics, camera pose (same format as the data collector)
///   boxes.json               detector boxes in PIXELS, in the format the Python pipeline reads
///   detections.csv           one row per detection: class, 2D box, depth-raycast hit point, camera pose,
///                            estimated 3D box size, and blank ruler_* columns for your measurements
///   scene.json               edit "condition" after copying
/// Output: <persistentDataPath>/mr_boxes/session_YYYYMMDD_HHMMSS/. Copy a session into data/<scene>/ on your PC
/// to run the existing Python GrabCut on the detector's boxes.
/// Haptics: 1 tick = saved, 2 quick buzzes = nothing detected / not saved.
/// </summary>
public class DetectionSnapshotLogger : MonoBehaviour
{
    [SerializeField] PassthroughCameraAccess cam;                 // auto-found if empty
    [SerializeField] EnvironmentRayCastSampleManager raycast;     // auto-found if empty
    [SerializeField] DetectionWireframes wireframes;              // optional: shares the 3D box depth ratio
    [Tooltip("Drag SentisYoloClasses.txt here so class names are logged (otherwise class_<id>).")]
    [SerializeField] TextAsset labelsAsset;
    [SerializeField] float waitForDetectionSeconds = 1.5f;

    const string Header =
        "time_utc,cam_timestamp,frame,class_id,class," +
        "box_x0,box_y0,box_x1,box_y1,px_x0,px_y0,px_x1,px_y1,img_w,img_h," +
        "hit_ok,hit_x,hit_y,hit_z,dist_m,box_w_m,box_h_m,box_d_m_est," +
        "cam_px,cam_py,cam_pz,cam_qx,cam_qy,cam_qz,cam_qw," +
        "ruler_w_m,ruler_h_m,ruler_d_m";

    string _sessionDir, _framesDir, _metaDir, _csvPath, _boxesPath;
    string[] _labels;
    int _snapshot;
    bool _pending;
    float _pendingSince;
    readonly List<string> _boxFrames = new();

    void OnEnable() => SentisInferenceUiManager.DetectionsReceived += OnDetections;
    void OnDisable() => SentisInferenceUiManager.DetectionsReceived -= OnDetections;

    void Start()
    {
        if (cam == null) cam = FindAnyObjectByType<PassthroughCameraAccess>();
        if (raycast == null) raycast = FindAnyObjectByType<EnvironmentRayCastSampleManager>();
        if (wireframes == null) wireframes = FindAnyObjectByType<DetectionWireframes>();
        if (labelsAsset != null) _labels = labelsAsset.text.Split('\n');

        string session = "session_" + DateTime.Now.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
        _sessionDir = Path.Combine(Application.persistentDataPath, "mr_boxes", session);
        _framesDir = Path.Combine(_sessionDir, "frames");
        _metaDir = Path.Combine(_sessionDir, "quest_meta");
        Directory.CreateDirectory(_framesDir);
        Directory.CreateDirectory(_metaDir);
        _csvPath = Path.Combine(_sessionDir, "detections.csv");
        _boxesPath = Path.Combine(_sessionDir, "boxes.json");
        File.WriteAllText(_csvPath, Header + "\n");
        File.WriteAllText(Path.Combine(_sessionDir, "scene.json"),
            "{\"name\":\"" + session + "\",\"condition\":\"unlabeled\",\"source\":\"Quest 3 MR Boxes detector snapshots (YOLOv9t)\"}");
        Debug.Log("DetectionSnapshotLogger: writing to " + _sessionDir);
    }

    void Update()
    {
        if (OVRInput.GetDown(OVRInput.Button.PrimaryThumbstick, OVRInput.Controller.RTouch))
        {
            _pending = true;
            _pendingSince = Time.unscaledTime;
        }
        if (_pending && Time.unscaledTime - _pendingSince > waitForDetectionSeconds)
        {
            _pending = false;
            Debug.LogWarning("DetectionSnapshotLogger: no detections arrived, nothing saved.");
            StartCoroutine(Buzz(2, 0.06f, 0.8f));
        }
    }

    void OnDetections(IReadOnlyList<(int classId, Vector4 boundingBox)> detections, Vector2 inputSize, Pose pose)
    {
        if (!_pending) return;
        _pending = false;
        if (detections.Count == 0 || cam == null || !cam.IsPlaying || cam.GetTexture() == null)
        {
            Debug.LogWarning("DetectionSnapshotLogger: nothing detected or camera not ready, nothing saved.");
            StartCoroutine(Buzz(2, 0.06f, 0.8f));
            return;
        }
        Save(detections, inputSize, pose);
        StartCoroutine(Buzz(1, 0.05f, 0.5f));
    }

    void Save(IReadOnlyList<(int classId, Vector4 boundingBox)> detections, Vector2 inputSize, Pose pose)
    {
        _snapshot++;
        string frame = _snapshot.ToString("D6", CultureInfo.InvariantCulture);
        Vector2Int res = cam.CurrentResolution;

        // --- camera frame (same capture method as FrameRecorder) ---
        var rt = RenderTexture.GetTemporary(res.x, res.y, 0, RenderTextureFormat.ARGB32);
        Graphics.Blit(cam.GetTexture(), rt);
        var prev = RenderTexture.active;
        RenderTexture.active = rt;
        var tex = new Texture2D(res.x, res.y, TextureFormat.RGB24, false);
        tex.ReadPixels(new Rect(0, 0, res.x, res.y), 0, 0);
        tex.Apply();
        RenderTexture.active = prev;
        RenderTexture.ReleaseTemporary(rt);
        File.WriteAllBytes(Path.Combine(_framesDir, frame + ".png"), tex.EncodeToPNG());
        Destroy(tex);

        // --- camera metadata (identical schema to the data collector's JSON) ---
        var camPose = cam.GetCameraPose();
        var meta = new Meta1
        {
            name = frame + ".png",
            timestamp = cam.Timestamp.ToString("o", CultureInfo.InvariantCulture),
            w = res.x,
            h = res.y,
            focal = cam.Intrinsics.FocalLength,
            principal = cam.Intrinsics.PrincipalPoint,
            pos = camPose.position,
            rot = camPose.rotation,
        };
        File.WriteAllText(Path.Combine(_metaDir, frame + ".json"), JsonUtility.ToJson(meta));

        // --- detections: CSV rows + pixel boxes for the Python pipeline ---
        string timeUtc = DateTime.UtcNow.ToString("o", CultureInfo.InvariantCulture);
        float ratio = wireframes != null ? wireframes.DepthRatio : 1f;
        var csv = new StringBuilder();
        var boxObjects = new List<string>();
        var perClass = new Dictionary<string, int>();

        foreach (var det in detections)
        {
            string cls = ClassName(det.classId);
            perClass[cls] = perClass.TryGetValue(cls, out int n) ? n + 1 : 1;
            string id = cls + perClass[cls].ToString(CultureInfo.InvariantCulture);

            Vector4 b = det.boundingBox;   // x1, y1, x2, y2 in model-input pixels, y down
            float nx0 = Mathf.Clamp01(b[0] / inputSize.x), ny0 = Mathf.Clamp01(b[1] / inputSize.y);
            float nx1 = Mathf.Clamp01(b[2] / inputSize.x), ny1 = Mathf.Clamp01(b[3] / inputSize.y);
            int px0 = Mathf.RoundToInt(nx0 * res.x), py0 = Mathf.RoundToInt(ny0 * res.y);
            int px1 = Mathf.RoundToInt(nx1 * res.x), py1 = Mathf.RoundToInt(ny1 * res.y);

            // same ray as the sample: box center, y flipped to the viewport's bottom-left origin
            var center = new Vector2((nx0 + nx1) * 0.5f, 1f - (ny0 + ny1) * 0.5f);
            var ray = cam.ViewportPointToRay(center, pose);
            Vector3? hit = raycast != null ? raycast.Raycast(ray) : null;
            bool ok = hit.HasValue;
            float dist = 0f, bw = 0f, bh = 0f, bd = 0f;
            if (ok)
            {
                dist = Vector3.Distance(pose.position, hit.Value);
                if (TryWorldSize(pose, hit.Value, nx0, ny0, nx1, ny1, out bw, out bh))
                    bd = Mathf.Min(bw, bh) * ratio;
            }
            Vector3 hp = ok ? hit.Value : Vector3.zero;

            csv.Append(timeUtc).Append(',').Append(meta.timestamp).Append(',').Append(frame).Append(',')
               .Append(det.classId.ToString(CultureInfo.InvariantCulture)).Append(',').Append(cls).Append(',')
               .Append(F(nx0)).Append(',').Append(F(ny0)).Append(',').Append(F(nx1)).Append(',').Append(F(ny1)).Append(',')
               .Append(px0).Append(',').Append(py0).Append(',').Append(px1).Append(',').Append(py1).Append(',')
               .Append(res.x).Append(',').Append(res.y).Append(',')
               .Append(ok ? 1 : 0).Append(',').Append(F(hp.x)).Append(',').Append(F(hp.y)).Append(',').Append(F(hp.z)).Append(',')
               .Append(F(dist)).Append(',').Append(F(bw)).Append(',').Append(F(bh)).Append(',').Append(F(bd)).Append(',')
               .Append(F(pose.position.x)).Append(',').Append(F(pose.position.y)).Append(',').Append(F(pose.position.z)).Append(',')
               .Append(F(pose.rotation.x)).Append(',').Append(F(pose.rotation.y)).Append(',')
               .Append(F(pose.rotation.z)).Append(',').Append(F(pose.rotation.w)).Append(',')
               .Append(",,\n");   // ruler_w_m, ruler_h_m, ruler_d_m: fill in by hand

            boxObjects.Add("{\"id\":\"" + id + "\",\"label\":\"" + cls + "\",\"box\":[" + px0 + "," + py0 + "," + px1 + "," + py1 + "]}");
        }

        File.AppendAllText(_csvPath, csv.ToString());
        _boxFrames.Add("\"" + frame + ".png\":[" + string.Join(",", boxObjects) + "]");
        File.WriteAllText(_boxesPath, "{\"frames\":{" + string.Join(",", _boxFrames) + "}}");
        Debug.Log("DetectionSnapshotLogger: saved " + frame + " with " + detections.Count + " detection(s)");
    }

    string ClassName(int id)
    {
        if (_labels != null && id >= 0 && id < _labels.Length)
        {
            string n = _labels[id].Trim().Replace(' ', '_').Replace(',', '_');
            if (n.Length > 0) return n;
        }
        return "class_" + id.ToString(CultureInfo.InvariantCulture);
    }

    static string F(float v) => v.ToString("0.#####", CultureInfo.InvariantCulture);

    // Same construction as Meta's SentisInferenceUiManager: width/height (metres) of the box on the plane at the hit distance.
    bool TryWorldSize(Pose pose, Vector3 hit, float nx0, float ny0, float nx1, float ny1, out float w, out float h)
    {
        w = h = 0f;
        var rect = new Rect(nx0, 1f - ny1, nx1 - nx0, ny1 - ny0);   // viewport coordinates, bottom-left origin
        float distance = Vector3.Distance(pose.position, hit);
        Vector3 c = cam.ViewportPointToRay(rect.center, pose).GetPoint(distance);
        Vector3 normal = (c - pose.position).normalized;
        var plane = new Plane(normal, c);
        var minRay = cam.ViewportPointToRay(rect.min, pose);
        var maxRay = cam.ViewportPointToRay(rect.max, pose);
        if (!plane.Raycast(minRay, out float a) || !plane.Raycast(maxRay, out float b)) return false;
        Quaternion inv = Quaternion.Inverse(pose.rotation);
        Vector3 lo = inv * (minRay.GetPoint(a) - pose.position);
        Vector3 hi = inv * (maxRay.GetPoint(b) - pose.position);
        w = Mathf.Abs(hi.x - lo.x);
        h = Mathf.Abs(hi.y - lo.y);
        return true;
    }

    static IEnumerator Buzz(int count, float seconds, float amplitude)
    {
        for (int i = 0; i < count; i++)
        {
            OVRInput.SetControllerVibration(1f, amplitude, OVRInput.Controller.RTouch);
            yield return new WaitForSecondsRealtime(seconds);
            OVRInput.SetControllerVibration(0f, 0f, OVRInput.Controller.RTouch);
            yield return new WaitForSecondsRealtime(0.08f);
        }
    }
}
