using System;
using System.Collections;
using System.IO;
using UnityEngine;
using UnityEngine.Android;
using Meta.XR;                       // PassthroughCameraAccess (verify namespace in your MRUK version)

[Serializable]
class Meta1
{
    public string name, timestamp; public int w, h;
    public Vector2 focal, principal; public Vector3 pos; public Quaternion rot;
}

public class FrameRecorder : MonoBehaviour
{
    [SerializeField] PassthroughCameraAccess cam;
    [SerializeField] string sceneName = "bottle_simple";
    [SerializeField] float intervalSeconds = 0.25f;    // time between frames while recording
    const string Perm = "horizonos.permission.HEADSET_CAMERA";
    // Layout on the headset:  <Scene Name>/rec_001/, rec_002/, ...  (one folder per B start/stop)
    //                         <Scene Name>/stills/                  (A presses when not recording)
    string baseDir, stillsDir, dir; int idx, stillIdx; float next; bool recording;
    float unlockAt;                                    // ignore buttons briefly after the scene loads (the menu's A/X press)

    IEnumerator Start()
    {
        unlockAt = Time.time + 0.4f;
        baseDir = Path.Combine(Application.persistentDataPath, sceneName);
        stillsDir = Path.Combine(baseDir, "stills");
        Directory.CreateDirectory(stillsDir);
        while (File.Exists(Path.Combine(stillsDir, $"{stillIdx:D6}.png"))) stillIdx++;   // don't overwrite older runs
        dir = stillsDir; idx = stillIdx;
        if (!Permission.HasUserAuthorizedPermission(Perm))
        {
            Permission.RequestUserPermission(Perm);
            while (!Permission.HasUserAuthorizedPermission(Perm)) yield return null;
        }
        cam.enabled = true;                            // texture is valid only after this
    }

    void Update()
    {
        if (!cam.enabled) return;                      // wait until the camera permission is granted
        if (Time.time < unlockAt) return;

        // B toggles continuous recording: 1 buzz = started, 2 buzzes = stopped.
        if (OVRInput.GetDown(OVRInput.Button.Two))
        {
            recording = !recording;
            next = 0f;                                 // first frame right away
            if (recording)
            {
                stillIdx = idx;                        // (idx was tracking the stills folder)
                dir = NewRecordingDir();               // new rec_NNN folder for this recording
                idx = 0;
            }
            else
            {
                dir = stillsDir;                       // back to the stills folder
                idx = stillIdx;
            }
            StartCoroutine(Buzz(recording ? 1 : 2));
            Debug.Log(recording ? "recording started -> " + dir : "recording stopped");
        }

        // A = save one frame (works whether or not recording is on).
        bool single = OVRInput.GetDown(OVRInput.Button.One);
        bool auto = recording && Time.time >= next;
        if (single || auto)
        {
            bool saved = Capture();
            next = Time.time + intervalSeconds;
            if (single && saved) StartCoroutine(Buzz(1, 0.05f, 0.4f));   // short soft tick = one frame saved (A press)
        }
    }

    string NewRecordingDir()
    {
        int n = 1;
        while (Directory.Exists(Path.Combine(baseDir, $"rec_{n:D3}"))) n++;   // next free number, across app runs
        var d = Path.Combine(baseDir, $"rec_{n:D3}");
        Directory.CreateDirectory(d);
        return d;
    }

    // Right-controller haptic pulses, no UI needed. Defaults are the longer, stronger start/stop buzzes.
    IEnumerator Buzz(int count, float pulse = 0.15f, float amplitude = 0.8f)
    {
        for (int i = 0; i < count; i++)
        {
            OVRInput.SetControllerVibration(1f, amplitude, OVRInput.Controller.RTouch);
            yield return new WaitForSecondsRealtime(pulse);
            OVRInput.SetControllerVibration(0f, 0f, OVRInput.Controller.RTouch);
            yield return new WaitForSecondsRealtime(0.15f);
        }
    }

    bool Capture()
    {
        var src = cam.GetTexture();
        if (src == null || !cam.IsPlaying) return false;   // black for the first few frames
        var r = cam.CurrentResolution;
        var rt = RenderTexture.GetTemporary(r.x, r.y, 0, RenderTextureFormat.ARGB32);
        Graphics.Blit(src, rt);
        var prev = RenderTexture.active; RenderTexture.active = rt;
        var t = new Texture2D(r.x, r.y, TextureFormat.RGB24, false);
        t.ReadPixels(new Rect(0, 0, r.x, r.y), 0, 0); t.Apply();
        RenderTexture.active = prev; RenderTexture.ReleaseTemporary(rt);

        var name = $"{idx:D6}";
        File.WriteAllBytes(Path.Combine(dir, name + ".png"), t.EncodeToPNG());
        var pose = cam.GetCameraPose();
        var m = new Meta1
        {
            name = name + ".png",
            timestamp = cam.Timestamp.ToString("o"),
            w = r.x,
            h = r.y,
            focal = cam.Intrinsics.FocalLength,
            principal = cam.Intrinsics.PrincipalPoint,
            pos = pose.position,
            rot = pose.rotation
        };
        File.WriteAllText(Path.Combine(dir, name + ".json"), JsonUtility.ToJson(m));
        Destroy(t); idx++;
        Debug.Log("saved " + name);
        return true;
    }
}