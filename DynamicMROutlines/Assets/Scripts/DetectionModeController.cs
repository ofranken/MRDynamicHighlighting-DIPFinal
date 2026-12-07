using System.Collections;
using System.Collections.Generic;
using PassthroughCameraSamples.MultiObjectDetection;
using UnityEngine;
using UnityEngine.UI;

public enum ViewMode { Box, Outline }

/// <summary>Shared state for the detection demo: which view is active, plus a status line the outline code can set.</summary>
public static class DetectionView
{
    public static ViewMode Mode = ViewMode.Box;
    public static bool ShowMetaBoxes = true;     // Meta's yellow detection rectangles + labels
    public static string OutlineStatus = "";
}

/// <summary>
/// Right index trigger: switch between the Box view and the Outline (GrabCut) view.
/// Right thumbstick UP: show / hide Meta's original detection rectangles (so you can inspect the outline).
/// Status text is added to the right side of Meta's head-locked info bar (the one with the model and object counts).
/// Haptics: trigger = short + long buzz; thumbstick = one tick.
/// </summary>
public class DetectionModeController : MonoBehaviour
{
    [SerializeField] SentisInferenceUiManager uiInference;            // auto-found

    // fallback only if Meta's info bar is not in the scene
    [SerializeField] Transform head;
    [SerializeField] Vector3 labelOffset = new Vector3(-0.30f, -0.19f, 0.8f);
    [SerializeField] int fontSize = 48;
    [SerializeField] float characterSize = 0.0035f;

    Text _barText;
    TextMesh _fallback;
    string _last;
    readonly List<Graphic> _graphics = new();

    void OnEnable()
    {
        DetectionView.Mode = ViewMode.Box;
        DetectionView.ShowMetaBoxes = true;
    }

    void OnDisable() => DetectionView.ShowMetaBoxes = true;

    void Start()
    {
        var menu = FindAnyObjectByType<DetectionUiMenuManager>(FindObjectsInactive.Include);
        if (menu != null && menu.m_labelInformation != null)
        {
            // copy Meta's info label (same font, size, position) and right-justify the copy
            var src = menu.m_labelInformation;
            var go = Instantiate(src.gameObject, src.transform.parent, false);
            go.name = "ModeStatusText";
            _barText = go.GetComponent<Text>();
            _barText.alignment = TextAnchor.UpperRight;
            _barText.text = "";
            return;
        }

        var fb = new GameObject("DetectionStatusLabel");
        fb.transform.SetParent(transform, false);
        _fallback = fb.AddComponent<TextMesh>();
        var font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        _fallback.font = font;
        _fallback.fontSize = fontSize;
        _fallback.characterSize = characterSize;
        _fallback.anchor = TextAnchor.UpperLeft;
        _fallback.richText = true;
        fb.GetComponent<MeshRenderer>().sharedMaterial = font.material;
    }

    void Update()
    {
        if (OVRInput.GetDown(OVRInput.Button.PrimaryIndexTrigger, OVRInput.Controller.RTouch))
        {
            DetectionView.Mode = DetectionView.Mode == ViewMode.Box ? ViewMode.Outline : ViewMode.Box;
            StartCoroutine(Buzz(true));
        }
        if (OVRInput.GetDown(OVRInput.Button.PrimaryThumbstickUp, OVRInput.Controller.RTouch))
        {
            DetectionView.ShowMetaBoxes = !DetectionView.ShowMetaBoxes;
            StartCoroutine(Buzz(false));
        }
    }

    void LateUpdate()
    {
        ApplyMetaBoxVisibility();
        UpdateStatusText();
    }

    // Meta's boxes are a UI Image (the rectangle) plus a Text child (the label); disabling the graphics hides them
    // without touching the boxes themselves, so the wireframes and outlines keep working.
    void ApplyMetaBoxVisibility()
    {
        if (uiInference == null) uiInference = FindAnyObjectByType<SentisInferenceUiManager>();
        if (uiInference == null) return;
        bool show = DetectionView.ShowMetaBoxes;
        foreach (var box in uiInference.m_boxDrawn)
        {
            if (box.BoxRectTransform == null) continue;
            box.BoxRectTransform.GetComponentsInChildren(true, _graphics);
            foreach (var g in _graphics)
                if (g.enabled != show) g.enabled = show;
        }
    }

    void UpdateStatusText()
    {
        bool outline = DetectionView.Mode == ViewMode.Outline;
        string filter = string.IsNullOrEmpty(SentisInferenceUiManager.ClassFilter) ? "all classes" : SentisInferenceUiManager.ClassFilter;
        string line1 = "<b>MODE: " + (outline ? "<color=#FFD91A>OUTLINE</color>" : "<color=#4DFF66>BOX</color>") + "</b>  |  "
                       + (SentisInferenceUiManager.Frozen ? "<color=#FF8080>FROZEN</color>" : "LIVE");
        string line2 = "Meta box: " + (DetectionView.ShowMetaBoxes ? "ON" : "OFF");
        string line3 = "detecting: " + filter;
        string line4 = outline && !string.IsNullOrEmpty(DetectionView.OutlineStatus)
            ? DetectionView.OutlineStatus
            : "trigger: mode  grip: freeze  stick up: box";
        string s = line1 + "\n" + line2 + "\n" + line3 + "\n" + line4;
        if (_fallback != null)
        {
            if (head == null) head = FindHead();
            if (head != null)
                _fallback.transform.SetPositionAndRotation(head.position + head.rotation * labelOffset, head.rotation);
        }
        if (s == _last) return;
        _last = s;

        if (_barText != null) _barText.text = s;
        if (_fallback != null) _fallback.text = s;
    }

    static Transform FindHead()
    {
        var rig = FindAnyObjectByType<OVRCameraRig>();
        if (rig != null && rig.centerEyeAnchor != null) return rig.centerEyeAnchor;
        return Camera.main != null ? Camera.main.transform : null;
    }

    static IEnumerator Buzz(bool modeSwitch)
    {
        var hand = OVRInput.Controller.RTouch;
        OVRInput.SetControllerVibration(1f, 0.5f, hand);
        yield return new WaitForSecondsRealtime(0.05f);
        OVRInput.SetControllerVibration(0f, 0f, hand);
        if (!modeSwitch) yield break;
        yield return new WaitForSecondsRealtime(0.10f);
        OVRInput.SetControllerVibration(1f, 0.5f, hand);
        yield return new WaitForSecondsRealtime(0.30f);
        OVRInput.SetControllerVibration(0f, 0f, hand);
    }
}
