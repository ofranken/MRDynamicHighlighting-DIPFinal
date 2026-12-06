using System.Collections;
using PassthroughCameraSamples.MultiObjectDetection;
using UnityEngine;

/// <summary>
/// Controller grip (either hand) toggles detection: pressing freezes the current boxes in place (1 double buzz),
/// pressing again clears them and resumes detection (1 tick). Also sets which COCO class to detect.
/// </summary>
public class DetectionControl : MonoBehaviour
{
    [Tooltip("COCO class name to detect, e.g. spoon. Leave empty to detect everything.")]
    [SerializeField] string onlyClass = "";

    [SerializeField] SentisInferenceUiManager uiInference;   // auto-found if empty

    void OnEnable()
    {
        SentisInferenceUiManager.ClassFilter = onlyClass;
        SentisInferenceUiManager.Frozen = false;
    }

    void OnDisable()
    {
        SentisInferenceUiManager.ClassFilter = null;
        SentisInferenceUiManager.Frozen = false;
    }

    void Update()
    {
        SentisInferenceUiManager.ClassFilter = onlyClass;   // lets you change it live in the Inspector

        var hand = OVRInput.Controller.None;
        if (OVRInput.GetDown(OVRInput.Button.PrimaryHandTrigger, OVRInput.Controller.RTouch)) hand = OVRInput.Controller.RTouch;
        else if (OVRInput.GetDown(OVRInput.Button.PrimaryHandTrigger, OVRInput.Controller.LTouch)) hand = OVRInput.Controller.LTouch;
        if (hand == OVRInput.Controller.None) return;

        if (SentisInferenceUiManager.Frozen)
        {
            if (uiInference == null) uiInference = FindAnyObjectByType<SentisInferenceUiManager>();
            if (uiInference != null) uiInference.ClearAnnotations();
            SentisInferenceUiManager.Frozen = false;
            StartCoroutine(Buzz(hand, 1));      // detecting again
        }
        else
        {
            SentisInferenceUiManager.Frozen = true;
            StartCoroutine(Buzz(hand, 2));      // frozen
        }
    }

    static IEnumerator Buzz(OVRInput.Controller hand, int count)
    {
        for (int i = 0; i < count; i++)
        {
            OVRInput.SetControllerVibration(1f, 0.6f, hand);
            yield return new WaitForSecondsRealtime(0.08f);
            OVRInput.SetControllerVibration(0f, 0f, hand);
            yield return new WaitForSecondsRealtime(0.08f);
        }
    }
}
