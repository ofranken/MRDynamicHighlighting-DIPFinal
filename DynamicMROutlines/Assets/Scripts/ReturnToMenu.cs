using UnityEngine;
using UnityEngine.SceneManagement;

/// <summary>
/// Put on any object in the Data Collection and MR Boxes scenes. Hold BOTH thumbstick clicks for
/// holdSeconds to go back to the main menu. (The left Menu button is reserved by the system, and
/// A/B/X/Y are used by the recorder, so stick clicks are the free input.)
/// </summary>
public class ReturnToMenu : MonoBehaviour
{
    [SerializeField] string menuScene = "MainMenu";
    [SerializeField] float holdSeconds = 1.0f;

    float held;
    bool loading;

    void Update()
    {
        if (loading) return;

        bool both = OVRInput.Get(OVRInput.Button.PrimaryThumbstick, OVRInput.Controller.LTouch)
                 && OVRInput.Get(OVRInput.Button.PrimaryThumbstick, OVRInput.Controller.RTouch);
#if ENABLE_LEGACY_INPUT_MANAGER
        both |= Input.GetKey(KeyCode.Escape);   // editor testing
#endif

        held = both ? held + Time.unscaledDeltaTime : 0f;
        if (held < holdSeconds) return;

        loading = true;
        // clear any haptic another script (e.g. the recorder) may have left running
        OVRInput.SetControllerVibration(0f, 0f, OVRInput.Controller.LTouch);
        OVRInput.SetControllerVibration(0f, 0f, OVRInput.Controller.RTouch);

        if (Application.CanStreamedLevelBeLoaded(menuScene))
            SceneManager.LoadScene(menuScene);
        else
        {
            Debug.LogError("ReturnToMenu: scene '" + menuScene + "' is not in File > Build Settings.");
            loading = false;
            held = 0f;
        }
    }
}
