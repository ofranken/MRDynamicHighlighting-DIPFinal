using System;
using System.Collections;
using System.Globalization;
using System.Text;
using TMPro;
using UnityEngine;
using UnityEngine.SceneManagement;

/// <summary>
/// Old-school text menu for the Quest. Thumbstick up/down on EITHER controller moves the selection,
/// A (right controller) or X (left controller) selects. The selected line gets a ">" caret on its left.
/// Pair with HeadLockedPanel on the canvas to keep the text in front of the camera.
/// Editor testing (no headset): Up/Down arrows and Return, if the legacy Input Manager is enabled.
/// </summary>
public class MainMenu : MonoBehaviour
{
    [Serializable]
    public class Option
    {
        public string label;
        public string sceneName;   // must be listed in File > Build Settings
    }

    [SerializeField] TMP_Text text;
    [SerializeField] string title = "MR OUTLINING";
    [SerializeField] string hint = "STICK: MOVE    A / X: SELECT";
    [SerializeField] Option[] options =
    {
        new Option { label = "DATA COLLECTION", sceneName = "MRPassthroughDataCollector" },
        new Option { label = "MR BOXES",        sceneName = "MROutlining" },
    };

    [Header("Feel")]
    [SerializeField] float stickThreshold = 0.6f;      // push past this to move one line
    [SerializeField] float stickRelease = 0.3f;        // must come back below this before the next move
    [SerializeField] float caretBlinkSeconds = 0.5f;   // 0 = steady caret
    [SerializeField] float monospaceEm = 0.6f;         // fixed character width so the caret never shifts text; 0 = off
    [SerializeField] float inputDelaySeconds = 0.4f;   // ignore input right after the scene loads

    int selected;
    bool stickLatched;
    float unlockAt;
    bool loading;
    string status = "";

    void Awake()
    {
        if (text == null) text = GetComponentInChildren<TMP_Text>();
    }

    void OnEnable()
    {
        unlockAt = Time.unscaledTime + inputDelaySeconds;
        stickLatched = true;   // a stick already held when the scene loads must not count as a move
        loading = false;
    }

    void OnDisable()
    {
        StopVibration();
    }

    void Update()
    {
        if (text == null || options == null || options.Length == 0) return;

        if (!loading && Time.unscaledTime >= unlockAt)
        {
            HandleStick();
            if (PickPressed()) StartCoroutine(SelectRoutine(options[selected]));
        }
        Render();
    }

    // ---- input -------------------------------------------------------------------------------

    void HandleStick()
    {
        float y = StickY();
        if (!stickLatched)
        {
            if (y > stickThreshold) { Move(-1); stickLatched = true; }          // up = previous line
            else if (y < -stickThreshold) { Move(+1); stickLatched = true; }    // down = next line
        }
        else if (Mathf.Abs(y) < stickRelease)
        {
            stickLatched = false;
        }

#if ENABLE_LEGACY_INPUT_MANAGER
        if (Input.GetKeyDown(KeyCode.UpArrow)) Move(-1);
        if (Input.GetKeyDown(KeyCode.DownArrow)) Move(+1);
#endif
    }

    static float StickY()
    {
        float l = OVRInput.Get(OVRInput.Axis2D.PrimaryThumbstick, OVRInput.Controller.LTouch).y;
        float r = OVRInput.Get(OVRInput.Axis2D.PrimaryThumbstick, OVRInput.Controller.RTouch).y;
        return Mathf.Abs(l) > Mathf.Abs(r) ? l : r;   // whichever stick is pushed harder
    }

    static bool PickPressed()
    {
        bool pressed = OVRInput.GetDown(OVRInput.Button.One, OVRInput.Controller.RTouch)      // A
                    || OVRInput.GetDown(OVRInput.Button.Three, OVRInput.Controller.LTouch);   // X
#if ENABLE_LEGACY_INPUT_MANAGER
        pressed |= Input.GetKeyDown(KeyCode.Return);
#endif
        return pressed;
    }

    // ---- actions -----------------------------------------------------------------------------

    void Move(int step)
    {
        selected = (selected + step + options.Length) % options.Length;
        status = "";
        StartCoroutine(Buzz(0.04f, 0.3f));
    }

    IEnumerator SelectRoutine(Option option)
    {
        if (!Application.CanStreamedLevelBeLoaded(option.sceneName))
        {
            status = "NOT IN BUILD SETTINGS: " + option.sceneName;
            Debug.LogError("MainMenu: scene '" + option.sceneName + "' is not in File > Build Settings.");
            yield break;
        }
        loading = true;
        yield return Buzz(0.1f, 0.8f);
        SceneManager.LoadScene(option.sceneName);
    }

    // ---- drawing -----------------------------------------------------------------------------

    void Render()
    {
        bool caretOn = caretBlinkSeconds <= 0f || ((int)(Time.unscaledTime / caretBlinkSeconds) % 2 == 0);

        var sb = new StringBuilder();
        if (monospaceEm > 0f)
            sb.Append("<mspace=").Append(monospaceEm.ToString("0.###", CultureInfo.InvariantCulture)).Append("em>");

        sb.AppendLine(title);
        sb.AppendLine();
        for (int i = 0; i < options.Length; i++)
        {
            sb.Append(i == selected ? (caretOn ? "> " : "  ") : "  ");   // "  " keeps unselected lines aligned
            sb.AppendLine(options[i].label);
        }
        sb.AppendLine();
        sb.Append("<size=55%>").Append(hint).Append("</size>");
        if (status.Length > 0) sb.AppendLine().Append("<size=55%>").Append(status).Append("</size>");

        if (monospaceEm > 0f) sb.Append("</mspace>");
        text.text = sb.ToString();
    }

    // ---- haptics -----------------------------------------------------------------------------

    static IEnumerator Buzz(float seconds, float amplitude)
    {
        OVRInput.SetControllerVibration(1f, amplitude, OVRInput.Controller.LTouch);
        OVRInput.SetControllerVibration(1f, amplitude, OVRInput.Controller.RTouch);
        yield return new WaitForSecondsRealtime(seconds);
        StopVibration();
    }

    static void StopVibration()
    {
        OVRInput.SetControllerVibration(0f, 0f, OVRInput.Controller.LTouch);
        OVRInput.SetControllerVibration(0f, 0f, OVRInput.Controller.RTouch);
    }
}
