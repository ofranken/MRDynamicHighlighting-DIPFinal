using UnityEngine;

/// <summary>
/// Keeps this object (e.g. the menu Canvas) a fixed distance in front of the user's head, facing them.
/// Put it on a world-space Canvas that is NOT a child of the camera rig; it finds the head itself.
/// </summary>
public class HeadLockedPanel : MonoBehaviour
{
    [SerializeField] Transform head;                          // optional; auto-finds the rig's center eye
    [SerializeField] float distance = 1.5f;                   // metres in front of the head
    [SerializeField] Vector3 offset = Vector3.zero;           // extra offset in head space (x right, y up)
    [SerializeField] float smoothingSeconds = 0f;             // 0 = rigidly locked; ~0.1 trails slightly

    void LateUpdate()
    {
        if (head == null) head = FindHead();
        if (head == null) return;

        Vector3 pos = head.position + head.rotation * (offset + Vector3.forward * distance);
        Quaternion rot = head.rotation;

        if (smoothingSeconds > 0f)
        {
            float t = 1f - Mathf.Exp(-Time.unscaledDeltaTime / smoothingSeconds);
            transform.SetPositionAndRotation(
                Vector3.Lerp(transform.position, pos, t),
                Quaternion.Slerp(transform.rotation, rot, t));
        }
        else
        {
            transform.SetPositionAndRotation(pos, rot);
        }
    }

    static Transform FindHead()
    {
        var rig = FindAnyObjectByType<OVRCameraRig>();
        if (rig != null && rig.centerEyeAnchor != null) return rig.centerEyeAnchor;
        return Camera.main != null ? Camera.main.transform : null;
    }
}
