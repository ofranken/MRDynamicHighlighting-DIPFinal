using UnityEngine;

/// <summary>
/// Asks for the Scene and Passthrough Camera Access permissions once, together, when the app starts
/// (whichever scene loads first, i.e. MainMenu). One combined request avoids the Unity limitation of
/// handling a single permission request at a time. Already-granted permissions are skipped, and the
/// call does nothing in the Editor. Needed because OVRManager's "request on startup" options are off
/// and nothing else in the MR Boxes scene asks.
/// </summary>
internal static class StartupPermissions
{
    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    private static void RequestOnce()
    {
        OVRPermissionsRequester.Request(new[]
        {
            OVRPermissionsRequester.Permission.Scene,
            OVRPermissionsRequester.Permission.PassthroughCameraAccess,
        });
    }
}
