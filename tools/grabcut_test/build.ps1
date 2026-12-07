# Builds the GrabCut test harness with the C# compiler bundled with Unity 6 (no separate .NET SDK needed).
$unity = 'C:\Program Files\Unity\Hub\Editor\6000.0.66f2\Editor\Data'
$fw = Get-ChildItem "$unity\NetCoreRuntime\shared\Microsoft.NETCore.App" | Select-Object -First 1
$out = Join-Path $PSScriptRoot 'bin'
New-Item -ItemType Directory -Force $out | Out-Null
$refs = Get-ChildItem "$($fw.FullName)\*.dll" | Where-Object { $_.Name -match '^(System\.|netstandard|mscorlib|Microsoft\.CSharp)' -and $_.Name -notmatch 'Native' } | ForEach-Object { "/r:$($_.FullName)" }
$scripts = Join-Path $PSScriptRoot '..\..\DynamicMROutlines\Assets\Scripts'
$src = @((Join-Path $PSScriptRoot 'Program.cs'), (Resolve-Path (Join-Path $scripts 'GrabCutLite.cs')).Path, (Resolve-Path (Join-Path $scripts 'OutlineGeometry.cs')).Path)
& "$unity\NetCoreRuntime\dotnet.exe" "$unity\DotNetSdkRoslyn\csc.dll" /nologo /target:exe /optimize+ /nullable:disable "/out:$out\grabcut_test.dll" @refs @src
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
$ver = $fw.Name
Set-Content "$out\grabcut_test.runtimeconfig.json" "{`"runtimeOptions`":{`"tfm`":`"net6.0`",`"framework`":{`"name`":`"Microsoft.NETCore.App`",`"version`":`"$ver`"}}}"
Write-Host "built $out\grabcut_test.dll"
