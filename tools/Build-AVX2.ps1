# Windows x64, MSVC 2022 and Boost 1.78.0. Run in a new PowerShell process.
param(
    [Parameter(Mandatory)][string]$BoostRoot,
    [Parameter(Mandatory)][string]$OutputRoot,
    [string]$VcVars
)
$ErrorActionPreference='Stop'
$boostRoot=(Resolve-Path -LiteralPath $BoostRoot).Path
if(!(Test-Path "$BoostRoot\boost\version.hpp")){throw 'Missing Boost sources'}
if(!$VcVars){
    $vswhere=Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vs=& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if(!$vs){throw 'Supply -VcVars with the path to vcvars64.bat'}
    $vcvars=Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
}
if(!(Test-Path -LiteralPath $vcvars)){throw 'Missing vcvars64.bat'}
$root=$ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputRoot)
foreach($sub in 'build','temp','logs','dist'){
    New-Item -ItemType Directory -Force -Path (Join-Path $root $sub) | Out-Null
}
$env:VSCMD_SKIP_SENDTELEMETRY='1'
$setup='call "' + $vcvars + '" >nul && set'
$lines = & "$env:SystemRoot\System32\cmd.exe" /d /c $setup
if ($LASTEXITCODE -ne 0) {throw 'Failed to initialize MSVC'}
foreach($line in $lines) {
    if($line -match '^(Path|INCLUDE|LIB|LIBPATH|WindowsSdkDir|WindowsSDKVersion|VCToolsInstallDir|VCToolsVersion)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1],$Matches[2],'Process') }
}
$env:TMP=$env:TEMP=$env:TMPDIR="$root\temp"
$env:CL=$env:_CL_=$env:LINK=$null
Write-Output "Using toolset $env:VCToolsVersion and SDK $env:WindowsSDKVersion"
$src=(Resolve-Path "$PSScriptRoot\..").Path
$boost=[IO.Path]::GetRelativePath("$root\build",$BoostRoot)
$json="$src\jsoncpp-1.8.0"
$out="$root\build"
Set-Location -LiteralPath $out
$flags=@('/nologo','/c','/EHsc','/MT','/O2','/Ob2','/std:c++14','/W3','/DNDEBUG','/D_WIN32_WINNT=0x0601','/D_CONSOLE','/D_CRT_SECURE_NO_WARNINGS','/D_CRT_NONSTDC_NO_WARNINGS','/DBOOST_ALL_NO_LIB','/DBOOST_BIND_GLOBAL_PLACEHOLDERS','/DJSON_NO_AUTOLINK',"/I$boost","/I$json\include")
$rh=$flags + @('/DRH_COMPILE_CPU_ONLY','/DRH_WINDOWS_AVX2_BUILD','/DRH_ARCH=CPU',"/I$src","/I$src\rhminer","/Fp$out\rhminer.pch")
function Invoke-CompileStep([string]$name,[string[]]$arguments) {
    $log="$root\logs\$name.log"
    Write-Output "Compiling $name"
    & cl.exe @arguments *> $log
    if($LASTEXITCODE -ne 0) {
        Get-Content -LiteralPath $log |Where-Object {$_ -match 'error |fatal |warning D'} |Select-Object -First 16
        throw "$name failed, see $log"
    }
}
$bsrc="$boost\libs\thread\src"
$libs=@("$bsrc\win32\thread.cpp","$bsrc\win32\thread_primitives.cpp","$bsrc\win32\tss_dll.cpp","$bsrc\win32\tss_pe.cpp","$bsrc\future.cpp")
$jsonsrc=@("$json\src\lib_json\json_reader.cpp","$json\src\lib_json\json_value.cpp","$json\src\lib_json\json_writer.cpp")
[xml]$vc=Get-Content "$src\rhminer\rhminer.vcxproj" -Raw
$units=@($vc.Project.ItemGroup.ClCompile|ForEach-Object {if($_.Include -and $_.Include -notmatch '(^main_ssaver.cpp$|^precomp.cpp$|\\avx.cpp$)'){[IO.Path]::GetFullPath("$src\rhminer\"+$_.Include)}})
if ($units.Count -ne 36) {throw "Unexpected source list $($units.Count)"}
Invoke-CompileStep pch ($rh+@('/Ycprecomp.h',"$src\rhminer\precomp.cpp"))
Invoke-CompileStep boost ($flags+@('/MP3','/DBOOST_THREAD_BUILD_LIB=1')+$libs)
Invoke-CompileStep json ($flags+@('/MP3')+$jsonsrc)
Invoke-CompileStep avx ($rh+@('/arch:AVX2','/Yuprecomp.h',"$src\MinersLib\Pascal\avx.cpp"))
$kernel=@($units | Where-Object { [IO.Path]::GetFileName($_) -eq 'RandomHash_Cpu.cpp' })
if($kernel.Count -ne 1){throw 'Expected one RandomHash CPU kernel'}
$others=@($units | Where-Object { $_ -ne $kernel[0] })
Invoke-CompileStep kernel ($rh+@('/arch:AVX2','/Yuprecomp.h')+$kernel)
Invoke-CompileStep miner ($rh+@('/MP3','/Yuprecomp.h')+$others)
$objects=@(($units+$libs+$jsonsrc) |ForEach-Object {[IO.Path]::GetFileNameWithoutExtension($_)+'.obj'}) + @('precomp.obj','avx.obj')
$exe="$root\dist\rhminer-cpu-avx2.exe"
& link.exe /NOLOGO /MACHINE:X64 /SUBSYSTEM:CONSOLE /OPT:REF /OPT:ICF /DYNAMICBASE /NXCOMPAT /INCREMENTAL:NO /MAP:rhminer.map "/OUT:$exe" @objects kernel32.lib user32.lib advapi32.lib shell32.lib ws2_32.lib iphlpapi.lib winmm.lib psapi.lib powrprof.lib ole32.lib *> "$root\logs\link.log"
if($LASTEXITCODE -ne 0){Get-Content "$root\logs\link.log" -First 18;throw 'Link failed'}
Get-FileHash $exe |Format-List Path,Hash
Invoke-CompileStep offline ($rh+@('/Yuprecomp.h',"$PSScriptRoot\offline.cpp"))
$deps='blake2b','blake2s','sph_panama','sha0','sha1','sha2','haval','precomp' | ForEach-Object {"$_.obj"}
& link.exe /nologo "/out:$root\dist\offline.exe" offline.obj RandomHash_Cpu.obj @deps /opt:ref /opt:icf
if($LASTEXITCODE){throw 'Offline driver link failed'}
& "$root\dist\offline.exe" 5000 20261214 "$root\build\trace.bin"
if($LASTEXITCODE){throw 'Offline driver failed, check CPU and OS support for AVX2'}
if((Get-FileHash "$root\build\trace.bin").Hash -ne '6E2144F6F74291B7C5A8DD8E7A0CF579C5859BB6623E406D79D38D1EE59A63A3'){throw 'Hash trace mismatch'}
Write-Output 'All 27,296 outputs matched the baseline trace.'
& "$root\dist\offline.exe" --check-cache 2> "$root\logs\cache-test.log"
if($LASTEXITCODE -or @(Select-String -Path "$root\logs\cache-test.log" -Pattern 'recomputing search').Count -ne 5){
    throw 'Cache recovery test failed'
}
# Link the same scheduler object as the release, replacing only the entry point.
Invoke-CompileStep schedule ($rh+@('/Yuprecomp.h',"$PSScriptRoot\test-schedule.cpp"))
$testObjects=@($objects | Where-Object { $_ -ne 'main.obj' })
& link.exe /NOLOGO /MACHINE:X64 /SUBSYSTEM:CONSOLE /OPT:REF /OPT:ICF /INCREMENTAL:NO /OUT:test-schedule.exe test-schedule.obj @testObjects kernel32.lib user32.lib advapi32.lib shell32.lib ws2_32.lib iphlpapi.lib winmm.lib psapi.lib powrprof.lib ole32.lib
if($LASTEXITCODE){throw 'Scheduler test link failed'}
& .\test-schedule.exe
if($LASTEXITCODE){throw "Scheduler test failed ($LASTEXITCODE)"}
