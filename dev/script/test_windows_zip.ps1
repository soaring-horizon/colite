param(
  [Parameter(Mandatory)][string]$Archive,
  [Parameter(Mandatory)][string]$ImageRoot,
  [Parameter(Mandatory)][string]$OutputRoot,
  [Parameter(Mandatory)][ValidateSet('cpu','cuda')][string]$Backend,
  [switch]$RequireCleanHost
)

$ErrorActionPreference = 'Stop'
$Archive = (Resolve-Path -LiteralPath $Archive).Path
$ImageRoot = (Resolve-Path -LiteralPath $ImageRoot).Path
$OutputRoot = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($OutputRoot)
if (Test-Path -LiteralPath $OutputRoot) { throw 'OutputRoot must be a new directory' }
$images = @(Get-ChildItem -LiteralPath $ImageRoot -File -Filter '*.jpg')
if ($images.Count -ne 18) { throw 'Use the 18-image Building-18 fixture' }
$systemVcomp = Test-Path -LiteralPath (Join-Path $env:WINDIR 'System32/vcomp140.dll')
$administrator = [Security.Principal.WindowsPrincipal]::new(
    [Security.Principal.WindowsIdentity]::GetCurrent()
).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
$visibleTools = @(Get-Command cl.exe,nvcc.exe,qmake.exe -ErrorAction SilentlyContinue)
if ($RequireCleanHost -and ($systemVcomp -or $administrator -or $visibleTools.Count)) {
  throw 'Clean-host acceptance requires a standard account, no system VCOMP140.dll and no SDK tools'
}

$null = New-Item -ItemType Directory -Path $OutputRoot
$extracted = Join-Path $OutputRoot 'extracted'
Expand-Archive -LiteralPath $Archive -DestinationPath $extracted
$bin = Join-Path $extracted 'bin'
$cli = Join-Path $bin 'colite.exe'
$gui = Join-Path $bin 'colite_gui.exe'
foreach ($file in @($cli, $gui, (Join-Path $bin 'vcomp140.dll'))) {
  if (!(Test-Path -LiteralPath $file -PathType Leaf)) { throw "Missing $file" }
}
$temp = (New-Item -ItemType Directory -Path (Join-Path $OutputRoot 'temp')).FullName
$report = [ordered]@{
  backend = $Backend
  archive_sha256 = (Get-FileHash -LiteralPath $Archive -Algorithm SHA256).Hash
  os = [Environment]::OSVersion.VersionString
  system_vcomp140 = $systemVcomp
  elevated_account = $administrator
  sdk_tools_in_path = @($visibleTools | ForEach-Object Name)
  input_sha256 = [ordered]@{}
}
foreach ($image in $images) {
  $report.input_sha256[$image.Name] = (Get-FileHash -LiteralPath $image.FullName -Algorithm SHA256).Hash
}

function Invoke-Worker([string[]]$Arguments, [string]$LogName) {
  $started = [Diagnostics.Stopwatch]::StartNew()
  $log = Join-Path $OutputRoot $LogName
  $quoted = ($Arguments | ForEach-Object { '"' + ($_ -replace '(\\+)$', '$1$1') + '"' }) -join ' '
  $worker = Start-Process -FilePath $cli -ArgumentList $quoted -WorkingDirectory $bin -WindowStyle Hidden `
    -RedirectStandardOutput $log -RedirectStandardError "$log.stderr" -Wait -PassThru
  if ($worker.ExitCode) { throw "Worker failed ($($worker.ExitCode)). See $log and $log.stderr" }
  $started.Elapsed.TotalSeconds
}

function Get-PlyCount([string]$Path, [string]$Element) {
  $reader = [IO.StreamReader]::new($Path)
  try {
    while ($null -ne ($line = $reader.ReadLine()) -and $line -ne 'end_header') {
      if ($line -match "^element $Element (\d+)$") { return [long]$Matches[1] }
    }
  } finally { $reader.Dispose() }
  return 0
}

$environment = @{}
$envNames = @('PATH','TEMP','TMP','APPDATA','LOCALAPPDATA') + @(
  Get-ChildItem Env: | Where-Object Name -Match '^(QT_|VCPKG_|CUDA_PATH|VSCMD|VCINSTALL|LIB$|LIBPATH$|INCLUDE$)' |
    ForEach-Object Name)
foreach ($name in $envNames) {
  $environment[$name] = [Environment]::GetEnvironmentVariable($name, 'Process')
  [Environment]::SetEnvironmentVariable($name, $null, 'Process')
}
try {
  $env:PATH = "$env:WINDIR/System32;$env:WINDIR"
  $env:TMP = $env:TEMP = $temp
  $env:APPDATA = $env:LOCALAPPDATA = (New-Item -ItemType Directory -Path (Join-Path $OutputRoot 'profile')).FullName
  $report.cli_identity = (& $cli --build-info | ConvertFrom-Json)
  if ($LASTEXITCODE -or !$report.cli_identity.source_revision) { throw 'CLI build identity failed' }
  $guiLog = Join-Path $OutputRoot 'gui-build-info.json'
  $info = Start-Process -FilePath $gui -ArgumentList '--build-info' -WorkingDirectory $bin -WindowStyle Hidden `
    -RedirectStandardOutput $guiLog -PassThru
  if (!$info.WaitForExit(30000)) { $info.Kill(); throw 'GUI build identity timed out' }
  if ($info.ExitCode) { throw "GUI build identity failed ($($info.ExitCode))" }
  $guiIdentity = Get-Content -Raw -LiteralPath $guiLog | ConvertFrom-Json
  if ($guiIdentity.source_revision -ne $report.cli_identity.source_revision -or
      $guiIdentity.version -ne $report.cli_identity.version) { throw 'GUI and CLI identities differ' }
  $process = Start-Process -FilePath $gui -WorkingDirectory $bin -WindowStyle Hidden -PassThru
  try {
    if ($process.WaitForExit(2000)) { throw "GUI exited during startup ($($process.ExitCode))" }
    $report.gui_started = $true
  } finally {
    if (!$process.HasExited) { $process.Kill(); $process.WaitForExit() }
  }

  $workspace = Join-Path $OutputRoot 'reconstruction'
  $gpu = if ($Backend -eq 'cuda') { '1' } else { '0' }
  $command = @('recon_auto','--image_path',$ImageRoot,'--output_path',$workspace,
    '--sfm.ImageReader.single_camera','1','--sfm.FeatureExtraction.use_gpu',$gpu,
    '--sfm.FeatureExtraction.max_image_size','1280','--sfm.SiftExtraction.max_num_features','1600',
    '--sfm.FeatureExtraction.num_threads','6','--sfm.FeatureMatching.num_threads','6',
    '--sfm.FeatureMatching.use_gpu',$gpu,'--sfm.Mapper.num_threads','6','--sfm.Mapper.random_seed','42',
    '--mvs.Colite.patch_match_backend',$Backend,'--mvs.PatchMatchStereo.num_threads','6',
    '--mvs.StereoFusion.num_threads','6','--mvs.default_random_seed','42',
    '--mesher','poisson','--PoissonMeshing.trim','0','--PoissonMeshing.num_threads','6',
    '--simplify','1','--texture','1','--MeshTextureMapping.num_threads','6','--resume')
  if ($Backend -eq 'cuda') {
    $command += @('--sfm.Colite.feature_extractor','cuda_vlfeat','--mvs.PatchMatchStereo.max_image_size','320',
      '--mvs.PatchMatchStereo.num_iterations','3','--mvs.PatchMatchStereo.window_radius','3',
      '--mvs.PatchMatchStereo.num_samples','3','--mvs.Colite.max_num_source_images','8','--PoissonMeshing.depth','8')
  } else {
    $command += @('--mvs.PatchMatchStereo.max_image_size','112','--mvs.PatchMatchStereo.num_iterations','1',
      '--mvs.PatchMatchStereo.window_radius','1','--mvs.PatchMatchStereo.num_samples','1',
      '--mvs.Colite.max_num_source_images','2','--PoissonMeshing.depth','6','--mvs.input_type','photometric',
      '--mvs.PatchMatchStereo.geom_consistency','0','--mvs.PatchMatchStereo.filter','0',
      '--mvs.Colite.patch_match_directional_hmm','0','--mvs.Colite.patch_match_bilateral_ncc','0',
      '--mvs.StereoFusion.min_num_pixels','1')
  }
  $report.command = $command
  $report.cold_seconds = Invoke-Worker $command 'run.log'
  $summary = Get-Content -LiteralPath (Join-Path $workspace 'sfm/summary.txt')
  if (!($summary -match '^registered_images 18$')) { throw 'Expected all 18 images to register' }
  $stats = Join-Path $workspace 'mvs/stereo/patch_match.tsv'
  if (!(Test-Path -LiteralPath $stats)) { $stats = Join-Path $workspace 'mvs/stereo/patch_match_initial.tsv' }
  $rows = @(Import-Csv -LiteralPath $stats -Delimiter "`t")
  if ($rows.Count -ne 18 -or @($rows | Where-Object actual_backend -ne $Backend).Count) {
    throw "Expected 18 depth maps using $Backend"
  }
  $suffix = if ($Backend -eq 'cuda') { '*.geometric.bin' } else { '*.photometric.bin' }
  $report.depth_maps = @(Get-ChildItem -LiteralPath (Join-Path $workspace 'mvs/stereo/depth_maps') -Filter $suffix -File).Count
  $report.fused_points = Get-PlyCount (Join-Path $workspace 'mvs/fused.ply') 'vertex'
  $mesh = Join-Path $workspace 'surface/textured/mesh.ply'
  $report.textured_faces = Get-PlyCount $mesh 'face'
  if ($report.depth_maps -ne 18 -or !$report.fused_points -or !$report.textured_faces) {
    throw 'Missing or empty reconstruction output'
  }
  $meshHash = (Get-FileHash -LiteralPath $mesh -Algorithm SHA256).Hash
  $report.resume_seconds = Invoke-Worker $command 'resume.log'
  $resume = Get-Content -LiteralPath (Join-Path $OutputRoot 'resume.log')
  foreach ($stage in @('recon_sfm', 'image_undistorter', 'patch_match_stereo', 'stereo_fusion',
                       'poisson_mesher', 'mesh_simplifier', 'mesh_texturer')) {
    if (!($resume -match "^SKIP $stage ")) { throw "Resume did not reuse $stage" }
  }
  if ($meshHash -ne (Get-FileHash -LiteralPath $mesh -Algorithm SHA256).Hash) {
    throw 'Resume did not reuse the completed output'
  }
  $report.complete = $true
} finally {
  foreach ($name in $envNames) {
    [Environment]::SetEnvironmentVariable($name, $environment[$name], 'Process')
  }
  $report | ConvertTo-Json -Depth 6 | Set-Content -Encoding utf8 -LiteralPath (Join-Path $OutputRoot 'report.json')
}
