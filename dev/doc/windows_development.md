# Windows 构建、测试与发布

使用 Visual Studio 的 C++ 桌面工作负载、CMake、vcpkg、Qt 5.15.2 和 Python 3。开发工具测试使用 NumPy 和 Pillow，可用 `python -m pip install numpy Pillow` 安装到选定的 Python 环境。安装工具链的路径和 Python 解释器由本机提供。

NAVI 稠密真值评估还需要 SciPy、OpenCV、trimesh 和 rtree，可用 `python -m pip install scipy opencv-python trimesh rtree` 配置。

## 从新目录构建

以下命令均从 `colite-release` 仓库根目录运行。先准备 Qt SDK。若本机已有 Qt 5.15.2 MSVC x64 SDK，可在下一步直接指定该路径。

```powershell
python scripts/fetch_qt.py --platform windows --destination dev/output/sdk/qt --cache dev/output/sdk/qt-downloads
```

使用发布仓库随附的 [Windows 构建入口](../../scripts/build_windows.ps1)。以下参数中的工具链路径替换为本机实际位置。

```powershell
$qt = Join-Path $PWD 'dev/output/sdk/qt/5.15.2/msvc2019_64'
$vcpkg = 'C:/path/to/vcpkg'
$python = (Get-Command python).Source
./scripts/build_windows.ps1 -QtRoot $qt -VcpkgRoot $vcpkg -PythonExecutable $python -Jobs 4
$native = Join-Path $PWD 'dev/output/windows-release/dependencies/x64-windows-colite/bin'
$env:PATH = "$qt/bin;$native;$env:PATH"
ctest --test-dir dev/output/windows-release/build -C Release -L development --output-on-failure
```

CUDA 构建默认使用 `dev/output/windows-release-cuda/`，与 CPU 共用 `dev/output/windows-release/dependencies/`。例如 RTX 4070 SUPER 使用以下命令。

```powershell
./scripts/build_windows.ps1 -QtRoot $qt -VcpkgRoot $vcpkg -PythonExecutable $python `
  -Cuda -CudaToolkitRoot $env:CUDA_PATH -CudaArchitectures 89 -Jobs 4
```

已有同一 triplet 的完整依赖时，可在两条构建命令中加入 `-UseInstalledDependencies`，并用 `-DependencyRoot` 指向该 triplet 的父目录。Ninja 构建在对应 Visual Studio 的 x64 开发环境中运行，加入 `-Generator Ninja`。若 `ninja.exe` 未加入 `PATH`，用 `-NinjaExecutable` 指定其位置。切换生成器或迁移仓库后应使用新的构建目录。

单独改动 GUI 时，也可用 `./dev/script/build_gui.ps1 -QtRoot $qt -DependencyPrefix dev/output/windows-release/dependencies/x64-windows-colite -Test`。该入口把独立 GUI 构建放到 `dev/output/gui_workbench/`。

## 安装验证

```powershell
$install = 'dev/output/windows-release/install'
& "$install/bin/colite.exe" --build-info
& "$install/bin/colite_gui.exe" --build-info
python scripts/smoke_installed.py --prefix $install --output_path dev/output/dev-installed-smoke
```

本地真图验证可使用 `dev/data/building-18`。用部署目录中的 `colite.exe recon_auto`，并给每次运行分配 `dev/output/` 下的独立输出目录。验收记录应包含注册图数、实际深度图后端、融合点数和有纹理的网格面数。编译、安装与平台依赖的完整选项见[构建与安装](../../INSTALL.md)。

## 生成 Windows 发布候选包

合并版本 PR 后，在干净的发布提交上重新构建并验收 CPU 和 CUDA 两个安装目录。将与实际运行库对应的 Qt 源码及其他随包分发的源码归档放入 `dev/output/release-inputs/`。下面使用 0.2.1 的 Qt 5.15.2、OpenCV 4.12.0 和 Ceres 源码归档名。升级运行库时，按构建清单更新这些输入。

- `qtbase-v5.15.2.tar.gz` 下载自 [Qt Base v5.15.2](https://codeload.github.com/qt/qtbase/tar.gz/refs/tags/v5.15.2)。
- `opencv-4.12.0.tar.gz` 下载自 [OpenCV 4.12.0](https://codeload.github.com/opencv/opencv/tar.gz/refs/tags/4.12.0)。
- `ceres-solver-85331393dc0dff09f6fb9903ab0c4bfa3e134b01.tar.gz` 下载自 [vcpkg 所用的 Ceres 提交](https://codeload.github.com/ceres-solver/ceres-solver/tar.gz/85331393dc0dff09f6fb9903ab0c4bfa3e134b01)。

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$version = (Get-Content version.json -Raw | ConvertFrom-Json).version
$inputs = 'dev/output/release-inputs'
$candidate = New-Item -ItemType Directory "dev/output/release-$version-$(Get-Date -Format yyyyMMdd-HHmmss)"
$cpu = Join-Path $candidate.FullName "colite-$version-windows-x64-cpu"
$cuda = Join-Path $candidate.FullName "colite-$version-windows-x64-cuda-sm_89"
Copy-Item -Recurse 'dev/output/windows-release/install' $cpu
Copy-Item -Recurse 'dev/output/windows-release-cuda/install' $cuda
foreach ($package in $cpu, $cuda) {
  & $python scripts/collect_desktop_sources.py --install $package `
    --qt-source "$inputs/qtbase-v5.15.2.tar.gz" `
    --extra-source "$inputs/opencv-4.12.0.tar.gz" `
    --extra-source "$inputs/ceres-solver-85331393dc0dff09f6fb9903ab0c4bfa3e134b01.tar.gz"
  if ($LASTEXITCODE) { throw "Source collection failed for $package" }
}
$packages = @('--package', $cpu, '--package', $cuda)
$artifacts = Join-Path $candidate.FullName 'artifacts'
& $python scripts/seal_desktop_candidate.py probe @packages
if ($LASTEXITCODE) { throw 'Package probe failed' }
& $python scripts/seal_desktop_candidate.py seal @packages --output $artifacts
if ($LASTEXITCODE) { throw 'Package sealing failed' }
& $python scripts/seal_desktop_candidate.py verify @packages
if ($LASTEXITCODE) { throw 'Package verification failed' }
& $python scripts/seal_desktop_candidate.py archive @packages --output $artifacts
if ($LASTEXITCODE) { throw 'Package archiving failed' }
```

在目标 Windows 环境解压并验证 ZIP 后，用已封存的提交打版本 tag，把验收通过的 Windows ZIP 及对应校验和上传到 GitHub Release。
