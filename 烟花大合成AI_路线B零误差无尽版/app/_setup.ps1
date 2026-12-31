# -*- coding: utf-8 -*-
# 造梦无双 · 烟花大合成 AI（路线B 零误差无尽版）一键零配置引导脚本
# 完全隔离在当前目录 .runtime 下，不修改系统 PATH 与注册表；无需提前安装 Python！

$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

$AppDir     = $PSScriptRoot
$RootDir    = Split-Path -Parent $AppDir
$RuntimeDir = Join-Path $RootDir ".runtime"
$PyDir      = Join-Path $RuntimeDir "python"
$PyExe      = Join-Path $PyDir "python.exe"
$PywExe     = Join-Path $PyDir "pythonw.exe"
$VenvPyExe  = Join-Path $RuntimeDir "venv\Scripts\python.exe"
$VenvPywExe = Join-Path $RuntimeDir "venv\Scripts\pythonw.exe"
$ReadyFlag  = Join-Path $RuntimeDir ".ready_route_b_v1"
$TarName    = "python311_standalone.tar.gz"

$RelAssetPrimary  = "https://github.com/astral-sh/python-build-standalone/releases/download/20241016/cpython-3.11.10%2B20241016-x86_64-pc-windows-msvc-install_only.tar.gz"
$RelAssetFallback = "https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18%2B20261215-x86_64-pc-windows-msvc-install_only.tar.gz"
$PyUrls = @(
    "https://gh-proxy.com/$RelAssetPrimary",
    "https://ghfast.top/$RelAssetPrimary",
    $RelAssetPrimary,
    "https://gh-proxy.com/$RelAssetFallback",
    $RelAssetFallback
)

$SetupWatch = [System.Diagnostics.Stopwatch]::StartNew()
$ProgressActivity = "造梦无双 · 烟花大合成 AI 环境配置"

function Format-Elapsed {
    $ts = $SetupWatch.Elapsed
    return ("{0:00}:{1:00}" -f [int]$ts.TotalMinutes, $ts.Seconds)
}

function Show-StepProgress {
    param(
        [int]$Percent,
        [string]$Stage,
        [string]$Detail = "",
        [switch]$NoNativeBar
    )
    $p = [Math]::Max(0, [Math]::Min(100, $Percent))
    $width = 24
    $filled = [int][Math]::Round($width * $p / 100.0)
    $bar = ("#" * $filled) + ("-" * ($width - $filled))
    $elapsed = Format-Elapsed
    try {
        $Host.UI.RawUI.WindowTitle = "烟花大合成 AI (作者:酥吸吸苏西) 配置中 [$p%] - $Stage"
    } catch {}
    if (-not $NoNativeBar) {
        try {
            $op = if ($Detail -ne "") { "$Detail (已耗时 $elapsed)" } else { "已耗时 $elapsed" }
            Write-Progress -Activity $ProgressActivity -Status "$Stage ($p%)" -PercentComplete $p -CurrentOperation $op
        } catch {}
    }
    $line = ("  [{0}] {1,3}% | {2} (已耗时 {3})" -f $bar, $p, $Stage, $elapsed)
    if ($Detail -ne "") {
        $line = "$line - $Detail"
    }
    if ($p -ge 100) {
        Write-Host $line -ForegroundColor Green
    } else {
        Write-Host $line -ForegroundColor Cyan
    }
}

function Get-ReadyPython {
    if (Test-Path $PyExe)     { return @{ Py = $PyExe;     Pyw = $PywExe } }
    if (Test-Path $VenvPyExe) { return @{ Py = $VenvPyExe; Pyw = $VenvPywExe } }
    return $null
}

function Launch-Gui($pyInfo) {
    $launcher = Join-Path $AppDir "launcher.py"
    if (Test-Path $pyInfo.Pyw) {
        Start-Process -FilePath $pyInfo.Pyw -ArgumentList "`"$launcher`"" -WorkingDirectory $AppDir
    } else {
        Start-Process -FilePath $pyInfo.Py  -ArgumentList "`"$launcher`"" -WorkingDirectory $AppDir
    }
}

# 快速通道：已经初始化过，1 秒直接弹出图形控制台！
$existing = Get-ReadyPython
if ($existing -and (Test-Path $ReadyFlag)) {
    Show-StepProgress -Percent 100 -Stage "独立运行环境已就绪" -Detail "正在秒开控制台..." -NoNativeBar
    Launch-Gui $existing
    exit 0
}

Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "  造梦无双 · 烟花大合成 AI（路线B 零误差无尽版）" -ForegroundColor Yellow
Write-Host "  ★☆  作者：酥吸吸苏西  ☆★（原创制作与分享）" -ForegroundColor Magenta
Write-Host "  支持 2560x1600 / 1920x1080 | 悬浮暂停继续 | 零漂移无尽冲分" -ForegroundColor DarkCyan
Write-Host "================================================================" -ForegroundColor Cyan
Write-Host "首次运行将自动在当前目录 .runtime 中配置独立绿色运行环境："
Write-Host "  * 不污染系统环境变量与注册表，删除文件夹即彻底卸载"
Write-Host "  * 全程实时显示配置进度（首次约 3~6 分钟，以后双击 1 秒即开！）"
Write-Host ""

Show-StepProgress -Percent 2 -Stage "步骤 1/3 · 检查运行环境"
New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null

# [1/3] 准备独立绿色 Python 3.11 (自带完整 Tkinter 与 Pip) [0% -> 30%]
$pyInfo = Get-ReadyPython
if (-not $pyInfo) {
    Show-StepProgress -Percent 6 -Stage "步骤 1/3 · 下载绿色 Python 3.11（约 45MB）" -Detail "优先国内镜像"
    $downloaded = $false
    Push-Location $RuntimeDir
    try {
        $srcIdx = 0
        foreach ($url in $PyUrls) {
            $srcIdx++
            try {
                Write-Host ("  -> 尝试下载源 ({0}/{1}): {2}" -f $srcIdx, $PyUrls.Count, $url) -ForegroundColor DarkGray
                if (Test-Path $TarName) { Remove-Item $TarName -Force -ErrorAction SilentlyContinue }
                & curl.exe -L --fail --retry 1 --connect-timeout 12 --progress-bar -o $TarName $url
                if ($LASTEXITCODE -eq 0 -and (Test-Path $TarName) -and ((Get-Item $TarName).Length -gt 20000000)) {
                    $downloaded = $true
                    break
                }
            } catch {
                Write-Host "  [!] 该镜像暂不可用，自动切换下一源..." -ForegroundColor Yellow
            }
        }

        if ($downloaded) {
            Show-StepProgress -Percent 22 -Stage "步骤 1/3 · 解压绿色 Python 3.11" -Detail "约需 5~10 秒..."
            & tar.exe -xzf $TarName
            Remove-Item $TarName -Force -ErrorAction SilentlyContinue
            if (Test-Path $PyExe) {
                $pyInfo = @{ Py = $PyExe; Pyw = $PywExe }
            }
        }
    } finally {
        Pop-Location
    }

    # 兜底方案：若网络受限，自动复用本机已安装的 Python 3.10~3.12 创建独立 venv
    if (-not $pyInfo) {
        Show-StepProgress -Percent 20 -Stage "步骤 1/3 · 尝试复用本机 Python 3.10~3.12"
        $sysCands = @(
            @("py", "-3.11"),
            @("py", "-3.12"),
            @("py", "-3.10"),
            @("python", "")
        )
        foreach ($cand in $sysCands) {
            try {
                $cmd = $cand[0]; $arg0 = $cand[1]
                $chkArgs = @()
                if ($arg0 -ne "") { $chkArgs += $arg0 }
                $chkArgs += @("-c", "import sys, tkinter; assert (3,10) <= sys.version_info[:2] <= (3,12); print(sys.executable)")
                $foundExe = & $cmd @chkArgs 2>$null
                if ($LASTEXITCODE -eq 0 -and $foundExe) {
                    $foundExe = ($foundExe | Select-Object -Last 1).Trim()
                    Write-Host "  [OK] 找到兼容系统 Python: $foundExe，正在创建隔离 venv..." -ForegroundColor Green
                    & $foundExe -m venv (Join-Path $RuntimeDir "venv")
                    if (Test-Path $VenvPyExe) {
                        $pyInfo = @{ Py = $VenvPyExe; Pyw = $VenvPywExe }
                        break
                    }
                }
            } catch {}
        }
    }

    if (-not $pyInfo) {
        Write-Progress -Activity $ProgressActivity -Completed
        Write-Host ""
        Write-Host "[ERROR] 无法自动下载或找到兼容的 Python 3.10~3.12 环境。" -ForegroundColor Red
        Write-Host "请检查网络连接后重试，或安装 Python 3.11 (https://www.python.org/downloads/) 后再次双击本脚本。" -ForegroundColor Yellow
        Read-Host "按回车键退出"
        exit 1
    }
}

$ActivePy = $pyInfo.Py
Show-StepProgress -Percent 30 -Stage "步骤 1/3 完成 · Python 3.11 环境就绪"

# [2/3] 通过国内高速 PyPI 镜像逐项安装核心依赖，实时推进 30% -> 60%
Write-Host ""
Show-StepProgress -Percent 31 -Stage "步骤 2/3 · 安装 AI 与视觉加速库（共 6 项）"
$pkgSteps = @(
    @{ Spec = @("numpy<2.3");                  Label = "numpy（数值矩阵核心）";    Pct = 36 },
    @{ Spec = @("numpy<2.3", "opencv-python"); Label = "opencv-python（视觉识别）"; Pct = 42 },
    @{ Spec = @("numpy<2.3", "pillow");        Label = "pillow（图像处理）";       Pct = 46 },
    @{ Spec = @("numpy<2.3", "scipy");         Label = "scipy（科学计算）";        Pct = 51 },
    @{ Spec = @("numpy<2.3", "pywin32");       Label = "pywin32（窗口与鼠标控制）"; Pct = 55 },
    @{ Spec = @("numpy<2.3", "numba");         Label = "numba（24核物理加速引擎）"; Pct = 59 }
)
$mirrors = @(
    @{ Url = "https://pypi.tuna.tsinghua.edu.cn/simple"; Host = "pypi.tuna.tsinghua.edu.cn"; Name = "清华镜像" },
    @{ Url = "https://mirrors.aliyun.com/pypi/simple/";  Host = "mirrors.aliyun.com";        Name = "阿里云镜像" },
    @{ Url = "https://pypi.org/simple";                  Host = "pypi.org";                  Name = "官方源" }
)

$activeMirrorIdx = 0
$pkgIdx = 0
foreach ($step in $pkgSteps) {
    $pkgIdx++
    $startPct = 31 + [int][Math]::Floor(($pkgIdx - 1) * 4.5)
    Show-StepProgress -Percent $startPct -Stage ("步骤 2/3 · 安装 ({0}/{1}) {2}" -f $pkgIdx, $pkgSteps.Count, $step.Label)

    $installed = $false
    for ($attempt = 0; $attempt -lt $mirrors.Count; $attempt++) {
        $mIdx = ($activeMirrorIdx + $attempt) % $mirrors.Count
        $m = $mirrors[$mIdx]
        Write-Host ("    -> 镜像源: {0}" -f $m.Name) -ForegroundColor DarkGray
        & $ActivePy -m pip install --no-warn-script-location --disable-pip-version-check --progress-bar on -i $m.Url --trusted-host $m.Host @($step.Spec)
        if ($LASTEXITCODE -eq 0) {
            $activeMirrorIdx = $mIdx
            $installed = $true
            break
        }
        Write-Host ("    [!] {0} 安装未成功，自动切换备用镜像..." -f $m.Name) -ForegroundColor Yellow
    }

    if (-not $installed) {
        Write-Progress -Activity $ProgressActivity -Completed
        Write-Host ("[ERROR] 依赖 {0} 安装失败，请检查网络或代理设置后重试。" -f $step.Label) -ForegroundColor Red
        Read-Host "按回车键退出"
        exit 1
    }
    Show-StepProgress -Percent $step.Pct -Stage ("步骤 2/3 · ({0}/{1}) {2} 已就绪" -f $pkgIdx, $pkgSteps.Count, $step.Label)
}

& $ActivePy -c "import cv2, numpy, scipy, PIL, numba, win32gui, tkinter; print('  [OK] 全部 6 项核心依赖校验通过')"
if ($LASTEXITCODE -ne 0) {
    Write-Progress -Activity $ProgressActivity -Completed
    Write-Host "[ERROR] 依赖校验失败，请重试。" -ForegroundColor Red
    Read-Host "按回车键退出"
    exit 1
}
Show-StepProgress -Percent 60 -Stage "步骤 2/3 完成 · 全部加速库就绪"

# 清除上方 PowerShell 进度横幅，交由 Python 实时刷新 60% -> 98% 动态进度条与计时器
try { Write-Progress -Activity $ProgressActivity -Completed } catch {}

# [3/3] 首次预编译路线B 24核 Numba 引擎（60% -> 98% 实时进度条 + 计时器，以后 1 秒秒开）
Write-Host ""
Show-StepProgress -Percent 60 -Stage "步骤 3/3 · 首次编译 5 组 Numba 极速内核" -Detail "实时进度如下" -NoNativeBar
& $ActivePy -u (Join-Path $AppDir "route_b_live.py") --precompile --progress-base 60
if ($LASTEXITCODE -ne 0) {
    Write-Host "  [!] 预编译跳过，将在首次运行时自动编译。" -ForegroundColor Yellow
}

"ready route-b v1" | Out-File -FilePath $ReadyFlag -Encoding UTF8 -Force
Write-Host ""
Show-StepProgress -Percent 100 -Stage "全部配置完成！" -Detail "正在启动《烟花大合成 AI 控制台》..." -NoNativeBar
Start-Sleep -Milliseconds 800
Launch-Gui $pyInfo
exit 0
