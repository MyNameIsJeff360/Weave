@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================
echo  Weave Language - VS Code extension builder
echo ============================================
echo.

where node >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Node.js is not installed or not on PATH.
    echo         Install it from https://nodejs.org and re-run this script.
    pause
    exit /b 1
)

where npm >nul 2>nul
if errorlevel 1 (
    echo [ERROR] npm was not found ^(it ships with Node.js^). Re-install Node.js.
    pause
    exit /b 1
)

echo [1/2] Packaging extension with vsce ^(via npx^)...
call npx --yes @vscode/vsce package --allow-missing-repository
if errorlevel 1 (
    echo.
    echo [ERROR] Packaging failed. See the output above.
    pause
    exit /b 1
)

echo.
for %%F in (*.vsix) do set "VSIX=%%F"

if not defined VSIX (
    echo [ERROR] No .vsix file was produced.
    pause
    exit /b 1
)

echo Built: %VSIX%
echo.

where code >nul 2>nul
if errorlevel 1 (
    echo [2/2] The 'code' command isn't on PATH, so I can't auto-install it.
    echo       Open VS Code, go to the Extensions panel, click the "..." menu,
    echo       choose "Install from VSIX...", and pick:
    echo         %cd%\%VSIX%
) else (
    echo [2/2] Installing %VSIX% into VS Code...
    call code --install-extension "%VSIX%"
    if errorlevel 1 (
        echo [WARN] Auto-install failed. Install it manually from the Extensions panel instead.
    ) else (
        echo Done. Restart VS Code ^(or reload the window^) and open a .weave file.
    )
)

echo.
pause
