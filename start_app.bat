@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo   ShuttleTrack 羽球場動態軌跡分析系統
echo ============================================

if not exist "%~dp0env\Scripts\python.exe" (
    echo [首次啟動] 未偵測到虛擬環境 env，正在自動建置環境與安裝相依套件...
    where python >nul 2>nul
    if errorlevel 1 (
        echo [錯誤] 找不到系統 Python！請先安裝 Python 3.10 以上版本並勾選 Add Python to PATH。
        pause
        exit /b 1
    )
    python -m venv "%~dp0env"
    if errorlevel 1 (
        echo [錯誤] 建立虛擬環境失敗，請確認本機 Python 安裝是否正常。
        pause
        exit /b 1
    )
    "%~dp0env\Scripts\python.exe" -m pip install --upgrade pip
    "%~dp0env\Scripts\python.exe" -m pip install -r "%~dp0requirements.txt"
    if errorlevel 1 (
        echo [錯誤] 安裝相依套件失敗，請檢查網路連線或 requirements.txt。
        pause
        exit /b 1
    )
    echo [完成] 環境建置完成！
)

echo.
echo 正在啟動 Streamlit 互動網頁介面...
echo (瀏覽器將自動開啟；關閉此視窗即可停止系統)
echo ============================================
"%~dp0env\Scripts\python.exe" -m streamlit run "%~dp0app.py"
pause
