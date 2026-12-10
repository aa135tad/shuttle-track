@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo   ShuttleTrack 羽球場動態軌跡分析系統啟動中...
echo   (關閉此視窗即可停止系統)
echo ============================================
"%~dp0env\Scripts\python.exe" -m streamlit run "%~dp0app.py"
pause
