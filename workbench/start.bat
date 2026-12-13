@echo off
chcp 65001 >nul
cd /d %~dp0
where python >nul 2>nul && (python serve.py 8765 & goto :eof)
where py >nul 2>nul && (py serve.py 8765 & goto :eof)
echo 未找到 Python，请直接双击 index.html 使用。
pause
