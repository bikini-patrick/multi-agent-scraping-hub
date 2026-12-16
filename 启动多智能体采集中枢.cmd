@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    py -3.12 -m venv .venv 2>nul || py -3 -m venv .venv 2>nul || python -m venv .venv || (
        echo 未检测到 Python 3.10+，请先安装 Python 3.12 并勾选 Add to PATH。
        pause
        exit /b 1
    )
)
.venv\Scripts\python.exe -c "import langgraph, DrissionPage, openai, bs4, httpx" 2>nul || .venv\Scripts\python.exe -m pip install -r requirements.txt || (pause & exit /b 1)
.venv\Scripts\python.exe web_server.py --open
if errorlevel 1 pause
