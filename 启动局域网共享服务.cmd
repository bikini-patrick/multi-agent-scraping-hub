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
echo ================================================================
echo  正在以【局域网团队共享模式 (0.0.0.0:8790)】启动多智能体采集中枢...
echo  提示：如局域网其他电脑无法连接，请在 Windows 防火墙放行 TCP 8790 端口，
echo        并可在网页右上角「模型设置 -> 局域网团队共享」中设置团队访问口令。
echo ================================================================
.venv\Scripts\python.exe web_server.py --host 0.0.0.0 --open
if errorlevel 1 pause
