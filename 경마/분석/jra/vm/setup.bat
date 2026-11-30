@echo off
rem JRA collector setup: 32-bit Python 3.11 + pywin32 + JV-Link. Logs to C:\jra\setup.log
mkdir C:\jra 2>nul
cd /d C:\jra
set H=http://192.168.64.1:8765
curl -sS -o jra_collect.py %H%/jra_collect.py
curl -sS -o JV-Link.exe %H%/JV-Link.exe
curl -sS -L -o py311-32.exe https://www.python.org/ftp/python/3.11.9/python-3.11.9.exe
py311-32.exe /quiet InstallAllUsers=0 PrependPath=0 Include_launcher=1 Include_test=0
set PY=%LOCALAPPDATA%\Programs\Python\Python311-32\python.exe
"%PY%" -m pip install --quiet pywin32
"%PY%" -c "import struct,win32com; print('python bits', struct.calcsize('P')*8, 'pywin32 ok')"
start "" C:\jra\JV-Link.exe
