@echo off
REM เก็บภาพ bmatraffic 1 รอบ (ตั้ง Task Scheduler ให้เรียกทุก 15 นาที) ดู src/bkk_traffic/scrape/bmatraffic.py
cd /d "%~dp0.."
set PYTHONIOENCODING=utf-8
set PYTHONPATH=src
"%USERPROFILE%\.venvs\bkk\Scripts\python.exe" -m bkk_traffic.scrape.bmatraffic --once >> "data\bmatraffic_task.log" 2>&1
