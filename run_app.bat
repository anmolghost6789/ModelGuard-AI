@echo off
echo Launching ModelGuard-AI Research Dashboard...
python -m streamlit run 03_Source_Code/dashboard/dashboard_app.py --browser.gatherUsageStats false
pause
