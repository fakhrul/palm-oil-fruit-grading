@echo off
echo ========================================
echo Palm Oil Fruit Grading System Demo
echo ========================================
echo.

echo Activating conda environment...
call conda activate palm-oil-grader

echo.
echo Starting application...
echo Dashboard will open at: http://localhost:5000
echo.
echo Press Ctrl+C to stop the demo
echo ========================================

python app.py

pause