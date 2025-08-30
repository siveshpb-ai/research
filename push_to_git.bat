@echo off
echo ========================================
echo    AgriCLIP-CNN Git Push Helper
echo ========================================
echo.

REM Check if Git is installed
git --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Git is not installed!
    echo Please install Git from: https://git-scm.com/
    echo Then run this script again.
    pause
    exit /b 1
)

echo Git is installed. Proceeding...
echo.

REM Initialize Git repository (if not already done)
if not exist ".git" (
    echo Initializing Git repository...
    git init
    echo.
)

REM Add all essential files
echo Adding essential files to Git...
git add README.md
git add requirements.txt
git add setup.py
git add .gitignore
git add dashboard.py
git add train.py
git add streamlit_app.py
git add src/
git add configs/
git add experiments/agriclip_cnn_experiment/
git add results/.gitkeep
git add EVALUATOR_GUIDE.md
git add GIT_SETUP.md
git add DEPLOYMENT.md
git add DEPLOYMENT_SUMMARY.md
git add STREAMLIT_DEPLOYMENT.md

echo.
echo Files added successfully!
echo.

REM Check status
echo Current Git status:
git status
echo.

REM Ask for commit message
set /p commit_msg="Enter commit message (or press Enter for default): "
if "%commit_msg%"=="" set commit_msg="Initial commit: AgriCLIP-CNN research implementation with trained models and results"

REM Commit
echo.
echo Committing changes...
git commit -m %commit_msg%

echo.
echo ========================================
echo    Next Steps:
echo ========================================
echo.
echo 1. Create a GitHub repository at: https://github.com/new
echo 2. Copy the repository URL
echo 3. Run: git remote add origin YOUR_REPOSITORY_URL
echo 4. Run: git push -u origin main
echo.
echo Or use the GitHub CLI if installed:
echo gh repo create agriclip-cnn --public --source=. --remote=origin --push
echo.
echo ========================================
echo.
pause
