@echo off
echo 🚀 Starting EMS Scheduler with External Access
echo.

cd /d "%~dp0"

echo 📂 Current directory: %CD%
echo 🔍 Checking for app.py...

if not exist "app.py" (
    echo ❌ app.py not found in current directory
    pause
    exit /b 1
)

echo ✅ Found app.py
echo.

echo 🌐 Starting Streamlit server with external access...
echo 💡 The app will be accessible from other devices on your network
echo ⚠️  Make sure Windows Firewall allows the connection
echo.

streamlit run app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true --server.enableCORS false --server.enableXsrfProtection false

echo.
echo 🛑 Server stopped
pause
