"""
Simple external server launcher for EMS Scheduler
Run this to start the app with external access
"""

import subprocess
import sys
import socket
import time
from pathlib import Path

def get_local_ip():
    """Get local IP for external access."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
        return local_ip
    except:
        return "localhost"

def find_available_port(start_port=8501):
    """Find available port."""
    for port in range(start_port, start_port + 50):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(('', port))
                return port
        except OSError:
            continue
    return 8501

def main():
    # Get current directory and app path
    current_dir = Path(__file__).parent
    app_path = current_dir / "app.py"
    
    if not app_path.exists():
        print(f"❌ App file not found: {app_path}")
        return
    
    # Find available port
    port = find_available_port()
    local_ip = get_local_ip()
    
    print(f"🚀 Starting EMS Scheduler with external access...")
    print(f"📂 App location: {app_path}")
    print(f"🌐 Port: {port}")
    
    # Streamlit command for external access
    cmd = [
        sys.executable, "-m", "streamlit", "run",
        str(app_path),
        "--server.port", str(port),
        "--server.address", "0.0.0.0",
        "--server.headless", "true",
        "--server.enableCORS", "false",
        "--server.enableXsrfProtection", "false",
        "--browser.gatherUsageStats", "false"
    ]
    
    print(f"💻 Command: streamlit run app.py --server.address 0.0.0.0 --server.port {port}")
    print(f"\n⏳ Starting server...")
    
    try:
        # Start the server
        process = subprocess.run(cmd, cwd=current_dir)
    except KeyboardInterrupt:
        print(f"\n🛑 Server stopped by user")
    except Exception as e:
        print(f"❌ Error starting server: {e}")

if __name__ == "__main__":
    main()
