"""
External server configuration for EMS Scheduler app
Provides robust external access with security and performance optimizations
"""

import os
import sys
import subprocess
import socket
import threading
import time
from pathlib import Path

class StreamlitServer:
    def __init__(self, port=8501, host="0.0.0.0"):
        self.port = port
        self.host = host
        self.process = None
        
    def get_local_ip(self):
        """Get the local IP address for external access."""
        try:
            # Connect to a remote address to determine local IP
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
            s.close()
            return local_ip
        except Exception:
            return "localhost"
    
    def find_available_port(self, start_port=8501):
        """Find an available port starting from start_port."""
        for port in range(start_port, start_port + 100):
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.bind(('', port))
                    return port
            except OSError:
                continue
        raise RuntimeError("No available ports found")
    
    def start_server(self, app_file="app.py"):
        """Start the Streamlit server with external access configuration."""
        # Find available port
        self.port = self.find_available_port(self.port)
        
        # Get current directory
        current_dir = Path(__file__).parent
        app_path = current_dir / app_file
        
        if not app_path.exists():
            raise FileNotFoundError(f"App file not found: {app_path}")
        
        # Streamlit command with external access configuration
        cmd = [
            sys.executable, "-m", "streamlit", "run",
            str(app_path),
            "--server.port", str(self.port),
            "--server.address", self.host,
            "--server.headless", "true",
            "--server.enableCORS", "false",
            "--server.enableXsrfProtection", "false",
            "--browser.gatherUsageStats", "false"
        ]
        
        print(f"Starting Streamlit server...")
        print(f"Command: {' '.join(cmd)}")
        
        # Start the process
        self.process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=current_dir
        )
        
        # Wait a moment for server to start
        time.sleep(3)
        
        # Check if process is still running
        if self.process.poll() is None:
            local_ip = self.get_local_ip()
            print(f"\n🚀 Server started successfully!")
            print(f"📱 Local access: http://localhost:{self.port}")
            print(f"🌐 External access: http://{local_ip}:{self.port}")
            print(f"🔧 Admin access: http://{local_ip}:{self.port}?admin=true")
            print(f"\n💡 Share the external URL with others for testing")
            print(f"⚠️  Make sure Windows Firewall allows port {self.port}")
            return True
        else:
            # Get error output
            stdout, stderr = self.process.communicate()
            print(f"❌ Server failed to start!")
            print(f"Error: {stderr}")
            return False
    
    def stop_server(self):
        """Stop the Streamlit server."""
        if self.process and self.process.poll() is None:
            self.process.terminate()
            self.process.wait()
            print("🛑 Server stopped")
    
    def monitor_server(self):
        """Monitor server output in real-time."""
        if not self.process:
            print("No server process to monitor")
            return
        
        def read_output():
            for line in iter(self.process.stdout.readline, ''):
                if line:
                    print(f"[SERVER] {line.strip()}")
        
        def read_errors():
            for line in iter(self.process.stderr.readline, ''):
                if line:
                    print(f"[ERROR] {line.strip()}")
        
        # Start monitoring threads
        threading.Thread(target=read_output, daemon=True).start()
        threading.Thread(target=read_errors, daemon=True).start()

def check_firewall_port(port):
    """Check if Windows Firewall might be blocking the port."""
    try:
        result = subprocess.run(
            ["netsh", "advfirewall", "firewall", "show", "rule", f"name=Streamlit-{port}"],
            capture_output=True, text=True
        )
        return "No rules match" not in result.stdout
    except:
        return False

def add_firewall_rule(port):
    """Add Windows Firewall rule for the port."""
    try:
        cmd = [
            "netsh", "advfirewall", "firewall", "add", "rule",
            f"name=Streamlit-{port}",
            "dir=in", "action=allow", "protocol=TCP",
            f"localport={port}"
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        return result.returncode == 0
    except:
        return False

if __name__ == "__main__":
    server = StreamlitServer()
    
    try:
        # Start server
        if server.start_server():
            # Check firewall
            if not check_firewall_port(server.port):
                print(f"\n🔥 Windows Firewall might be blocking port {server.port}")
                print(f"💡 Run as administrator to automatically add firewall rule")
                print(f"🔧 Or manually allow port {server.port} in Windows Firewall")
                
                # Try to add firewall rule (requires admin)
                try:
                    if add_firewall_rule(server.port):
                        print(f"✅ Firewall rule added for port {server.port}")
                except:
                    pass
            
            # Monitor server
            server.monitor_server()
            
            # Keep server running
            print(f"\n⌨️  Press Ctrl+C to stop the server")
            try:
                while server.process.poll() is None:
                    time.sleep(1)
            except KeyboardInterrupt:
                print(f"\n🛑 Stopping server...")
                server.stop_server()
        
    except Exception as e:
        print(f"❌ Error: {e}")
        server.stop_server()
