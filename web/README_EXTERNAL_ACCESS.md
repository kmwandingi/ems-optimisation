# 🌐 External Access Setup for EMS Scheduler

## Quick Start

### Option 1: Simple Batch File (Recommended)
1. Double-click `run_external.bat` in the `web/` folder
2. The server will start with external access enabled
3. Look for the network URL in the terminal output

### Option 2: Command Line
```bash
cd web
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

### Option 3: Python Script
```bash
cd web
python start_external_server.py
```

## 🔗 Access URLs

Once started, the app will be accessible at:
- **Local**: `http://localhost:8501`
- **External**: `http://YOUR_IP_ADDRESS:8501`
- **Admin**: `http://YOUR_IP_ADDRESS:8501?admin=true`

## 🔥 Windows Firewall Setup

### Automatic (Run as Administrator)
```cmd
netsh advfirewall firewall add rule name="Streamlit-8501" dir=in action=allow protocol=TCP localport=8501
```

### Manual Steps
1. Open Windows Defender Firewall
2. Click "Advanced settings"
3. Click "Inbound Rules" → "New Rule"
4. Select "Port" → "TCP" → "Specific local ports: 8501"
5. Allow the connection → Apply to all profiles
6. Name: "Streamlit EMS Scheduler"

## 📱 Mobile/External Device Access

1. Connect devices to the same WiFi network
2. Find your computer's IP address:
   ```cmd
   ipconfig
   ```
   Look for "IPv4 Address" under your WiFi adapter
3. Access: `http://YOUR_IP:8501`

## 🔒 Security Features

- **IP-based admin access**: Only specific IPs see admin sidebar
- **Fallback admin access**: Use `?admin=true` parameter
- **CORS disabled**: For external access compatibility
- **XSRF protection disabled**: For testing purposes

## 🚀 Production Deployment Options

### Cloud Deployment
- **Streamlit Cloud**: Free, easy deployment
- **Heroku**: Scalable with database support
- **AWS/Azure**: Full control, enterprise features

### Local Network Server
- **ngrok**: Instant external tunneling
- **Tailscale**: Secure network access
- **Port forwarding**: Router configuration

## 🛠️ Troubleshooting

### Server Won't Start
- Check if port 8501 is already in use
- Try different port: `--server.port 8502`
- Ensure `app.py` exists in current directory

### Can't Access Externally
- Check Windows Firewall settings
- Verify devices are on same network
- Try `ipconfig` to confirm IP address
- Test with `?admin=true` parameter

### Performance Issues
- Limit concurrent users for testing
- Monitor memory usage
- Check database connection limits

## 📊 Monitoring

The server will show:
- Access logs in terminal
- Error messages for debugging
- Performance metrics
- User connection status

## 🔧 Configuration Options

Edit `server_config.py` to customize:
- Default port
- Security settings
- Logging level
- Performance tuning
