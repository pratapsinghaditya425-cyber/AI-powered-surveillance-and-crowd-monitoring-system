from flask import Flask, Response, jsonify, request
import cv2
from ultralytics import YOLO
import threading
import time
import os
import base64
from datetime import datetime

app = Flask(__name__)

print("Loading YOLOv8 model...")
model = YOLO('yolov8n.pt')
print("Model loaded!")

# Global variables
camera = None
frame_buffer = None
detection_buffer = None
previous_frame = None
total_alerts = 0
is_running = False
source_type = None
event_log = []

# Create snapshots folder
os.makedirs("snapshots", exist_ok=True)


def init_source(source):
    """Initialize camera or video file"""
    global camera
    camera = cv2.VideoCapture(source)
    if not camera.isOpened():
        print("Error: Could not open source!")
        return False
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print(f"Source initialized: {source}")
    return True


def process_frames():
    """Process frames continuously"""
    global frame_buffer, detection_buffer, previous_frame, total_alerts, is_running, event_log

    while is_running:
        try:
            success, frame = camera.read()

            if not success:
                # If video ended, restart it
                if source_type == "video":
                    camera.set(cv2.CAP_PROP_POS_FRAMES, 0)
                time.sleep(0.01)
                continue

            frame = cv2.resize(frame, (640, 480))

            # Motion detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if previous_frame is None:
                previous_frame = gray
                continue

            difference = cv2.absdiff(previous_frame, gray)
            _, thresh = cv2.threshold(difference, 30, 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            motion_detected = False
            motion_areas = []
            for contour in contours:
                if cv2.contourArea(contour) > 500:
                    motion_detected = True
                    motion_areas.append(contour)

            # Person detection
            results = model(frame, conf=0.5, verbose=False)
            persons = []
            for result in results:
                for box in result.boxes:
                    if int(box.cls[0]) == 0:
                        conf = float(box.conf[0])
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        persons.append({
                            'x1': x1, 'y1': y1,
                            'x2': x2, 'y2': y2,
                            'conf': conf
                        })

            # Alert logic
            alert = motion_detected and len(persons) > 0
            if alert:
                total_alerts += 1
                # Add to event log
                event_log.insert(0, {
                    'time': datetime.now().strftime('%H:%M:%S'),
                    'message': f'🚨 Alert: {len(persons)} person(s) detected!',
                    'type': 'alert'
                })
                # Keep only last 20 events
                if len(event_log) > 20:
                    event_log.pop()

                # Auto save snapshot
                snapshot_name = f"snapshots/alert_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(snapshot_name, frame)

            # Draw on frame
            if motion_detected:
                for contour in motion_areas:
                    cv2.drawContours(frame, [contour], 0, (0, 255, 255), 2)

            for person in persons:
                x1, y1, x2, y2 = person['x1'], person['y1'], person['x2'], person['y2']
                conf = person['conf']
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, f"Person {conf:.0%}", (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            if alert:
                cv2.putText(frame, "ALERT: MOVING PERSON!", (20, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                cv2.putText(frame, "Normal", (20, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            cv2.putText(frame, f"Persons: {len(persons)} | Alerts: {total_alerts}", (20, 80),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            # Get confidence
            avg_conf = sum(p['conf'] for p in persons) / len(persons) if persons else 0

            frame_buffer = frame.copy()
            detection_buffer = {
                'motion': motion_detected,
                'persons': len(persons),
                'alert': alert,
                'total_alerts': total_alerts,
                'confidence': round(avg_conf * 100, 1)
            }
            previous_frame = gray

        except Exception as e:
            print(f"Error: {e}")
            time.sleep(0.1)


def gen_frames():
    """Generate video frames for streaming"""
    while True:
        if frame_buffer is None or not is_running:
            time.sleep(0.1)
            continue
        try:
            ret, buffer = cv2.imencode('.jpg', frame_buffer)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        except:
            time.sleep(0.1)


# ============ HTML PAGE ============
HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AI Surveillance System</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        body {
            font-family: 'Segoe UI', Arial, sans-serif;
            background: #0a0e27;
            color: white;
            min-height: 100vh;
        }

        /* ===== HEADER ===== */
        header {
            background: linear-gradient(135deg, #1a1f3a, #2d1b69);
            padding: 20px 30px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 2px solid #667eea;
            box-shadow: 0 4px 20px rgba(102, 126, 234, 0.3);
        }

        header h1 {
            font-size: 24px;
            color: #667eea;
            display: flex;
            align-items: center;
            gap: 10px;
        }

        .header-time {
            font-size: 14px;
            color: #aaa;
        }

        /* ===== HOME SCREEN ===== */
        #home-screen {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            min-height: 80vh;
            padding: 40px;
        }

        #home-screen h2 {
            font-size: 32px;
            margin-bottom: 10px;
            color: white;
        }

        #home-screen p {
            color: #aaa;
            margin-bottom: 50px;
            font-size: 16px;
        }

        .source-buttons {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 20px;
            max-width: 800px;
            width: 100%;
        }

        .source-btn {
            background: #1a1f3a;
            border: 2px solid #667eea;
            border-radius: 15px;
            padding: 40px 20px;
            text-align: center;
            cursor: pointer;
            transition: all 0.3s;
        }

        .source-btn:hover {
            background: #667eea;
            transform: translateY(-5px);
            box-shadow: 0 10px 30px rgba(102, 126, 234, 0.4);
        }

        .source-btn .icon {
            font-size: 50px;
            margin-bottom: 15px;
        }

        .source-btn h3 {
            font-size: 18px;
            margin-bottom: 8px;
        }

        .source-btn p {
            font-size: 12px;
            color: #aaa;
            margin: 0;
        }

        .source-btn:hover p {
            color: white;
        }

        /* IP Camera Input */
        #ip-input-section {
            display: none;
            margin-top: 30px;
            text-align: center;
        }

        #ip-input-section input {
            padding: 12px 20px;
            border-radius: 8px;
            border: 2px solid #667eea;
            background: #1a1f3a;
            color: white;
            font-size: 14px;
            width: 350px;
            margin-right: 10px;
        }

        #ip-input-section button {
            padding: 12px 25px;
            border-radius: 8px;
            border: none;
            background: #667eea;
            color: white;
            font-size: 14px;
            cursor: pointer;
        }

        /* ===== DASHBOARD SCREEN ===== */
        #dashboard-screen {
            display: none;
            padding: 20px;
        }

        .dashboard-grid {
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 20px;
            max-width: 1400px;
            margin: 0 auto;
        }

        .card {
            background: #1a1f3a;
            border-radius: 12px;
            padding: 20px;
            border: 1px solid #2d3561;
        }

        .card h2 {
            color: #667eea;
            margin-bottom: 15px;
            font-size: 16px;
            border-bottom: 1px solid #2d3561;
            padding-bottom: 10px;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        /* Video */
        #video-feed {
            width: 100%;
            border-radius: 8px;
            border: 2px solid #2d3561;
        }

        /* Buttons below video */
        .video-buttons {
            display: flex;
            gap: 10px;
            margin-top: 15px;
        }

        .btn {
            padding: 10px 20px;
            border-radius: 8px;
            border: none;
            font-size: 14px;
            cursor: pointer;
            flex: 1;
            transition: all 0.2s;
        }

        .btn-snapshot {
            background: #27ae60;
            color: white;
        }

        .btn-snapshot:hover { background: #2ecc71; }

        .btn-stop {
            background: #e74c3c;
            color: white;
        }

        .btn-stop:hover { background: #c0392b; }

        /* Status boxes */
        .status-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            margin-bottom: 15px;
        }

        .status-box {
            background: #0a0e27;
            padding: 15px;
            border-radius: 8px;
            text-align: center;
            border-left: 4px solid #667eea;
        }

        .status-box.green { border-left-color: #27ae60; background: rgba(39,174,96,0.1); }
        .status-box.red { border-left-color: #e74c3c; background: rgba(231,76,60,0.1); }
        .status-box.yellow { border-left-color: #f39c12; background: rgba(243,156,18,0.1); }

        .status-label {
            font-size: 11px;
            color: #aaa;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 8px;
        }

        .status-value {
            font-size: 28px;
            font-weight: bold;
        }

        /* Event log */
        .event-log {
            max-height: 250px;
            overflow-y: auto;
        }

        .event-item {
            background: #0a0e27;
            padding: 10px;
            margin-bottom: 8px;
            border-radius: 6px;
            border-left: 3px solid #f39c12;
            font-size: 12px;
        }

        .event-time {
            color: #f39c12;
            font-weight: bold;
            margin-bottom: 3px;
        }

        /* Source badge */
        .source-badge {
            background: #667eea;
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 12px;
            margin-left: auto;
        }

        /* Alert animation */
        @keyframes alertPulse {
            0%, 100% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.7; transform: scale(1.05); }
        }

        .pulsing { animation: alertPulse 0.8s infinite; }

        /* Snapshot notification */
        #snapshot-notif {
            position: fixed;
            bottom: 30px;
            right: 30px;
            background: #27ae60;
            color: white;
            padding: 15px 25px;
            border-radius: 10px;
            font-size: 14px;
            display: none;
            z-index: 999;
            box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        }

        /* Scrollbar */
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: #0a0e27; }
        ::-webkit-scrollbar-thumb { background: #667eea; border-radius: 3px; }
    </style>
</head>
<body>

    <!-- Header -->
    <header>
        <h1>🎥 AI Surveillance System</h1>
        <div class="header-time" id="header-time"></div>
    </header>

    <!-- ===== HOME SCREEN ===== -->
    <div id="home-screen">
        <h2>Welcome! 👋</h2>
        <p>Choose your video source to start detection</p>

        <div class="source-buttons">
            <!-- Webcam Button -->
            <div class="source-btn" onclick="startWebcam()">
                <div class="icon">📷</div>
                <h3>Live Webcam</h3>
                <p>Use your laptop camera for real-time surveillance</p>
            </div>

            <!-- Video File Button -->
            <div class="source-btn" onclick="selectVideo()">
                <div class="icon">🎬</div>
                <h3>Video File</h3>
                <p>Upload and analyze a recorded MP4 video</p>
                <input type="file" id="video-file-input" accept="video/*" style="display:none" onchange="startVideo(this)">
            </div>

            <!-- IP Camera Button -->
            <div class="source-btn" onclick="showIPInput()">
                <div class="icon">📡</div>
                <h3>IP Camera</h3>
                <p>Connect to RTSP network camera stream</p>
            </div>
        </div>

        <!-- IP Camera Input -->
        <div id="ip-input-section">
            <input type="text" id="ip-url" placeholder="rtsp://username:password@192.168.1.100:554/stream">
            <button onclick="startIP()">Connect</button>
        </div>
    </div>

    <!-- ===== DASHBOARD SCREEN ===== -->
    <div id="dashboard-screen">
        <div class="dashboard-grid">

            <!-- Left: Video Feed -->
            <div>
                <div class="card">
                    <h2>
                        📹 Live Feed
                        <span class="source-badge" id="source-badge">Webcam</span>
                    </h2>
                    <img id="video-feed" src="" alt="Loading...">
                    <div class="video-buttons">
                        <button class="btn btn-snapshot" onclick="takeSnapshot()">📸 Take Snapshot</button>
                        <button class="btn btn-stop" onclick="stopDetection()">⏹ Stop & Go Back</button>
                    </div>
                </div>
            </div>

            <!-- Right: Status + Events -->
            <div>
                <!-- Status -->
                <div class="card">
                    <h2>⚡ Detection Status</h2>
                    <div class="status-grid">
                        <div class="status-box green">
                            <div class="status-label">Camera</div>
                            <div class="status-value">🟢</div>
                        </div>
                        <div class="status-box" id="box-persons">
                            <div class="status-label">Persons</div>
                            <div class="status-value" id="val-persons">0</div>
                        </div>
                        <div class="status-box" id="box-motion">
                            <div class="status-label">Motion</div>
                            <div class="status-value" id="val-motion">No</div>
                        </div>
                        <div class="status-box" id="box-confidence">
                            <div class="status-label">Confidence</div>
                            <div class="status-value" id="val-confidence">0%</div>
                        </div>
                    </div>

                    <!-- Alert Box -->
                    <div class="status-box" id="box-alert" style="border-left-color: #27ae60;">
                        <div class="status-label">Alert Status</div>
                        <div class="status-value" id="val-alert">✅ Safe</div>
                    </div>

                    <br>

                    <!-- Total Alerts -->
                    <div class="status-box yellow">
                        <div class="status-label">Total Alerts</div>
                        <div class="status-value" id="val-total">0</div>
                    </div>
                </div>

                <!-- Event Log -->
                <div class="card" style="margin-top: 15px;">
                    <h2>📋 Event Log</h2>
                    <div class="event-log" id="event-log">
                        <div class="event-item">
                            <div class="event-time">System Started</div>
                            <div>Waiting for detections...</div>
                        </div>
                    </div>
                </div>
            </div>

        </div>
    </div>

    <!-- Snapshot Notification -->
    <div id="snapshot-notif">📸 Snapshot saved!</div>

    <script>
        // Update header time
        setInterval(() => {
            document.getElementById('header-time').textContent = new Date().toLocaleString();
        }, 1000);

        // ===== SOURCE SELECTION =====

        function startWebcam() {
            fetch('/start', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({source: '0', type: 'webcam'})
            }).then(r => r.json()).then(data => {
                if (data.success) {
                    showDashboard('📷 Live Webcam');
                }
            });
        }

        function selectVideo() {
            document.getElementById('video-file-input').click();
        }

        function startVideo(input) {
            const filename = input.files[0].name;
            fetch('/start', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({source: filename, type: 'video'})
            }).then(r => r.json()).then(data => {
                if (data.success) {
                    showDashboard('🎬 ' + filename);
                } else {
                    alert('Error: ' + data.error);
                }
            });
        }

        function showIPInput() {
            const section = document.getElementById('ip-input-section');
            section.style.display = section.style.display === 'none' ? 'block' : 'none';
        }

        function startIP() {
            const url = document.getElementById('ip-url').value;
            if (!url) { alert('Please enter RTSP URL!'); return; }
            fetch('/start', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({source: url, type: 'ip'})
            }).then(r => r.json()).then(data => {
                if (data.success) {
                    showDashboard('📡 IP Camera');
                } else {
                    alert('Error connecting: ' + data.error);
                }
            });
        }

        function showDashboard(sourceLabel) {
            document.getElementById('home-screen').style.display = 'none';
            document.getElementById('dashboard-screen').style.display = 'block';
            document.getElementById('source-badge').textContent = sourceLabel;
            document.getElementById('video-feed').src = '/video_feed?' + Date.now();
            startStatusUpdates();
        }

        // ===== STOP DETECTION =====
        function stopDetection() {
            fetch('/stop', {method: 'POST'}).then(() => {
                document.getElementById('dashboard-screen').style.display = 'none';
                document.getElementById('home-screen').style.display = 'flex';
                document.getElementById('video-feed').src = '';
            });
        }

        // ===== SNAPSHOT =====
        function takeSnapshot() {
            fetch('/snapshot', {method: 'POST'})
                .then(r => r.json())
                .then(data => {
                    const notif = document.getElementById('snapshot-notif');
                    notif.textContent = '📸 Snapshot saved: ' + data.filename;
                    notif.style.display = 'block';
                    setTimeout(() => { notif.style.display = 'none'; }, 3000);
                });
        }

        // ===== STATUS UPDATES =====
        let statusInterval = null;
        let lastAlert = false;

        function startStatusUpdates() {
            if (statusInterval) clearInterval(statusInterval);
            statusInterval = setInterval(updateStatus, 500);
        }

        function updateStatus() {
            fetch('/api/status')
                .then(r => r.json())
                .then(data => {
                    // Persons
                    document.getElementById('val-persons').textContent = data.persons;
                    const personsBox = document.getElementById('box-persons');
                    personsBox.className = 'status-box ' + (data.persons > 0 ? 'red' : 'green');

                    // Motion
                    document.getElementById('val-motion').textContent = data.motion ? 'Yes' : 'No';
                    const motionBox = document.getElementById('box-motion');
                    motionBox.className = 'status-box ' + (data.motion ? 'yellow' : 'green');

                    // Confidence
                    document.getElementById('val-confidence').textContent = data.confidence + '%';

                    // Alert
                    const alertBox = document.getElementById('box-alert');
                    const alertVal = document.getElementById('val-alert');
                    if (data.alert) {
                        alertBox.style.borderLeftColor = '#e74c3c';
                        alertBox.style.background = 'rgba(231,76,60,0.2)';
                        alertVal.textContent = '🚨 ALERT!';
                        alertBox.classList.add('pulsing');
                    } else {
                        alertBox.style.borderLeftColor = '#27ae60';
                        alertBox.style.background = 'rgba(39,174,96,0.1)';
                        alertVal.textContent = '✅ Safe';
                        alertBox.classList.remove('pulsing');
                    }

                    // Total alerts
                    document.getElementById('val-total').textContent = data.total_alerts;

                    // Event log
                    if (data.events && data.events.length > 0) {
                        const log = document.getElementById('event-log');
                        log.innerHTML = data.events.map(e => `
                            <div class="event-item">
                                <div class="event-time">${e.time}</div>
                                <div>${e.message}</div>
                            </div>
                        `).join('');
                    }

                    lastAlert = data.alert;
                });
        }
    </script>
</body>
</html>
"""


@app.route('/')
def index():
    return HTML_PAGE


@app.route('/start', methods=['POST'])
def start():
    """Start detection with chosen source"""
    global camera, is_running, source_type, frame_buffer, detection_buffer, previous_frame, total_alerts, event_log

    data = request.json
    source = data.get('source')
    source_type = data.get('type')

    # Stop existing camera
    if camera:
        is_running = False
        time.sleep(0.5)
        camera.release()

    # Reset everything
    frame_buffer = None
    detection_buffer = None
    previous_frame = None
    total_alerts = 0
    event_log = []

    # Convert source
    if source == '0':
        source = 0

    if not init_source(source):
        return jsonify({'success': False, 'error': 'Could not open source!'})

    is_running = True

    thread = threading.Thread(target=process_frames, daemon=True)
    thread.start()

    return jsonify({'success': True})


@app.route('/stop', methods=['POST'])
def stop():
    """Stop detection"""
    global is_running, camera
    is_running = False
    time.sleep(0.3)
    if camera:
        camera.release()
        camera = None
    return jsonify({'success': True})


@app.route('/snapshot', methods=['POST'])
def snapshot():
    """Take manual snapshot"""
    if frame_buffer is None:
        return jsonify({'success': False, 'error': 'No frame available'})

    filename = f"snapshots/snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    cv2.imwrite(filename, frame_buffer)
    return jsonify({'success': True, 'filename': filename})


@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/status')
def api_status():
    if detection_buffer is None:
        return jsonify({
            'motion': False, 'persons': 0,
            'alert': False, 'total_alerts': 0,
            'confidence': 0, 'events': []
        })
    return jsonify({**detection_buffer, 'events': event_log})


if __name__ == '__main__':
    print("\n" + "="*50)
    print("AI SURVEILLANCE SYSTEM - WEB DASHBOARD")
    print("="*50)
    print("\n[+] Open browser: http://localhost:5000")
    print("[+] Press Ctrl+C to stop\n")

    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)