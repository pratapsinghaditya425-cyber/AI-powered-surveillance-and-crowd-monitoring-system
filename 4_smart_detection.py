# Program 4: Smart Detection (Motion + Person Detection Combined)
import cv2
from ultralytics import YOLO
import numpy as np

# Load YOLOv8 model
print("Loading YOLOv8 model...")
model = YOLO('yolov8n.pt')
print("Model loaded!")

# Open webcam
camera = cv2.VideoCapture(0)

print("Smart Detection Started! Press 'Q' to quit.")

# Store previous frame for motion detection
previous_frame = None

while True:
    success, frame = camera.read()
    
    if not success:
        break
    
    frame = cv2.resize(frame, (640, 480))
    
    # ===== STEP 1: MOTION DETECTION =====
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    if previous_frame is None:
        previous_frame = gray
        continue
    
    # Find difference between frames
    difference = cv2.absdiff(previous_frame, gray)
    _, thresh = cv2.threshold(difference, 30, 255, cv2.THRESH_BINARY)
    
    # Find contours (moving objects)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Check if significant motion exists
    motion_detected = False
    motion_areas = []
    
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 500:  # Threshold for motion
            motion_detected = True
            motion_areas.append(contour)
    
    # ===== STEP 2: PERSON DETECTION =====
    results = model(frame, conf=0.5, verbose=False)
    
    persons = []
    for result in results:
        for box in result.boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            
            if class_id == 0:  # Person detected
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                persons.append({
                    'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                    'conf': confidence
                })
    
    # ===== STEP 3: SMART ALERT LOGIC =====
    # Only alert if BOTH motion AND person detected
    alert = motion_detected and len(persons) > 0
    
    # ===== STEP 4: DRAW ON FRAME =====
    
    # Draw motion areas in YELLOW (if motion exists)
    if motion_detected:
        for contour in motion_areas:
            cv2.drawContours(frame, [contour], 0, (0, 255, 255), 2)
    
    # Draw persons in GREEN (if persons detected)
    for person in persons:
        x1, y1, x2, y2 = person['x1'], person['y1'], person['x2'], person['y2']
        conf = person['conf']
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"Person {conf:.2f}", (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # ===== STEP 5: DISPLAY STATUS =====
    
    # Status bar at top
    if alert:
        status = "🚨 ALERT: MOVING PERSON DETECTED!"
        color = (0, 0, 255)  # Red
    else:
        status = "Normal"
        color = (0, 255, 0)  # Green
    
    cv2.putText(frame, status, (20, 40), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    
    # Info at top
    info = f"Motion: {motion_detected} | Persons: {len(persons)}"
    cv2.putText(frame, info, (20, 80), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    
    # Show frame
    cv2.imshow("Smart Detection", frame)
    
    # Update previous frame
    previous_frame = gray
    
    # Press 'q' to quit
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
print("Done!")