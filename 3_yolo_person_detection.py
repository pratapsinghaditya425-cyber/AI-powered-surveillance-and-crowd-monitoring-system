# Program 3: Person Detection with YOLOv8
import cv2
from ultralytics import YOLO

# Load the YOLOv8 model
# This downloads a pre-trained model that recognizes people, cars, etc.
print("Loading YOLOv8 model... (first time takes a minute)")
model = YOLO('yolov8n.pt')  # 'n' = nano (smallest, fastest)
print("Model loaded!")

# Open webcam
camera = cv2.VideoCapture(0)

print("Person Detection Started! Press 'Q' to quit.")

while True:
    # Read frame
    success, frame = camera.read()
    
    if not success:
        break
    
    # Resize for faster processing
    frame = cv2.resize(frame, (640, 480))
    
    # Run YOLOv8 on the frame
    # This returns detections in the frame
    results = model(frame, conf=0.5, verbose=False)
    
    # Extract detections from results
    person_count = 0
    
    for result in results:
        for box in result.boxes:
            # Get the class (what object is detected)
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            
            # Class 0 in COCO dataset = person
            if class_id == 0:
                person_count += 1
                
                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                
                # Draw green rectangle around person
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw confidence score
                text = f"Person {confidence:.2f}"
                cv2.putText(frame, text, (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Add status text
    status_text = f"Persons Detected: {person_count}"
    cv2.putText(frame, status_text, (20, 40), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Show frame
    cv2.imshow("YOLOv8 Person Detection", frame)
    
    # Press 'q' to quit
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

# Clean up
camera.release()
cv2.destroyAllWindows()
print("Done!")