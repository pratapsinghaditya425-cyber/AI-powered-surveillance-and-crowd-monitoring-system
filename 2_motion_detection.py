# Program 2: Motion Detection
import cv2
import numpy as np

# Open webcam
camera = cv2.VideoCapture(0)

print("Motion Detection Started! Press 'Q' to quit.")

# We'll store the previous frame for comparison
previous_frame = None

# Loop forever
while True:
    # Read current frame
    success, frame = camera.read()
    
    if not success:
        break
    
    # Resize frame (smaller = faster processing)
    frame = cv2.resize(frame, (640, 480))
    
    # Convert to grayscale (black & white)
    # Why? Easier to compare, faster to process
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # If this is the first frame, just store it and continue
    if previous_frame is None:
        previous_frame = gray
        continue
    
    # MOTION DETECTION: Compare current frame with previous frame
    # This gives us the difference
    difference = cv2.absdiff(previous_frame, gray)
    
    # Apply threshold to make it black and white
    # Threshold = if difference > 30, make it white, else black
    _, thresh = cv2.threshold(difference, 30, 255, cv2.THRESH_BINARY)
    
    # Find contours (outline of moving objects)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Check if there's significant motion
    motion_detected = False
    
    for contour in contours:
        area = cv2.contourArea(contour)
        
        # If area is big enough, it's motion (not just noise)
        if area > 500:  # Threshold for minimum motion size
            motion_detected = True
            
            # Draw a red rectangle around the motion
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
    
    # Add text on screen showing status
    if motion_detected:
        status = "MOTION DETECTED!"
        color = (0, 0, 255)  # Red
    else:
        status = "No Motion"
        color = (0, 255, 0)  # Green
    
    cv2.putText(frame, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    
    # Show the frame with motion highlights
    cv2.imshow("Motion Detection", frame)
    
    # Show the difference image (optional, for learning)
    cv2.imshow("Difference", difference)
    
    # Update previous frame for next iteration
    previous_frame = gray
    
    # Press 'q' to quit
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

# Clean up
camera.release()
cv2.destroyAllWindows()
print("Done!")