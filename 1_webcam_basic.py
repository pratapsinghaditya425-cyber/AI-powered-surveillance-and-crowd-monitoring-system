# Program 1: Just show webcam
import cv2

# Open webcam (0 = default camera)
camera = cv2.VideoCapture(0)

print("Camera opened! Press 'Q' to quit.")

# Loop forever
while True:
    # Read one frame from camera
    success, frame = camera.read()
    
    if not success:
        print("Failed to read frame")
        break
    
    # Show the frame in a window called "Webcam"
    cv2.imshow("Webcam", frame)
    
    # Wait 1 millisecond for a key press
    # If user presses 'q', break the loop
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        print("Closing...")
        break

# Clean up
camera.release()
cv2.destroyAllWindows()
print("Done!")