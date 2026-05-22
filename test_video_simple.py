import cv2

video_path = "12120270_3840_2160_25fps.mp4"

print(f"Trying to open: {video_path}")

camera = cv2.VideoCapture(video_path)

if camera.isOpened():
    print("✓ Video opened successfully!")
    print(f"FPS: {camera.get(cv2.CAP_PROP_FPS)}")
    print(f"Total frames: {int(camera.get(cv2.CAP_PROP_FRAME_COUNT))}")
    camera.release()
else:
    print("✗ Video failed to open!")
    print("The file might be corrupted or in wrong format")
    