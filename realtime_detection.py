import cv2
from ultralytics import YOLO

model = YOLO("runs/detect/train2/weights/best.pt")

print("Choose detection mode:")
print("1 - Webcam")
print("2 - Video file")

mode = input("Enter choice (1 or 2): ")

if mode == "1":
    cap = cv2.VideoCapture(0)

elif mode == "2":
    video_path = input("Enter video path: ")
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error: Could not open video.")
        exit()

else:
    print("Invalid choice")
    exit()


while cap.isOpened():

    ret, frame = cap.read()

    # stop if video ends
    if not ret:
        print("Video finished.")
        break

    results = model(frame)
    annotated_frame = results[0].plot()

    cv2.imshow("Autonomous Vehicle Detection", annotated_frame)

    # press ESC to exit manually
    if cv2.waitKey(1) & 0xFF == 27:
        print("User exited.")
        break

    # detect if window closed
    if cv2.getWindowProperty("Autonomous Vehicle Detection", cv2.WND_PROP_VISIBLE) < 1:
        print("Window closed.")
        break


cap.release()
cv2.destroyAllWindows()