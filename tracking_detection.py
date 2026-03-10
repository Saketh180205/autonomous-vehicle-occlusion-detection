import cv2
import time
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# Load trained YOLO model
model = YOLO("runs/detect/train2/weights/best.pt")

# Initialize DeepSORT tracker
tracker = DeepSort(max_age=30)

# FPS variables
prev_time = 0

print("Choose detection mode:")
print("1 - Webcam")
print("2 - Video file")

mode = input("Enter choice (1 or 2): ")

# Select input source
if mode == "1":
    cap = cv2.VideoCapture(0)

elif mode == "2":
    video_path = input("Enter video path: ")
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Error opening video.")
        exit()

else:
    print("Invalid choice")
    exit()

# Main loop
while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        print("Video finished.")
        break

    # YOLO detection
    results = model(frame)[0]

    detections = []

    for box in results.boxes.data.tolist():

        x1, y1, x2, y2, score, class_id = box

        w = x2 - x1
        h = y2 - y1

        detections.append(([x1, y1, w, h], score, int(class_id)))

    # Update tracker
    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:

        if not track.is_confirmed():
            continue

        track_id = track.track_id
        bbox = track.to_ltrb()

        x1, y1, x2, y2 = map(int, bbox)

        class_name = "object"

        label = f"{class_name} #{track_id}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

        cv2.putText(frame,
                    label,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0,255,0),
                    2)

    # FPS calculation
    current_time = time.time()

    if prev_time != 0:
        fps = 1 / (current_time - prev_time)
    else:
        fps = 0

    prev_time = current_time

    cv2.putText(frame,
                f"FPS: {int(fps)}",
                (20,40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2)

    # Display frame
    cv2.imshow("Autonomous Vehicle Tracking", frame)

    # Exit with ESC
    if cv2.waitKey(1) & 0xFF == 27:
        print("User exited.")
        break

    # Exit if window closed
    if cv2.getWindowProperty("Autonomous Vehicle Tracking", cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()

print("Tracking session finished.")