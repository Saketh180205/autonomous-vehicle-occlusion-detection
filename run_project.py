from ultralytics import YOLO

print("STEP 1: Loading YOLOv8 model")

model = YOLO("yolov8m.pt")

print("STEP 2: Training model using COCO128 dataset")

model.train(
    data="coco128.yaml",
    epochs=20,
    imgsz=640,
    batch=8,
    workers=4
)


print("STEP 3: Running detection test")

model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    save=True
)

print("Project pipeline finished successfully.")