import cv2
from ultralytics import YOLO

# 1. Load the Pose Model (n-pose is fast, s-pose is more accurate)
# This model is specifically trained to find the "nodes" on your body
model = YOLO('yolov8n.pt')

# 2. Setup Camera
cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # 3. Run Detection
    # .predict() is used here to get the results
    results = model(frame, stream=True, conf=0.5)

    for r in results:
        # 4. Use the built-in plotter to draw the skeleton (nodes) and boxes
        # This will automatically draw lines between your shoulders, elbows, etc.
        annotated_frame = r.plot()

        # 5. Check for Keypoints (Nodes)
        if r.keypoints is not None:
            # You can access specific nodes here if needed
            # e.g., Nose is index 0, Shoulders are 5 and 6
            pass

    # 6. Display the result
    cv2.imshow("YOLOv8 Body Nodes", annotated_frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()