from ultralytics import YOLO
import cv2

# Load model
model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture("v2.mp4")

# -------- COUNTING SETTINGS --------
line_x = 400          # Vertical counting line (better for your video)
count = 0

counted_ids = set()
previous_positions = {}

# -----------------------------------

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(
        frame,
        persist=True,
        conf=0.5,        # improve stability
        iou=0.5
    )

    if results[0].boxes.id is not None:

        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy()

        active_ids = set()

        for box, track_id, cls in zip(boxes, ids, classes):

            # -------- CLASS FILTER (Person Only) --------
            if int(cls) != 0:
                continue

            active_ids.add(track_id)

            x1, y1, x2, y2 = map(int, box)

            # Use center X for vertical line crossing
            cx = (x1 + x2) // 2

            # Draw bounding box
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, f"ID:{int(track_id)}",
                        (x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255,255,255), 2)

            # -------- CROSSING LOGIC (LEFT → RIGHT) --------
            if track_id in previous_positions:

                prev_cx = previous_positions[track_id]

                # Count only when object crosses line from left to right
                if prev_cx < line_x and cx >= line_x:
                    if track_id not in counted_ids:
                        count += 1
                        counted_ids.add(track_id)

            # Update previous X position
            previous_positions[track_id] = cx

        # Remove IDs that disappeared (prevents ghost counting)
        counted_ids = counted_ids.intersection(active_ids)

    # Draw vertical counting line
    cv2.line(frame, (line_x, 0), (line_x, frame.shape[0]), (0,0,255), 2)

    # Display count
    cv2.putText(frame, f"Bags: {count}", (20,50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 3)

    cv2.imshow("Bag Counter", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()