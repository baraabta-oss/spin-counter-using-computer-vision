import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("yolov8n-pose.pt")

input_path = r"figure_skating_tracker\input_videos\skater.mp4"
output_path = "output_videos/skater_output.mp4"

cap = cv2.VideoCapture(input_path)
if not cap.isOpened():
    raise FileNotFoundError(f"❌ Could not open input video. Check path: {input_path}")

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(
    output_path,
    fourcc,
    cap.get(cv2.CAP_PROP_FPS),
    (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
)


# Spin tracking variables
prev_angle = None
cumulative_rotation = 0.0
spin_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)

    if len(results[0].keypoints) > 0:
        # Extract keypoints (hips are indices 11 and 12 in COCO format)
        keypoints = results[0].keypoints.xy[0].cpu().numpy()
        if keypoints.shape[0] > 12:
            left_hip = keypoints[11]
            right_hip = keypoints[12]

            # Compute angle of hip line
            dx = right_hip[0] - left_hip[0]
            dy = right_hip[1] - left_hip[1]
            angle = np.degrees(np.arctan2(dy, dx))

            if prev_angle is not None:
                # Smallest signed difference between angles
                delta = (angle - prev_angle + 180) % 360 - 180
                cumulative_rotation += delta

                # Count spins when cumulative passes 360
                while cumulative_rotation >= 360:
                    spin_count += 1
                    cumulative_rotation -= 360
                while cumulative_rotation <= -360:
                    spin_count += 1
                    cumulative_rotation += 360

            prev_angle = angle

        # Draw skeleton + overlay spin counter
        annotated_frame = results[0].plot()

        # Add spin count text (big and clear)
        cv2.putText(
            annotated_frame,
            f"Counting Spins: {spin_count}",
            (30, 60),  # position (x,y)
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,        # font scale
            (0, 255, 0),# green text
            3,          # thickness
            cv2.LINE_AA
        )
    else:
        annotated_frame = frame

    out.write(annotated_frame)

cap.release()
out.release()
print(f"Output video saved to {output_path}")
