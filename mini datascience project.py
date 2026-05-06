from ultralytics import YOLO
import cv2

# Use 'r' before the path to treat backslashes as literal characters
model = YOLO(r"C:\Users\afwan\Downloads\best.pt") 

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    annotated_frame = results[0].plot()

    # Added quotes around the window name
    cv2.imshow("Dry Wet Waste Detection", annotated_frame)

    # Added quotes around 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows() # Added to close the window properly