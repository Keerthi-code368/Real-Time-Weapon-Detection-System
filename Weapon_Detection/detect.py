# detect.py
# This script performs real-time person and general object detection using a local YOLOv8 model.
# The code is designed to work offline, without any API calls.

import cv2
import datetime
import os
import winsound
from ultralytics import YOLO

# =========================================================================
# User Configuration:
# No changes needed here. The model will download automatically.
# =========================================================================
MODEL_PATH = "yolov8n.pt"
LOG_FILE = "alerts.log"
CONFIDENCE_THRESHOLD = 0.5
DANGEROUS_OBJECTS = ["knife", "scissors", "gun"] # Add more objects to this list if needed

def play_alarm():
    """
    Plays an alarm sound using the built-in winsound module for Windows.
    No extra installation needed.
    """
    try:
        # Play a system sound
        winsound.Beep(1000, 500) # Frequency in Hz, Duration in ms
        print("ALARM! ALARM! ALARM!")
    except Exception as e:
        print(f"Could not play alarm sound: {e}")
        # Fallback to a console beep if sound fails
        print("\a")

def run_detection():
    """
    Initializes the webcam and performs real-time object detection using a local YOLOv8 model.
    """
    # Load the YOLOv8 model locally
    model = YOLO(MODEL_PATH)
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Check for the log file and open it
    if not os.path.exists(LOG_FILE):
        open(LOG_FILE, 'a').close()
        
    log_file = open(LOG_FILE, "a")
    
    print("Press 'q' to exit the application.")
    print("-----------------------------------")
    print(f"Logging alerts to: {os.path.abspath(LOG_FILE)}")
    print("-----------------------------------")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Perform detection on the current frame
            results = model(frame, stream=True)
            
            status_text = "✅ Safe"
            text_color = (0, 255, 0) # Green
            
            alert_triggered = False
            
            # Process the results to check for a threat first
            for r in results:
                boxes = r.boxes
                
                person_detected = any(model.names[int(box.cls[0])] == 'person' and float(box.conf[0]) > CONFIDENCE_THRESHOLD for box in boxes)
                
                dangerous_object_detected = any(model.names[int(box.cls[0])] in DANGEROUS_OBJECTS and float(box.conf[0]) > 0.6 for box in boxes)
                
                if person_detected and dangerous_object_detected:
                    alert_triggered = True
                    status_text = "⚠️ ALERT: Weapon Detected!"
                    text_color = (0, 0, 255) # Red
                    play_alarm()
                    
                    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    log_message = f"[{timestamp}] ALERT: Weapon detected near a person.\n"
                    log_file.write(log_message)

                # Now, draw the boxes based on the alert status
                for box in boxes:
                    class_name = model.names[int(box.cls[0])]
                    confidence = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    
                    # Determine box color based on class and alert status
                    box_color = (0, 255, 0) # Default to green
                    if class_name in DANGEROUS_OBJECTS:
                        box_color = (0, 0, 255) # Red for dangerous objects

                    # Set the label text
                    label = f"{class_name} {confidence:.2f}"
                    
                    # Draw a box for all detected objects above a confidence threshold
                    if confidence > CONFIDENCE_THRESHOLD:
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), box_color, 2)
                        cv2.putText(frame, label, (int(x1), int(y1) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, box_color, 2)
            
            # Display the overall status on the frame
            cv2.putText(frame, status_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, text_color, 2)
            
            # Display the frame
            cv2.imshow("Real-Time Surveillance", frame)
            
            # Exit on 'q' press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        log_file.close()

if __name__ == '__main__':
    run_detection()
