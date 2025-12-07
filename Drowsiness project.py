import cv2



EYE_RATIO_THRESH = 0.23      # eye_height / eye_width threshold
EYE_CONSEC_FRAMES = 20

COUNTER = 0
ALARM_ON = False

def play_alarm():

    print("ALERT: Drowsiness detected!")
    try:
        import winsound
        winsound.Beep(1000, 700)
    except Exception:

        pass


# ---------- LOAD HAAR CASCADES ----------
cascade_path = cv2.data.haarcascades

face_cascade = cv2.CascadeClassifier(
    cascade_path + "haarcascade_frontalface_default.xml"
)
eye_cascade = cv2.CascadeClassifier(
    cascade_path + "haarcascade_eye.xml"
)

if face_cascade.empty() or eye_cascade.empty():
    raise IOError(" cascade files can not loaded ")

# ---------- OPEN WEBCAM ----------
cap = cv2.VideoCapture(0)


if not cap.isOpened():
    raise IOError("Cannot open camera.")

print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Cannot read frame, exiting loop.")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ---- FACE DETECTION ----
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )
    drowsy_in_this_frame = False

    for (x, y, w, h) in faces:
        # Face rectangle
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 255), 2)

        roi_gray = gray[y:y + h, x:x + w]
        roi_color = frame[y:y + h, x:x + w]

        # ---- EYE DETECTION inside face ----
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 5)


        eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]

        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (0, 255, 0), 2)

            eye_ratio = eh / float(ew)

            cv2.putText(
                roi_color,
                f"{eye_ratio:.2f}",
                (ex, ey - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )

            if eye_ratio < EYE_RATIO_THRESH:
                drowsy_in_this_frame = True

    # ---- FRAME COUNTER & ALARM LOGIC ----
    if drowsy_in_this_frame:
        COUNTER += 1
    else:
        COUNTER = 0
        ALARM_ON = False

    if COUNTER >= EYE_CONSEC_FRAMES:
        cv2.putText(
            frame,
            "DROWSY!",
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 0, 255),
            3,
        )
        if not ALARM_ON:
            ALARM_ON = True
            play_alarm()
    else:
        cv2.putText(
            frame,
            "Awake",
            (30, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            2,
        )

    cv2.imshow("Drowsiness Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
