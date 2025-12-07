import cv2

frameWidth = 640
frameHeight = 480

cap = cv2.VideoCapture("Resources/test_video.mp4")   # ✔️ correct path

while True:
    success, img = cap.read()

    if not success:
        print("⚠️ Cannot read video. Check file path.")
        break

    img = cv2.resize(img, (frameWidth, frameHeight))
    cv2.imshow("Result", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
