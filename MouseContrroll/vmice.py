import cv2
import numpy as np
import handtracking as htm
import time
import autopy
import pyautogui

##########################
wCam, hCam = 640, 480
frameR = 100
smoothening = 10
#########################

pTime = 0
plocX, plocY = 0, 0
clocX, clocY = 0, 0
pScrollY = 0

cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)
detector = htm.handDetector(maxHands=1)
wScr, hScr = autopy.screen.size()

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)  # Mirror for natural movement
    img = detector.findHands(img)
    lmList, bbox = detector.findPosition(img)

    if len(lmList) != 0:
        # Finger tip IDs: Thumb(4), Index(8), Middle(12)
        x1, y1 = lmList[8][1:]  # Index Tip
        x2, y2 = lmList[12][1:]  # Middle Tip
        x0, y0 = lmList[4][1:]  # Thumb Tip

        fingers = detector.fingersUp()
        cv2.rectangle(img, (frameR, frameR), (wCam - frameR, hCam - frameR), (255, 0, 255), 2)

        # 1. SCROLL MODE (Mobile Style: Thumb and Index Pinch)
        # We calculate the distance between Thumb tip (4) and Index tip (8)
        scroll_dist, img, _ = detector.findDistance(4, 8, img, draw=False)

        # If Thumb and Index are "pinched" (distance < 30)
        if scroll_dist < 30:
            # We use the midpoint of the pinch to track movement
            current_y = (y0 + y1) / 2

            if pScrollY != 0:
                deltaY = current_y - pScrollY

                if abs(deltaY) > 3:  # Small sensitivity threshold
                    # Mobile Logic:
                    # Drag hand UP (deltaY negative) -> Content moves UP (Scroll DOWN)
                    # Drag hand DOWN (deltaY positive) -> Content moves DOWN (Scroll UP)
                    pyautogui.scroll(int(-deltaY * 5))

            pScrollY = current_y
            cv2.circle(img, (int((x0 + x1) / 2), int(current_y)), 15, (0, 255, 0), cv2.FILLED)
            cv2.putText(img, "Mobile Scroll", (20, 100), cv2.FONT_HERSHEY_PLAIN, 2, (0, 255, 0), 2)

        # 2. CLICKING MODE (Index and Middle fingers up)
        # We check distance between 8 and 12, but ONLY if not pinching thumb
        elif fingers[1] == 1 and fingers[2] == 1 and scroll_dist > 40:
            pScrollY = 0  # Reset scroll tracking
            length, img, lineInfo = detector.findDistance(8, 12, img)
            if length < 35:
                cv2.circle(img, (lineInfo[4], lineInfo[5]), 15, (0, 255, 0), cv2.FILLED)
                autopy.mouse.click()

        # 3. MOVING MODE (Only Index finger up)
        elif fingers[1] == 1 and fingers[2] == 0 and scroll_dist > 40:
            pScrollY = 0  # Reset scroll tracking
            x3 = np.interp(x1, (frameR, wCam - frameR), (0, wScr))
            y3 = np.interp(y1, (frameR, hCam - frameR), (0, hScr))

            clocX = plocX + (x3 - plocX) / smoothening
            clocY = plocY + (y3 - plocY) / smoothening

            autopy.mouse.move(clocX, clocY)
            cv2.circle(img, (x1, y1), 15, (255, 0, 255), cv2.FILLED)
            plocX, plocY = clocX, clocY

        else:
            pScrollY = 0

    # Frame Rate and Display
    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime
    cv2.putText(img, f'FPS: {int(fps)}', (20, 50), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)

    cv2.imshow("Virtual Mouse", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break