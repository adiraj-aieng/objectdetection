import cv2
import mediapipe as mp
import time
import numpy as np
import handtracking as htm
import math
#volume control module
from ctypes import cast , POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities ,IAudioEndpointVolume

#volume controller


device = AudioUtilities.GetSpeakers()
volume = device.EndpointVolume

# print(f"- Muted: {bool(volume.GetMute())}")
# print(f"- Volume level: {volume.GetMasterVolumeLevel()} dB")
volRange = volume.GetVolumeRange()

minVol = volRange[0]
maxVol = volRange[1]

# parameters
wCam, hCam = 648, 480

# camera settings
cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)
pTime = 0

detector = htm.handDetector(detectionCon=0.75)

while True:
    success, img = cap.read()
    img = detector.findHands(img)
    lmList = detector.findPosition(img, draw=False)

    if len(lmList) != 0:
        # print(lmList[4], lmList[8])

        x1, y1 = lmList[4][1], lmList[4][2]
        x2, y2 = lmList[8][1], lmList[8][2]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.circle(img, (x1, y1), 15, (0, 0, 255), cv2.FILLED)
        cv2.circle(img, (x2, y2), 15, (0, 0, 255), cv2.FILLED)
        cv2.line(img, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.circle(img, (cx , cy), 15, (0, 0, 255), cv2.FILLED )

        length = math.hypot(x2-x1,y2-y1)
        # print(length)

        #Hand range 50 - 300
        #vol range -65 -  0

        vol = np.interp(length,[50,250],[-65,maxVol])
        volume.SetMasterVolumeLevel(vol, None)


        if length<=50:
            cv2.circle(img, (cx, cy), 15, (255, 0, 0), cv2.FILLED)

    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime

    # cv2.putText(img, "FPS:{}".format(fps), (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow('img', img)
    cv2.waitKey(1)