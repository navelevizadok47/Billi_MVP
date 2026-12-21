import cv2
import scipy
from scipy.spatial.distance import euclidean
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg


img = cv2.imread(r"imaegs\ball_cross.jpg")
a_iphone_from_paper_cali = 1046 #need to calibrate the camera first to find a !!!


def detects_center_balls(image):  #parametrs of hough circles can change to detect the balls better
    arr = np.asarray(image)
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) 

    imgBlur = cv2.fastNlMeansDenoising(gray, h=10)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    morph = cv2.morphologyEx(imgBlur, cv2.MORPH_CLOSE, kernel, iterations=5)

    plt.imshow(morph)
    plt.show() 

    circles = cv2.HoughCircles(morph, cv2.HOUGH_GRADIENT, dp=0.8, minDist=70,
                               param1=60, param2=40, minRadius=50, maxRadius=500)

    centers = []
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        for (x, y, r) in circles:
            centers.append((x, y))

            cv2.circle(image, (x, y), r, (0, 255, 0), 4)
            cv2.rectangle(image, (x - 5, y - 5), (x + 5, y + 5), (0, 128, 255), -1)

    return centers


def calibration_general():
    # yh = 1280/2 - ??       the horizontal line in the image
    # x1 = ?? - 960/2
    # y1 = 1280/2 - ??
    # x2 = ?? - 960/2
    # y2 = 1280/2 - ??
    # y = 2.5 (the radius of the ball)
    # a = a from the calibration (Z*L/W)
    # theta = the angle of the camera from the perpendicular to the ground
    # h = the hight of the camera from the ground 

    z_close = (a*(y-h)*math.cos(theta) - y1*(h-y)*math.sin(theta))/(y1*math.cos(theta) - a*math.sin(theta))
    x_close = (x1 *((h-y)*math.sin(theta) + math.cos(theta)*z_close))/a


    z_far = (a*(y-h)*math.cos(theta) - y2*(h-y)*math.sin(theta))/(y2*math.cos(theta) - a*math.sin(theta))
    x_far = (x2 *((h-y)*math.sin(theta) + math.cos(theta)*z_far))/a

    print("x_close:", x_close, "z_close:", z_close)
    print("x_far:", x_far, "z_far:", z_far)

    print("Distance between close and far points:", euclidean((x_close, z_close), (x_far, z_far)))

centers = detects_center_balls(img)
# plt.plot(centers[0][0], centers[0][1], marker='o', color="red", markersize=2)
# plt.plot(centers[1][0], centers[1][1], marker='o', color="red", markersize=2)
plt.imshow(img)
plt.show()
