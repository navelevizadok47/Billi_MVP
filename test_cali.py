import cv2
import matplotlib.pyplot as plt
import math
from scipy.spatial.distance import euclidean
import numpy as np


def calibration_general(image):
    p1 = (604,315)
    p2 = (685,311)

    y_h = 960/2 - 105      
    x1 = p1[0] - 1280/2
    y1 = 960/2 - p1[1]
    x2 = p2[0] - 1280/2
    y2 = 960/2 - p2[1]
    y = 3 
    A = 1300
    THETA = math.atan(y_h/A) - 0.04
    H = 8.0

    plt.plot(p1[0], p1[1], marker='1', color="red")
    plt.plot(p2[0], p2[1], marker='1', color="red")
    

    z_close = (A*(y-H)*math.cos(THETA) - y1*(H-y)*math.sin(THETA))/(y1*math.cos(THETA) - A*math.sin(THETA))
    x_close = (x1 *((H-y)*math.sin(THETA) + math.cos(THETA)*z_close))/A


    z_far = (A*(y-H)*math.cos(THETA) - y2*(H-y)*math.sin(THETA))/(y2*math.cos(THETA) - A*math.sin(THETA))
    x_far = (x2 *((H-y)*math.sin(THETA) + math.cos(THETA)*z_far))/A

    print("x_close:", x_close, "z_close:", z_close)
    print("x_far:", x_far, "z_far:", z_far)

    print("Distance between close and far points:", euclidean((x_close, z_close), (x_far, z_far)))

    plt.imshow(image)
    plt.show() 
    
    return 


image = cv2.imread("imaegs\\white 4' brown 30.jpg")
calibration_general(image)
# plt.imshow(image)
# plt.show() 