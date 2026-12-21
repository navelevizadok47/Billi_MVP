import cv2
import scipy
from scipy.spatial.distance import euclidean
import math
import matplotlib.pyplot as plt
import matplotlib.image as mpimg


img = cv2.imread(r"imaegs\ruler_cali.jpg")
a_iphone_from_paper_cali = 1046 #need to calibrate the camera first to find a !!!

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


]

