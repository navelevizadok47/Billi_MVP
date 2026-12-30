import math 
import cv2
import matplotlib.pyplot as plt
import numpy as np

TABLE_WIDTH = 280  # (cm)
TABLE_HEIGHT = 150  # (cm)
SCREEN_WIDTH = TABLE_WIDTH * 4
SCREEN_HEIGHT = TABLE_HEIGHT * 4


image = cv2.imread("imaegs\\pool tags.jpg")

def find_corners(image):

    if image is None:
        raise ValueError("Image not loaded. Please check the image path.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


    aruco_dict = cv2.aruco.getPredefinedDictionary(
        cv2.aruco.DICT_6X6_250
    )
    parameters = cv2.aruco.DetectorParameters()

    detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

    corners, ids, rejected = detector.detectMarkers(gray)
    corners_table = []
    for i in range(len(corners)):
        corners_table.append((int(corners[i][0][0][0]),int(corners[i][0][0][1])))

    return corners_table

def crop_image(image, corners):
    image_arr = np.array(image)

    # Crop image    
    image = image_arr[corners[0][0]:corners[1][0],corners[0][1]:corners[3][1]]

    # Convert array to image
    # image1 = Image.fromarray(image_arr)
 
    return image

def four_point_perspective_transformation(src_img, corners):
    pts1 = np.float32([corners[2],corners[3],corners[1],corners[0]])
    pts2 = np.float32([[0, 0], [SCREEN_WIDTH, 0], [0, SCREEN_HEIGHT], [SCREEN_WIDTH, SCREEN_HEIGHT]])

    M = cv2.getPerspectiveTransform(pts1, pts2)

    dst = cv2.warpPerspective(src_img, M, (SCREEN_WIDTH, SCREEN_HEIGHT))
    return dst


corners = find_corners(image)
im = four_point_perspective_transformation(image, corners)

plt.imshow(im)
plt.axis("off")
plt.show()

