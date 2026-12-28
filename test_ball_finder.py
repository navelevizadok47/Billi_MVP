import cv2
import scipy
from scipy.spatial.distance import euclidean
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import copy
import copy
from scipy import signal
from PIL import Image




TABLE_WIDTH = 255  # (cm)
TABLE_HEIGHT = 129  # (cm)
SCREEN_WIDTH = TABLE_WIDTH * 4
SCREEN_HEIGHT = TABLE_HEIGHT * 4


def remove_no_green_pixels(img):
    mask = (img[:, :, 1] > 150) & (img[:, :, 0] > 60) & (img[:, :, 2] > 80) & (img[:, :, 2] < 150)
    out = np.zeros(img.shape[0:3], dtype=int)
    out[mask] = 255
    
    return out

def preProcessing(imgGray):
    """ A function used to pre-process gray images to make it suitable to work with.

        Parameters: gray img (matrix): matrix image
        Returns: imgThres(matrix): Processed matrix image
    """
    img_uint8 = imgGray.astype(np.uint8)
    imgGray = cv2.cvtColor(img_uint8, cv2.COLOR_BGR2GRAY)
    # 2 - Denoise image
    imgBlur = cv2.fastNlMeansDenoising(imgGray, h=50)
    imgBlur2 = cv2.GaussianBlur(imgGray,(5,5),1)  # another way of denoising

    # 3 - Removing unnecessary details such as writing
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (50, 50))
    morph = cv2.morphologyEx(imgBlur2, cv2.MORPH_CLOSE, kernel, iterations=3)

    # 4 - Edge detection using canny
    imgCanny = cv2.Canny(morph, 75, 200)
    # imgCanny2 = cv2.Canny(imgBlur,75,200) # without morph

    # 5- Extra preprocessing Dilation and Erosion( Mostly we don't needs them )
    kernel = np.ones((5, 5))
    imgDial = cv2.dilate(imgCanny, kernel, iterations=1)
    imgThres = cv2.erode(imgDial, kernel, iterations=1)
    return imgThres

def cornerDetector(img):
    """ A function used to highlight all the contours in the image and
        find the corners of the biggest one.

        Parameters: img (matrix): matrix image
        Returns: corners(Array): return the biggest contours corner pixel points
    """
    # biggest contours corner points saved in an array
    corners = np.array([])
    # initalize the max area
    maxArea = 0
    # calling method find contours to find all contours in the image
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    # loop through each contour in the image
    for cnt in contours:
        # svae its area size
        area = cv2.contourArea(cnt)
        # if area smaller than 6k ignore it
        if area > 6000:
            # if we want to see all contours uncomment this
            # cv2.drawContours(imgCopy, cnt, -1, (0, 0, 255), 2)
            # Calculate the contour curves length we need it for approximation points (the bigger the accurate)
            epsilon = 0.05 * cv2.arcLength(cnt, True)
            # An approximation of the edges points ( corner points)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            # if this contour has bigger area and it has 4 points edges ( meaning it is a square such as paper)
            if area > maxArea and len(approx) == 4:
                corners = approx
                maxArea = area
    return corners

def sortCorners(corners):
    """ A function used to reorder the corners point to
        match the exact order required for the wrapper function.

        Parameters: corners (array): corners of the paper
        Returns: sortedCorners(array): returns sortedd array of corners pixel points
    """
    # Just reshaping before manuplations
    corners = corners.reshape((4, 2))
    # create empty new corners
    sortedCorners = np.zeros((4, 1, 2), np.int32)
    # sum each corner width + height => smallest is at the top left[0,0]
    # biggest will be bottom right [width, height]
    # we want to make the corner like this order [[0, 0], [width, 0], [0, height], [width, height]]
    add = corners.sum(1)
    # smallest
    sortedCorners[0] = corners[np.argmin(add)]
    # biggest
    sortedCorners[3] = corners[np.argmax(add)]
    # The difference between width - height for the remaining points:
    #  if the result (height - width) is negative(minimum) => will be at [width, 0]
    #  if the result (height - width) is positive(maximum) => will be at [0, height]
    diff = np.diff(corners, axis=1)
    sortedCorners[1] = corners[np.argmin(diff)]
    sortedCorners[2] = corners[np.argmax(diff)]

    return sortedCorners

def warper(img, corners, width, height):
    """ A function used to transform the document into fully flat in x and y directions.

        Parameter: img (matrix): matrix image
        Parameter: corners (array): corners of the paper

        Returns: corners(array): fully flat in x and y image
    """
    # Calling sort corner to satisfy wrapper function
    corners = sortCorners(corners)
    # set the points
    points1 = np.float32(corners)
    points2 = np.float32([[0, 0], [width, 0], [0, height], [width, height]])
    # Wrapper transform computer transform matrix
    matrix = cv2.getPerspectiveTransform(points1, points2)
    # result
    result = cv2.warpPerspective(img, matrix, (width, height))
    return result

#->
def binary_kernel(img):
    '''
    gets a gray scaled image
    finds areas with white
    returns gray scaled image (with binary values 0 or 255)
    '''

    PIXEL_AMOUNT_THRESHOLD = 5

    K_SIZE = 15

    kernel = np.ones((K_SIZE, K_SIZE, K_SIZE))

    sum_mat = signal.convolve(img, kernel, mode="same")
    #sum_mat = signal.convolve2d(img, kernel, mode="same")
    #sum_mat = (K_SIZE**2) * cv2.blur(img, K_SIZE) 

    mask = sum_mat[:, :] >=  PIXEL_AMOUNT_THRESHOLD * 255

    img[mask] = 255
    return img

def format_corners(corners):
    output = []
    for i in range(corners.shape[0]):
        output.append([int(corners[i, 0, 0]), int(corners[i, 0, 1])])
    return [output[1]] + [output[2]] + [output[0]] + [output[3]]

def crop_image(image, corners):
    image_arr = np.array(image)

    # Crop image    
    image = image_arr[corners[0][1]:corners[2][1],corners[0][0]:corners[1][0]]

    plt.imshow(image)
    plt.show() 
    # Convert array to image
    # image1 = Image.fromarray(image_arr)
 
    return image

def sort_corners(corners):
    corners_sorted = [(0,0) for i in range (0,4)]

    for corner in corners:
        if corner[0] < 960/2 and corner[1] < 1280/2:
            corners_sorted[0] = corner

        if corner[0] > 960/2 and corner[1] < 1280/2:
                    corners_sorted[1] = corner

        if corner[0] < 960/2 and corner[1] > 1280/2:
                    corners_sorted[2] = corner

        if corner[0] > 960/2 and corner[1] > 1280/2:
                    corners_sorted[3] = corner

    return corners_sorted

def corners_detection(img):
    # Output images size
    width = 960
    height = 1280
    # Reading input images
    new_img = remove_no_green_pixels(img)
    img = binary_kernel(new_img)
    # resizing image (for better quality)
    img = cv2.resize(img, (width, height))
    # Process image before detecting
    processedImg = preProcessing(img)

    # Get corners points
    corners = cornerDetector(processedImg)
    corners = format_corners(corners)
    for corner in corners:
        cv2.circle(image, (corner[0], corner[1]), 2, (0, 255, 0), 10)


    return sort_corners(corners)


def detects_center_balls(image):  #parametrs of hough circles can change to detect the balls better
    arr = np.asarray(image)
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) 

    imgBlur = cv2.fastNlMeansDenoising(gray, h=10)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    morph = cv2.morphologyEx(imgBlur, cv2.MORPH_CLOSE, kernel, iterations=1)

    # plt.imshow(morph)
    # plt.show() 

    circles = cv2.HoughCircles(morph, cv2.HOUGH_GRADIENT, dp=1.15, minDist=20,
                               param1=30, param2=17, minRadius=8, maxRadius=15)


    print(type(image))
    centers = []
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        for (x, y, r) in circles:
            centers.append((x, y, r))

            cv2.circle(image, (x, y), r, (0, 255, 0), 3)
            cv2.rectangle(image, (x - 1, y - 1), (x + 1, y + 1), (0, 128, 255), -1)

    plt.imshow(image)
    plt.show() 

    return centers



image = cv2.imread("imaegs\\poc_table2.jpg")

corners = corners_detection(copy.deepcopy(image))

cropped_img = crop_image(image, corners)
centers = detects_center_balls(cropped_img)

