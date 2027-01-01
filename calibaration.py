import cv2
import scipy
from scipy.spatial.distance import euclidean
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import copy



#def calibration_general():
    # yh = 1280/2 - ??       the horizontal line in the image
    # x1 = ?? - 960/2
    # y1 = 1280/2 - ??
    # x2 = ?? - 960/2
    # y2 = 1280/2 - ??
    # y = 2.5 (the radius of the ball)
    # a = a from the calibration (Z*L/W)
    # theta = math.atan(y_h/A)     the angle of the camera from the perpendicular to the ground
    # h = the hight of the camera from the ground 

    # z_close = (A*(y-H)*math.cos(THETA) - y1*(H-y)*math.sin(THETA))/(y1*math.cos(THETA) - A*math.sin(THETA))
    # x_close = (x1 *((H-y)*math.sin(THETA) + math.cos(THETA)*z_close))/A


    # z_far = (A*(y-H)*math.cos(THETA) - y2*(H-y)*math.sin(THETA))/(y2*math.cos(THETA) - A*math.sin(THETA))
    # x_far = (x2 *((H-y)*math.sin(THETA) + math.cos(THETA)*z_far))/A

    # print("x_close:", x_close, "z_close:", z_close)
    # print("x_far:", x_far, "z_far:", z_far)

    # print("Distance between close and far points:", euclidean((x_close, z_close), (x_far, z_far)))

def calculate_target_in_gefen_cordinates(target_g_cor: tuple, hole_g_cor: tuple):
    x_target_g = target_g_cor[0]
    y_target_g = target_g_cor[1]

    x_hole_g = hole_g_cor[0]
    y_hole_g = hole_g_cor[1]

    if x_hole_g == x_target_g:
        return (x_target_g, y_target_g + 2*Ball_Radius)
    else:
        m = (y_hole_g - y_target_g)/(x_hole_g - x_target_g)
        y0 = y_target_g - m*x_target_g
        a = m**2 + 1
        b = -2*y_target_g*m -2*m*y0 - 2*x_target_g
        c = y_target_g**2 + y0**2 + x_target_g**2 - 2*y0*y_target_g - 4*Ball_Radius**2
        delta = b**2 - 4*a*c
        x_wanted_1 = (-b + math.sqrt(delta))/(2*a)
        x_wanted_2 = (-b - math.sqrt(delta))/(2*a)
        y_wanted_1 = m*x_wanted_1 + y0
        y_wanted_2 = m*x_wanted_2 + y0
        d1 = euclidean((x_wanted_1, y_wanted_1), (x_hole_g, y_hole_g))
        d2 = euclidean((x_wanted_2, y_wanted_2), (x_hole_g, y_hole_g))

        if d1 > d2:
            return (x_wanted_1, y_wanted_1)
        else:
            return (x_wanted_2, y_wanted_2)


def matrix_and_vec_change_from_gefen_to_camera(white_gefen_cor: tuple, white_cam_cor: tuple, target_gefen_cor: tuple, target_cam_cor: tuple):
    x_w_g = white_gefen_cor[0]
    y_w_g = white_gefen_cor[1]

    x_t_g = target_gefen_cor[0]
    y_t_g = target_gefen_cor[1]

    x_w_c = white_cam_cor[0]
    y_w_c = white_cam_cor[1]

    x_t_c = target_cam_cor[0]
    y_t_c = target_cam_cor[1]

    dif_x_g = x_w_g - x_t_g
    dif_y_g = y_w_g - y_t_g
    dif_x_c = x_w_c - x_t_c
    dif_y_c = y_w_c - y_t_c

    phi = math.atan2(dif_y_g*dif_x_c - dif_x_g*dif_y_c , dif_x_g*dif_x_c + dif_y_g*dif_y_c)

    a = x_w_c - x_w_g*math.cos(phi) - y_w_g*math.sin(phi)
    b = y_w_c - y_w_g*math.cos(phi) + x_w_g*math.sin(phi)



    return np.array([[math.cos(phi), math.sin(phi)], [-math.sin(phi), math.cos(phi)]]) , np.array([a,b])
    

def detects_center_balls(image):  #parametrs of hough circles can change to detect the balls better
    im = copy.deepcopy(image)
    present =  copy.deepcopy(image)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) 

    imgBlur = cv2.fastNlMeansDenoising(gray, h=10)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    morph = cv2.morphologyEx(imgBlur, cv2.MORPH_CLOSE, kernel, iterations=1)



    circles = cv2.HoughCircles(morph, cv2.HOUGH_GRADIENT, dp= 0.8 , minDist=50,
                               param1=40, param2=40, minRadius=20, maxRadius=500)

    centers = []
    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        for (x, y, r) in circles:
            centers.append((x, y, r))

            # cv2.circle(present, (x, y), r, (0, 255, 0), 4)
            # cv2.rectangle(present, (x - 5, y - 5), (x + 5, y + 5), (0, 128, 255), -1)

    return centers


def calibrated_centers_with_good_radius(image):
    centers = detects_center_balls(image)
    calibrated_centers = []
    good_centers = []
    for center in centers:
        x_im_center = center[0] - 1280/2
        y_im_center = 960/2 - center[1]
        x_im_edge = center[0] + center[2] - 1280/2
        y_im_edge = y_im_center

    
        z_center = (A*(Ball_Radius-H)*math.cos(THETA) - y_im_center*(H-Ball_Radius)*math.sin(THETA))/(y_im_center*math.cos(THETA) - A*math.sin(THETA))
        x_center = (x_im_center *((H-Ball_Radius)*math.sin(THETA) + math.cos(THETA)*z_center))/A
        
    
        z_edge = (A*(Ball_Radius-H)*math.cos(THETA) - y_im_edge*(H-Ball_Radius)*math.sin(THETA))/(y_im_edge*math.cos(THETA) - A*math.sin(THETA))
        x_edge = (x_im_edge *((H-Ball_Radius)*math.sin(THETA) + math.cos(THETA)*z_edge))/A


        r = math.sqrt((x_center - x_edge)**2 + (z_center - z_edge)**2)
        
        if 400 < (x_im_center + 1280/2) < 1000  and    (Ball_Radius - 1) <= r <= (Ball_Radius + 1) and z_center > 0 :
            calibrated_centers.append((float(x_center),float(z_center),r))
            good_centers.append(center)
            print((float(x_center),float(z_center),r))


    for center in good_centers:
        cv2.circle(image, (center[0], center[1]), center[2], (0, 255, 0), 4)
        cv2.rectangle(image, (center[0] - 5, center[1] - 5), (center[0] + 5, center[1] + 5), (0, 128, 255), -1)

    plt.imshow(image)
    plt.show() 
    
    

    return calibrated_centers


def find_white_center_camera(calibrated_centers):
    min = float('inf')
    for center in calibrated_centers:
        distance = math.sqrt(center[0]**2 + center[1]**2)
        if distance < min:
            min = distance
            white_center = center

    print("white:   " , white_center)
    return white_center


def find_target_center_camera(calibrated_centers, white_center,hit_d):
    dif_min = float('inf')
    dis = 0.0
    target_center = (float('inf'),float('inf'))
    for center in calibrated_centers:
        distance = euclidean(center, white_center)
        if abs(distance - hit_d) == dif_min:
            if abs(center[0]) < abs(target_center[0]):
                target_center = center
                dis = distance 
                dif_min = abs(distance - hit_d)
    
        if abs(distance - hit_d) < dif_min :
            print(distance)
            target_center = center
            dis = distance 
            dif_min = abs(distance - hit_d)

    print("target:   " , target_center)
    print("distance:   " , dis )
    return target_center


def camera_target_and_white_cor(image,hit_d):
    calibrated_centers = calibrated_centers_with_good_radius(image)
    white_center = find_white_center_camera(calibrated_centers)
    target_center = find_target_center_camera(calibrated_centers, white_center, hit_d)
    return white_center, target_center


def align(hit_cam_cor, white_cam_cor):

    move = [0.0, 0.0, 0.0]
    eff_white = (white_cam_cor[0] - X_OFFSET,  white_cam_cor[1] - WHITE_Z)
    eff_hit = (hit_cam_cor[0] - X_OFFSET, hit_cam_cor[1])


    "forward or backwards"
    if abs(eff_white[1]) > ACCURACY :
        move[0] = round(eff_white[1],2)



    "right or left"
    if abs(eff_white[0]) > ACCURACY :
        move[1] = round(eff_white[0],2)



    "clockwise or counter clockwise"
    if white_cam_cor[0] != hit_cam_cor[0] :
        theta = math.degrees(math.atan2( hit_cam_cor[0] - white_cam_cor[0], hit_cam_cor[1] - white_cam_cor[1]))
        if abs(theta) > ACURRACY_ANGLE:
            move[2] = round(theta,2)

    print(move)
    return move

     
def test_cali(img):
    image = copy.deepcopy(img)
    cal , good_centers = calibrated_centers_with_good_radius(img)

    for cen in good_centers:
        cv2.circle(image, (cen[0], cen[1]), cen[2], (0, 255, 0), 4)
        cv2.rectangle(image, (cen[0] - 5, cen[1] - 5), (cen[0] + 5, cen[1] + 5), (0, 128, 255), -1)

    for calied in cal:
        print(calied)

    print (math.sqrt((cal[0][0] - cal[1][0])**2 + (cal[0][1] - cal[1][1])**2))

    plt.imshow(image)
    plt.show() 


def capture_image():
    SERIAL = "10.245.133.50:5000"

    path = "'http://" + SERIAL + "/video_feed"
    cap = cv2.VideoCapture(path)

    ret, frame = cap.read()
    cv2.imshow("Capturing",frame)

    cap.release()
    cv2.destroyAllWindows()
    return 

def get_image():
    cam = cv2.VideoCapture(1)

    # Capture one frame
    ret, frame = cam.read()

    if ret:
        cv2.imwrite("captured_image.jpg", frame)

    else:
        print("Failed to capture image.")

    cam.release()
    

# a_iphone_from_paper_cali = 1046 #need to calibrate the camera first to find a !!!
A = 1300 #from the calibration (Z*L/W)
y_h = 960/2 - 260
THETA = math.atan(y_h/A)   #the angle of the camera from the perpendicular to the ground "arctan(y_h / a) = arctan(195/712.5)"
H = 8 #the hight of the camera from the ground 
Ball_Radius = 3  # the radius of the ball
ACCURACY = 0.5
ACURRACY_ANGLE = 2 #degrees
WHITE_Z = 18
X_OFFSET = 0

def main():

    # get_image()
    image = cv2.imread("imaegs\\13 cm - .jpg")
    img = cv2.resize(image, (1280, 960), interpolation=cv2.INTER_CUBIC)





    target_gefen_cor = (14,11)
    hole_gefen_cor = (0,0)          #add from gefen's function 
    white_gefen_cor = (21,35)


    "stages:"
    "1. calibrate from img to real life and filter unnecessary circels"
    "2. calculate hit cordinates in gefen's"
    "3. convert hit gefen's cordinates to hit camera cordinates"
    "4. align"


    "1:"
    hit_d = euclidean(target_gefen_cor, white_gefen_cor)
    white_cam_cor, target_cam_cor = camera_target_and_white_cor(img, hit_d)
    if white_cam_cor == target_cam_cor:
        eff_white = (white_cam_cor[0] - X_OFFSET,  white_cam_cor[1] - WHITE_Z)
        return [eff_white[1],eff_white[0],0]


    "2:"
    hit_gefen_cor = calculate_target_in_gefen_cordinates(target_gefen_cor, hole_gefen_cor)


    "3:"
    M , vec = matrix_and_vec_change_from_gefen_to_camera(white_gefen_cor, white_cam_cor, hit_gefen_cor, target_cam_cor)
    hit_cam_cor = np.dot(M, hit_gefen_cor) + vec


    "4: align"
    command = align(hit_cam_cor, white_cam_cor)
    "call_shchori_function(command)"
    
    return

if __name__ == '__main__':
    main()



