import numpy as np
import cv2
import cvzone as cv
import imutils

class coin_detect:

    def detect_coin_value(area):
        
        coin_sizes_to_values = {
            'cent_5' : 0.05,
            'cent_25' : 0.25,
            'pesos_1': 1,
            'pesos_5': 5,
            'pesos_10': 10,
            'pesos_20' : 20
        }

        # Determine the coin value based on its area.
        if area < 3201:
            return coin_sizes_to_values['cent_5']
        elif 3200 < area < 4201:
            return coin_sizes_to_values['cent_25']
        elif 4200 < area < 5701:
            return coin_sizes_to_values['pesos_1']
        elif 5700 < area < 7391:
            return coin_sizes_to_values['pesos_5']
        elif 7390 < area < 8001:
            return coin_sizes_to_values['pesos_10']
        elif area > 8000:
            return coin_sizes_to_values['pesos_20']

    def image_file():
        filenames = ['IMG_2500.jpg',
                     'IMG_2501.jpg',
                     'IMG_2502.jpg',
                     'IMG_2503F.jpg',
                     'IMG_2504F.jpg',
                     'IMG_2505.jpg',
                     'IMG_2506F.jpg',
                     'IMG_2507.jpg',
                     'IMG_2508.jpg',
                     'IMG_2509.jpg']
        
        img = cv2.imread(filenames[9])
        img = imutils.resize(img, height=600)
        image_copy = img.copy()
        img = cv2.GaussianBlur(img , (11 , 7) , 0)
        
        
        gray = cv2.cvtColor(img , cv2.COLOR_BGR2GRAY)
        # define the alpha and beta
        alpha = 1.1 # Contrast control
        beta = -60 # Brightness control

        # call convertScaleAbs function
        gray = cv2.convertScaleAbs(gray, alpha=alpha, beta=beta)
        ret , thresh = cv2.threshold(gray , 140 , 255 ,cv2.THRESH_BINARY+cv2.THRESH_TOZERO)

        canny = cv2.Canny(gray , 40, 255)

        contours , _ = cv2.findContours(thresh , cv2.RETR_TREE , cv2.CHAIN_APPROX_SIMPLE)
        #print(contours)
        area = {}
        for i in range(len(contours)):
            cnt = contours[i]
            ar = cv2.contourArea(cnt)
            area[i] = ar
        #print(area)
        srt = sorted(area.items() , key = lambda x : x[1] , reverse = True)
        results = np.array(srt).astype("int")
        #print(results)
        num = np.argwhere(results[: , 1] > 1000).shape[0]

        coin_values = []
        total_amount = 0 #for total amount of money
        
        for i in range(1, num):
            coin_area = results[i, 1]
            coin_value = coin_detect.detect_coin_value(coin_area)
            coin_contour = contours[results[i, 0]]  # Corrected contour indexing
            image_copy = cv2.drawContours(image_copy, [coin_contour], -1, (0, 255, 0), 3)  # Added brackets around coin_contour
            x, y, _, _ = cv2.boundingRect(coin_contour)
            cv2.putText(image_copy, f'Value: {coin_value}', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            print(f"Coin {i} Area: {coin_area} square pixels")
            
            print(f"Coin {i} Amount: {coin_value}\n")
            total_amount += coin_value  #for total amount of money

        

        print("Number of coins is " , num - 1)
        
        cv2.imshow("gray",gray)
        cv2.imshow("final" , image_copy)
        cv2.imshow("canny", canny)
        new_amount = format(total_amount,".2f")

        

        imgStacked = cv.stackImages([gray, canny, image_copy], 2, 0.6)
        cv.putTextRect(imgStacked, f'Php{new_amount}', (545, 545), scale=5)
        
        cv2.imshow("Image", imgStacked)
        
        print("Total Value:", new_amount, "pesos") #print the total amount of money

coin_detect.image_file()
