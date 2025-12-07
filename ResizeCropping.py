import cv2
import numpy as np

img = cv2.imread("Resources/shapes.png")
print(img.shape)

imgResize = cv2.resize(img,(400,400))
print(imgResize.shape)

imgCropped = img[300:540,0:900]
imgCropResized = cv2.resize(imgCropped,(img.shape[1],img.shape[0]))
cv2.imshow("Image",img)
#cv2.imshow("Image Resize",imgResize)
cv2.imshow("Image Cropped",imgCropped)
cv2.imshow("Image Cropped Resized",imgCropResized)

cv2.waitKey(0)