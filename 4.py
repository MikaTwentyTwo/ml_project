from transformers import pipeline
from PIL import Image
import cv2

detector = pipeline(
    "object-detection",
    model="facebook/detr-resnet-50"
)

cap = cv2.VideoCapture("video.mp4")
ret, frame = cap.read()
cap.release()

image = Image.fromarray(frame)
results = detector(image)

for obj in results:
    print(obj)