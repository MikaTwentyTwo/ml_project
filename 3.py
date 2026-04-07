from transformers import pipeline
from PIL import Image

image_classifier = pipeline(
    "image-classification",
    model="google/vit-base-patch16-224"
)

image = Image.open("image.jpg").convert("RGB")
result = image_classifier(image)
print(result)
