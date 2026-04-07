from transformers import pipeline

classifier = pipeline("sentiment-analysis",
                      model='tabularisai/multilingual-sentiment-analysis')

text = "Negri chernie"
result = classifier(text)
print("Text:", text)
print("Result:", result)