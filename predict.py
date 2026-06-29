from classifier import classify

text = input("Enter News:\n")

label, confidence = classify(text)

print("\nPrediction :", label)
print(f"Confidence : {confidence:.2f}%")