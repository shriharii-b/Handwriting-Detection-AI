import numpy as np
import os
from PIL import Image, ImageOps
from model import NeuralNetwork

# 1. Load trained model
model = NeuralNetwork()

saved = np.load("trained_model.npz")

model.W1 = saved["W1"]
model.b1 = saved["b1"]
model.W2 = saved["W2"]
model.b2 = saved["b2"]

print("Trained model loaded!")
print("Completed epochs:", int(saved["completed_epochs"]))


# 2. Load user image
image = Image.open("my_digit.png")

# 3. Preprocessing
image = image.convert("L")
image = ImageOps.invert(image)

image = image.point(lambda p: 255 if p > 50 else 0)

bbox = image.getbbox()

if bbox is None:
    raise ValueError("No digit detected!")

image = image.crop(bbox)
image.thumbnail((20, 20), Image.Resampling.LANCZOS)

canvas = Image.new("L", (28, 28), 0)

x = (28 - image.width) // 2
y = (28 - image.height) // 2

canvas.paste(image, (x, y))

canvas.save("processed_digit.png")


# 4. Convert image to neural network input
image_array = np.array(canvas)

image_array = image_array.astype(np.float32) / 255.0

image_array = image_array.reshape(1, 784)


# 5. Predict
predictions = model.forward(image_array)

probabilities = predictions[0]

predicted_digit = np.argmax(probabilities)

print("\nDigit probabilities:")

for digit, probability in enumerate(probabilities):
    print(f"Digit {digit}: {probability * 100:.2f}%")


print("\nPredicted digit:", predicted_digit)
print("Confidence:", round(float(np.max(probabilities)) * 100, 2), "%")


# 6. Ask for user feedback
feedback = input("\nWas the prediction correct? (y/n): ").strip().lower()

if feedback == "n":

    correct_digit = int(input("Enter the correct digit (0-9): "))

    if correct_digit < 0 or correct_digit > 9:
        raise ValueError("Digit must be between 0 and 9.")

    # 7. Store corrected image and label
    if os.path.exists("custom_dataset.npz"):

        old_data = np.load("custom_dataset.npz")

        X_custom = old_data["images"]
        y_custom = old_data["labels"]

        old_data.close()

        X_custom = np.vstack((X_custom, image_array))
        y_custom = np.append(y_custom, correct_digit)

    else:

        X_custom = image_array.copy()
        y_custom = np.array([correct_digit])

    np.savez(
        "custom_dataset.npz",
        images=X_custom,
        labels=y_custom
    )

    print("\nIncorrect prediction recorded!")
    print("Correct label:", correct_digit)
    print("Total custom samples:", len(y_custom))

elif feedback == "y":

    print("\nGreat! Prediction confirmed.")

else:

    print("\nInvalid feedback. Sample not saved.")