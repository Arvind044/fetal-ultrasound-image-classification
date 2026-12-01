
import os
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from predictor import model, predict_image, eval_transform, DEVICE
from gradcam import GradCAM

# 1. Select the first test image
df = pd.read_csv("data/splits/test.csv")
row = df.iloc[0]

image_path = "data/Images/" + row["Image_name"] + ".png"
image = Image.open(image_path).convert("RGB")

# 2. Get normal prediction
predicted_class, confidence, probabilities = predict_image(image)

# 3. Prepare image tensor
image_tensor = eval_transform(image).unsqueeze(0).to(DEVICE)

# 4. Initialize Grad-CAM
gradcam = GradCAM(model, model.layer4[-1])

try:
    # 5. Generate heatmap
    cam, class_index = gradcam.generate(image_tensor)
finally:
    gradcam.remove_hooks()

# 6. Create output folder
os.makedirs("results/gradcam", exist_ok=True)

# 7. Display original image and heatmap overlay
original = image.resize((224, 224))

plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.imshow(original)
plt.title("Original Ultrasound")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(original)
plt.imshow(cam, cmap="jet", alpha=0.4)
plt.title("Grad-CAM: " + predicted_class)
plt.axis("off")

plt.tight_layout()

output_path = "results/gradcam/first_test_gradcam.png"
plt.savefig(output_path, dpi=200, bbox_inches="tight")
plt.close()

# 8. Print results
print("IMAGE:", row["Image_name"])
print("ACTUAL CLASS:", row["Plane"])
print("PREDICTED CLASS:", predicted_class)
print("CONFIDENCE:", round(confidence * 100, 2), "%")
print("GRAD-CAM CLASS INDEX:", class_index)
print("HEATMAP SAVED:", output_path)
