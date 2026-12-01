
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# 1. Device
DEVICE = torch.device("cpu")

# 2. Load checkpoint
CHECKPOINT_PATH = "models/resnet18_baseline_best.pth"

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)

# 3. Retrieve class information
CLASSES = checkpoint["classes"]
CLASS_TO_IDX = checkpoint["class_to_idx"]

# 4. Recreate original ResNet18 architecture
model = models.resnet18(weights=None)

num_features = model.fc.in_features
model.fc = nn.Linear(num_features, len(CLASSES))

# 5. Load trained weights
model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(DEVICE)
model.eval()

# 6. Original evaluation preprocessing
eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# 7. Prediction function
def predict_image(image):

    image = image.convert("RGB")

    image_tensor = eval_transform(image)
    image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)[0]

        predicted_index = torch.argmax(probabilities).item()

    predicted_class = CLASSES[predicted_index]
    confidence = probabilities[predicted_index].item()

    all_probabilities = {
        CLASSES[i]: probabilities[i].item()
        for i in range(len(CLASSES))
    }

    return predicted_class, confidence, all_probabilities
