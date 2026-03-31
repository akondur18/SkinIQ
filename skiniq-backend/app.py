from flask import Flask, request, jsonify
from flask_cors import CORS
import base64
import io
from PIL import Image
import torch
from torchvision import transforms, models
from torchvision.models import resnet18
import torch.serialization


app = Flask(__name__)
CORS(app)  # Allow requests from frontend


idx_to_class = {
    0: "Acne",
    1: "Eczema",
    2: "Psoriasis",
    3: "Lupus",
    4: "Rosacea",
    5: "Melanoma",
    6: "Vitiligo",
    7: "Urticaria",
    8: "Warts",
    9: "Impetigo",
    10: "Tinea",
    11: "Scabies",
    12: "Cellulitis",
    13: "Carbuncle",
    14: "Dermatitis",
    15: "Folliculitis",
    16: "Herpes",
    17: "Keratosis",
    18: "Molluscum",
    19: "Hidradenitis Suppurativa"
}

torch.serialization.add_safe_globals([resnet18().__class__])


model = models.resnet18()
model.fc = torch.nn.Linear(model.fc.in_features, len(idx_to_class))

model_path = "/Users/anushkakondur/Desktop/Personal Project/SkinIQ/SkinIQ/skiniq-backend/model.pth"
model = torch.load(model_path, map_location=torch.device("cpu"), weights_only=False)
model.eval()


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

@app.route("/diagnose", methods=["POST"])
def diagnose():
    try:
        data = request.get_json()
        image_data = data["image"].split(",")[1]  # Strip base64 header

        image = Image.open(io.BytesIO(base64.b64decode(image_data))).convert("RGB")
        image = transform(image).unsqueeze(0)  # Add batch dimension

        with torch.no_grad():
            output = model(image)
            _, pred = torch.max(output, 1)
            diagnosis = idx_to_class[pred.item()]

        return jsonify({"diagnosis": diagnosis})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
