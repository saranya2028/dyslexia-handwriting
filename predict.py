import os
import torch
from PIL import Image
from torchvision import transforms
from model import build_model

MODEL_PATH = "models/best_model.pth"


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

def predict(img_path):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # If model file missing, return a dummy prediction (so Streamlit doesn't crash)
    if not os.path.isfile(MODEL_PATH):
        # dummy fallback — random or fixed result
        # Use a fixed result so UI shows something predictable
        return "Non-dyslexic (demo)", 0.42

    model = build_model()
    state = torch.load(MODEL_PATH, map_location=device)

    # handle possible DataParallel prefix
    try:
        model.load_state_dict(state)
    except Exception:
        new_state = {}
        for k,v in state.items():
            new_state[k.replace("module.", "")] = v
        model.load_state_dict(new_state)

    model.to(device)
    model.eval()

    img = Image.open(img_path).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(x)
        prob = torch.sigmoid(out)[0].item()

    label = "Dyslexic" if prob > 0.5 else "Non-dyslexic"
    return label, prob
