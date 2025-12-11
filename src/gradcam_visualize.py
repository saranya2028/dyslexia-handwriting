# src/gradcam_visualize.py
import os
import cv2
import torch
import numpy as np
from PIL import Image as PILImage

from torchvision import transforms
from torchcam.methods import SmoothGradCAMpp
from torchcam.utils import overlay_mask

from model import build_model

# Paths (when app.py runs from project root)
MODEL_PATH = "models/best_model.pth"
OUTPUT_DIR = os.path.join("outputs", "gradcam")
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUTPUT_DIR, "gradcam_result.jpg")

DEFAULT_IMAGE = os.path.join("data", "processed", "dyslexic", "sample.jpg")


def find_any_processed_image():
    root = os.path.join("data", "processed")
    for cls in ["dyslexic", "non_dyslexic"]:
        folder = os.path.join(root, cls)
        if os.path.isdir(folder):
            for f in os.listdir(folder):
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    return os.path.join(folder, f)
    return None


def build_transform():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])


def load_model(device):
    model = build_model()

    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    state_dict = torch.load(MODEL_PATH, map_location=device)

    try:
        model.load_state_dict(state_dict)
    except Exception:
        # in case state_dict was saved with DataParallel prefix
        new_dict = {}
        for k, v in state_dict.items():
            new_dict[k.replace("module.", "")] = v
        model.load_state_dict(new_dict)

    model.to(device)
    model.eval()
    return model


def prepare_input(img_path, device, transform):
    # load with PIL
    pil_img = PILImage.open(img_path).convert("RGB")
    # overlay image (visualization) same size as model input for simplicity
    overlay_img = pil_img.resize((224, 224))
    # transform uses original PIL image (Resize is also applied in transform)
    tensor = transform(pil_img).unsqueeze(0).to(device)
    return tensor, overlay_img


def run_gradcam(img_path=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if img_path is None:
        img_path = DEFAULT_IMAGE

    if not os.path.isfile(img_path):
        print(f"[WARN] Default image not found: {img_path}")
        alternate = find_any_processed_image()
        if alternate is None:
            raise FileNotFoundError("No images found in processed folders!")
        print(f"[INFO] Using found image: {alternate}")
        img_path = alternate

    print("Loading model...")
    model = load_model(device)

    transform = build_transform()
    input_tensor, overlay_pil = prepare_input(img_path, device, transform)

    # create CAM extractor BEFORE forward so hooks register on conv layers
    cam_extractor = SmoothGradCAMpp(model, target_layer="layer4")

    print("Forwarding through model (with gradients enabled)...")
    # enable gradients so CAM can backprop
    with torch.enable_grad():
        output = model(input_tensor)  # shape: (1,1) for binary single-logit, or (1,C)

    # Determine predicted label and the appropriate target index for CAM
    if output.shape[1] == 1:
        pred_prob = torch.sigmoid(output).item()
        pred_label = 1 if pred_prob > 0.5 else 0
        target_idx = 0  # single-logit models use channel 0 for CAM
    else:
        pred_label = int(output.argmax(dim=1).item())
        target_idx = pred_label
        pred_prob = None

    print("Predicted class:", pred_label, "prob:", pred_prob)

    # request activation map from torchcam (named args)
    activation_map = cam_extractor(class_idx=target_idx, scores=output)

    # Normalize return formats (dict/list/tensor)
    if isinstance(activation_map, dict):
        cam = list(activation_map.values())[0]
    elif isinstance(activation_map, list):
        cam = activation_map[0]
    else:
        cam = activation_map

    # Convert to numpy (H,W)
    cam_tensor = cam.squeeze().detach().cpu()
    cam_np = cam_tensor.numpy()

    # normalize cam to 0..1
    cam_np = cam_np - cam_np.min()
    if cam_np.max() > 0:
        cam_np = cam_np / cam_np.max()
    else:
        cam_np = np.zeros_like(cam_np)

    # Resize CAM to overlay size (overlay_pil.size -> (W,H))
    overlay_w, overlay_h = overlay_pil.size
    # cv2.resize expects (width, height) tuple as dsize
    cam_resized = cv2.resize((cam_np * 255).astype("uint8"), (overlay_w, overlay_h), interpolation=cv2.INTER_LINEAR)

    # Apply colormap (jet) to make it colorful
    heatmap = cv2.applyColorMap(cam_resized, cv2.COLORMAP_JET)  # BGR

    # Convert overlay_pil (RGB) to numpy BGR for OpenCV blending
    overlay_np = cv2.cvtColor(np.array(overlay_pil), cv2.COLOR_RGB2BGR)

    # Make sure heatmap and overlay have same shape (H, W, 3)
    if heatmap.shape[:2] != overlay_np.shape[:2]:
        heatmap = cv2.resize(heatmap, (overlay_np.shape[1], overlay_np.shape[0]), interpolation=cv2.INTER_LINEAR)

    # Blend images: overlay 60%, heatmap 40%
    blended_bgr = cv2.addWeighted(overlay_np, 0.6, heatmap, 0.4, 0)

    # Convert back to RGB PIL for saving
    blended_rgb = cv2.cvtColor(blended_bgr, cv2.COLOR_BGR2RGB)
    result_pil = PILImage.fromarray(blended_rgb)

    # Save result
    result_pil.save(OUT_PATH)
    print("Saved Grad-CAM result to:", OUT_PATH)

    return OUT_PATH, pred_label, pred_prob


if __name__ == "__main__":
    run_gradcam()
