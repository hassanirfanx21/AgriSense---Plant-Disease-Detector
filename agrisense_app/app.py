import os
import json
import uuid
import numpy as np
from flask import Flask, request, jsonify, render_template, send_from_directory
from PIL import Image
import io
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — no display needed
import matplotlib.cm as cm

# ── TensorFlow / Keras ───────────────────────────────────────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"          # silence TF logs
import tensorflow as tf

# ── App Setup ────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024   # 32 MB max upload
UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ── Load Model & Class Names Once ────────────────────────────────────────────
MODEL_PATH      = os.path.join("model", "mobilenet_transfer_latest.keras")
CLASS_NAMES_PATH = os.path.join("model", "class_names.json")

print("[*] Loading plant disease model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("[OK] Model loaded successfully.")

with open(CLASS_NAMES_PATH, "r") as f:
    CLASS_NAMES = json.load(f)

# Pre-build supported plants list (unique plant names)
SUPPORTED_PLANTS = sorted(set(
    c.split("___")[0].replace("_", " ").replace(",", "").strip()
    for c in CLASS_NAMES
))

# ── Helper: format class name nicely ─────────────────────────────────────────
def format_class_name(raw: str) -> tuple[str, str, bool]:
    """Return (plant_name, condition, is_healthy)."""
    parts = raw.split("___")
    plant     = parts[0].replace("_", " ").replace(",", "").strip()
    condition = parts[1].replace("_", " ").replace("  ", " ").strip() if len(parts) > 1 else "Unknown"
    is_healthy = "healthy" in condition.lower()
    return plant, condition, is_healthy

# ── Helper: preprocess image ─────────────────────────────────────────────────
def preprocess_image(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize((224, 224))
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)           # (1, 224, 224, 3)

# ── Grad-CAM ─────────────────────────────────────────────────────────────────
GRADCAM_LAYER = "Conv_1"   # MobileNetV2 last conv layer — same as notebook

def make_gradcam_heatmap(img_array: np.ndarray, pred_index: int) -> np.ndarray:
    """
    Exact port of the notebook's make_gradcam_heatmap.
    Uses tape.watch + @ operator — identical to notebook.
    """
    # Build grad model (try Conv_1 first, fall back to last Conv2D)
    try:
        conv_layer = model.get_layer(GRADCAM_LAYER)
    except ValueError:
        conv_layer = next(
            (l for l in reversed(model.layers)
             if isinstance(l, tf.keras.layers.Conv2D)), None
        )
        if conv_layer is None:
            return np.zeros((7, 7), dtype=np.float32)

    grad_model = tf.keras.models.Model(
        inputs  = model.inputs,
        outputs = [conv_layer.output, model.output]
    )

    # ── Identical to notebook ─────────────────────────────────────────
    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        tape.watch(last_conv_layer_output)          # watch intermediate tensor
        class_channel = preds[:, pred_index]

    grads       = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))           # (C,)

    last_conv_layer_output = last_conv_layer_output[0]              # (H, W, C)
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]  # (H, W, 1)
    heatmap = tf.squeeze(heatmap)                                   # (H, W)
    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.math.reduce_max(heatmap)
    if max_val > 0:
        heatmap = heatmap / max_val
    return heatmap.numpy()   # float32 in [0, 1]


def generate_gradcam(img_array: np.ndarray, original_img: Image.Image,
                     pred_index: int, alpha: float = 0.4) -> np.ndarray:
    """
    Exact port of the notebook's save_and_display_gradcam.
    Returns (H, W, 3) uint8 superimposed image.
    """
    # 1. Raw heatmap
    heatmap    = make_gradcam_heatmap(img_array, pred_index)  # float [0,1]
    heatmap_u8 = np.uint8(255 * heatmap)                      # like notebook

    # 2. Jet colormap — identical to notebook
    jet        = cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]       # (256, 3) in [0,1]
    jet_heatmap = jet_colors[heatmap_u8]           # (H, W, 3) in [0,1]

    # 3. Convert to PIL, resize to original image dims — identical to notebook
    orig_arr = np.array(original_img.convert("RGB"), dtype=np.float32)  # [0,255]
    jet_pil  = tf.keras.utils.array_to_img(jet_heatmap)                 # scales [0,1]→[0,255]
    jet_pil  = jet_pil.resize((orig_arr.shape[1], orig_arr.shape[0]))   # (W, H)
    jet_arr  = tf.keras.utils.img_to_array(jet_pil)                     # [0,255]

    # 4. Superimpose — identical to notebook: jet*alpha + img, then array_to_img to normalize
    superimposed_img = tf.keras.utils.array_to_img(jet_arr * alpha + orig_arr)
    return tf.keras.utils.img_to_array(superimposed_img).astype(np.uint8)

# ── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", supported_plants=SUPPORTED_PLANTS)


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        # Read & preprocess
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes))
        arr = preprocess_image(img)

        # Predict
        preds      = model.predict(arr, verbose=0)
        pred_index = int(np.argmax(preds[0]))
        confidence = float(np.max(preds[0])) * 100.0

        raw_name           = CLASS_NAMES[pred_index]
        plant, condition, is_healthy = format_class_name(raw_name)

        # Save original (resized display copy)
        uid = uuid.uuid4().hex[:10]
        orig_filename = f"orig_{uid}.jpg"
        orig_path     = os.path.join(UPLOAD_FOLDER, orig_filename)
        img.convert("RGB").resize((224, 224)).save(orig_path, "JPEG", quality=92)

        # Grad-CAM — pass both the preprocessed array and the original PIL image
        heatmap_arr      = generate_gradcam(arr, img, pred_index, alpha=0.4)
        heat_filename    = f"heat_{uid}.jpg"
        heat_path        = os.path.join(UPLOAD_FOLDER, heat_filename)
        Image.fromarray(heatmap_arr).save(heat_path, "JPEG", quality=92)

        return jsonify({
            "plant":       plant,
            "condition":   condition,
            "is_healthy":  is_healthy,
            "confidence":  round(confidence, 2),
            "raw_class":   raw_name,
            "orig_url":    f"/static/uploads/{orig_filename}",
            "heatmap_url": f"/static/uploads/{heat_filename}",
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(debug=False, host="0.0.0.0", port=port)
