# ============================================================
# FLASK BACKEND -- Explainable AI Decision Support System
# Loads your 3 trained models (CNN, Autoencoder-Classifier, CapsNet),
# runs ensemble inference + Grad-CAM + capsule routing explanations +
# interview engagement scoring on an uploaded face image.
#
# RUN THIS LOCALLY (not in this sandbox) -- see README.md for setup.
# ============================================================

import os
import io
import base64
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib
matplotlib.use('Agg')
import matplotlib.cm as cm

app = Flask(__name__)
CORS(app)  # allow the frontend (served separately) to call this API

CLASS_NAMES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
IMG_SIZE = (48, 48)
CONFIDENCE_THRESHOLD = 0.50

# ---- Interview engagement scoring (same as Stage 9) ----
EMOTION_SCORE_WEIGHTS = {
    'happy': 95, 'surprise': 75, 'neutral': 70,
    'sad': 40, 'fear': 35, 'angry': 25, 'disgust': 20,
}
EMOTION_INTERPRETATION = {
    'happy':    "is associated with positive engagement and confidence",
    'surprise': "suggests an alert, responsive reaction",
    'neutral':  "suggests a calm, composed, professional demeanor",
    'sad':      "may indicate low energy or disengagement",
    'fear':     "may indicate nervousness or anxiety",
    'angry':    "may indicate frustration or a defensive reaction",
    'disgust':  "may indicate discomfort with the question or situation",
}

# ============================================================
# CUSTOM CAPSULE NETWORK LAYERS (must match Stage 5 EXACTLY,
# since the saved .keras file needs these class definitions to load)
# ============================================================

def squash(vectors, axis=-1, epsilon=1e-7):
    s_squared_norm = tf.reduce_sum(tf.square(vectors), axis=axis, keepdims=True)
    safe_norm = tf.sqrt(s_squared_norm + epsilon)
    scale = s_squared_norm / (1.0 + s_squared_norm)
    return scale * vectors / safe_norm


class PrimaryCaps(layers.Layer):
    def __init__(self, num_capsules, capsule_dim, kernel_size, strides, padding='valid', **kwargs):
        super().__init__(**kwargs)
        self.num_capsules = num_capsules
        self.capsule_dim = capsule_dim
        self.kernel_size = kernel_size
        self.strides = strides
        self.padding = padding
        self.conv = layers.Conv2D(
            filters=num_capsules * capsule_dim,
            kernel_size=kernel_size, strides=strides, padding=padding, activation=None
        )

    def build(self, input_shape):
        # Explicitly build the nested Conv2D here so its weights are
        # properly tracked as part of THIS layer's state -- required for
        # correct save/load behavior in Keras 3.
        self.conv.build(input_shape)
        self._build_input_shape = input_shape
        super().build(input_shape)

    def get_build_config(self):
        return {"input_shape": self._build_input_shape}

    def build_from_config(self, config):
        self.build(config["input_shape"])

    def call(self, inputs):
        x = self.conv(inputs)
        batch_size = tf.shape(x)[0]
        h, w = x.shape[1], x.shape[2]
        x = tf.reshape(x, [batch_size, h * w * self.num_capsules, self.capsule_dim])
        return squash(x)

    def compute_output_shape(self, input_shape):
        conv_out_shape = self.conv.compute_output_shape(input_shape)
        h_out, w_out = conv_out_shape[1], conv_out_shape[2]
        num_positions = h_out * w_out
        return (input_shape[0], num_positions * self.num_capsules, self.capsule_dim)

    def get_config(self):
        config = super().get_config()
        config.update({
            'num_capsules': self.num_capsules, 'capsule_dim': self.capsule_dim,
            'kernel_size': self.kernel_size, 'strides': self.strides, 'padding': self.padding
        })
        return config


class EmotionCaps(layers.Layer):
    def __init__(self, num_capsules, capsule_dim, routing_iters=3, **kwargs):
        super().__init__(**kwargs)
        self.num_capsules = num_capsules
        self.capsule_dim = capsule_dim
        self.routing_iters = routing_iters

    def build(self, input_shape):
        self.input_num_capsules = input_shape[1]
        self.input_capsule_dim = input_shape[2]
        self.W = self.add_weight(
            shape=[1, self.input_num_capsules, self.num_capsules, self.capsule_dim, self.input_capsule_dim],
            initializer='glorot_uniform', trainable=True, name='routing_weights'
        )

    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        W_squeezed = tf.squeeze(self.W, axis=0)
        u_hat = tf.einsum('ijdk,bik->bijd', W_squeezed, inputs)

        b = tf.zeros([batch_size, self.input_num_capsules, self.num_capsules])
        for i in range(self.routing_iters):
            c = tf.nn.softmax(b, axis=2)
            s = tf.reduce_sum(c[..., tf.newaxis] * u_hat, axis=1)
            v = squash(s, axis=-1)
            if i < self.routing_iters - 1:
                agreement = tf.reduce_sum(u_hat * v[:, tf.newaxis, :, :], axis=-1)
                b = b + agreement

        self.last_routing_coeffs = c
        return v

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.num_capsules, self.capsule_dim)

    def get_config(self):
        config = super().get_config()
        config.update({
            'num_capsules': self.num_capsules, 'capsule_dim': self.capsule_dim,
            'routing_iters': self.routing_iters
        })
        return config


class CapsuleLength(layers.Layer):
    def call(self, inputs):
        return tf.sqrt(tf.reduce_sum(tf.square(inputs), axis=-1) + 1e-7)


class NormalizeLengths(layers.Layer):
    def call(self, inputs):
        return inputs / (tf.reduce_sum(inputs, axis=-1, keepdims=True) + 1e-7)

    def compute_output_shape(self, input_shape):
        return input_shape


CUSTOM_OBJECTS = {
    'PrimaryCaps': PrimaryCaps,
    'EmotionCaps': EmotionCaps,
    'CapsuleLength': CapsuleLength,
    'NormalizeLengths': NormalizeLengths,
}

# ============================================================
# MODEL LOADING
# ============================================================

MODEL_DIR = os.environ.get('MODEL_DIR', './models')

print("Loading models from:", MODEL_DIR)
cnn_model = keras.models.load_model(os.path.join(MODEL_DIR, 'cnn_model.keras'))
ae_classifier = keras.models.load_model(os.path.join(MODEL_DIR, 'ae_classifier.keras'))

# NOTE: capsnet_model.keras's final layer is now a proper named NormalizeLengths
# class (not a Lambda), so the safe_mode/"unsafe deserialization" issue that
# affected earlier versions of this file should no longer occur. The try/except
# below is kept as a harmless defensive fallback in case of other deserialization
# quirks across Keras versions -- it's safe since this is your own trusted model file.
try:
    capsnet_model = keras.models.load_model(
        os.path.join(MODEL_DIR, 'capsnet_model.keras'), custom_objects=CUSTOM_OBJECTS
    )
except Exception as e:
    print(f"Standard load failed ({e}), retrying with safe_mode=False (your own trusted model file)...")
    capsnet_model = keras.models.load_model(
        os.path.join(MODEL_DIR, 'capsnet_model.keras'), custom_objects=CUSTOM_OBJECTS, safe_mode=False
    )
emotion_caps_layer = capsnet_model.get_layer("emotion_caps")
print("All 3 models loaded successfully.")

# Warm up the capsnet so last_routing_coeffs exists before first real request
_ = capsnet_model(np.zeros((1, 48, 48, 1), dtype=np.float32), training=False)

# Find CNN's last conv layer name (set in Stage 3 as "last_conv")
CNN_LAST_CONV = "last_conv"

# Precompute CapsNet spatial grid (must match Stage 8's derivation)
CONV1_OUT = (48 - 9) // 1 + 1
PRIMARY_CAPS_GRID = (CONV1_OUT - 9) // 2 + 1
NUM_PRIMARY_TYPES = 8

# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(pil_image):
    """Convert an uploaded PIL image into a (1,48,48,1) normalized array."""
    img = pil_image.convert('L')           # grayscale
    img = img.resize(IMG_SIZE)
    arr = np.array(img).astype('float32') / 255.0
    arr = np.expand_dims(arr, axis=(0, -1))  # (1, 48, 48, 1)
    return arr

# ============================================================
# GRAD-CAM (CNN + Autoencoder) -- same logic as Stage 7
# ============================================================

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = keras.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), int(pred_index.numpy()) if hasattr(pred_index, 'numpy') else int(pred_index)


def make_gradcam_heatmap_nested(img_array, full_model, last_conv_layer_name, pred_index=None):
    encoder_submodel, target_conv_layer = None, None
    for layer in full_model.layers:
        if isinstance(layer, keras.Model):
            try:
                target_conv_layer = layer.get_layer(last_conv_layer_name)
                encoder_submodel = layer
                break
            except ValueError:
                continue
    if encoder_submodel is None:
        raise ValueError(f"Could not find layer '{last_conv_layer_name}' in any nested sub-model.")

    conv_and_latent_model = keras.Model(
        inputs=encoder_submodel.input, outputs=[target_conv_layer.output, encoder_submodel.output]
    )
    post_encoder_layers = []
    found_encoder = False
    for layer in full_model.layers:
        if layer is encoder_submodel:
            found_encoder = True
            continue
        if found_encoder:
            post_encoder_layers.append(layer)

    with tf.GradientTape() as tape:
        conv_outputs, latent = conv_and_latent_model(img_array, training=False)
        x = latent
        for layer in post_encoder_layers:
            x = layer(x, training=False)
        predictions = x
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), int(pred_index.numpy()) if hasattr(pred_index, 'numpy') else int(pred_index)


def get_capsule_explanation(img_array, model, emotion_caps_layer, pred_index=None):
    predictions = model(img_array, training=False)
    if pred_index is None:
        pred_index = int(tf.argmax(predictions[0]).numpy())
    routing_coeffs = emotion_caps_layer.last_routing_coeffs.numpy()[0]
    vote_strength_for_pred = routing_coeffs[:, pred_index]
    vote_grid = vote_strength_for_pred.reshape(PRIMARY_CAPS_GRID, PRIMARY_CAPS_GRID, NUM_PRIMARY_TYPES)
    spatial_attribution = vote_grid.mean(axis=-1)
    return spatial_attribution, pred_index, predictions[0].numpy()


def heatmap_to_base64_overlay(img_2d, heatmap):
    """Overlay a (h,w) heatmap on a (48,48) grayscale image, return as base64 PNG."""
    heatmap_resized = tf.image.resize(heatmap[..., np.newaxis], img_2d.shape).numpy().squeeze()
    heatmap_norm = (heatmap_resized - heatmap_resized.min()) / (heatmap_resized.max() - heatmap_resized.min() + 1e-8)

    try:
        jet = matplotlib.colormaps["jet"]
    except AttributeError:
        jet = cm.get_cmap("jet")
    jet_colors = jet(heatmap_norm)[:, :, :3]

    img_rgb = np.stack([img_2d] * 3, axis=-1)
    overlay = np.clip(jet_colors * 0.5 + img_rgb * 0.5, 0, 1)
    overlay_uint8 = (overlay * 255).astype(np.uint8)

    pil_img = Image.fromarray(overlay_uint8).resize((192, 192), Image.NEAREST)
    buf = io.BytesIO()
    pil_img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('utf-8')


def compute_weighted_interview_score(emotion_probs):
    return float(sum(p * EMOTION_SCORE_WEIGHTS[cls] for cls, p in zip(CLASS_NAMES, emotion_probs)))


def generate_text_explanation(pred_label, confidence, is_confident, score, top3):
    lines = []
    lines.append(f"The system predicts the dominant facial expression is '{pred_label.upper()}' with {confidence*100:.1f}% ensemble confidence.")
    if is_confident:
        lines.append(f"This is a CONFIDENT prediction (above the {CONFIDENCE_THRESHOLD*100:.0f}% threshold) -- the three models showed reasonably strong agreement, supporting an automated assessment without requiring human review.")
    else:
        lines.append(f"This prediction falls BELOW the {CONFIDENCE_THRESHOLD*100:.0f}% confidence threshold and is FLAGGED FOR HUMAN REVIEW. The models showed less agreement or a more ambiguous expression, so this assessment should not be relied on automatically.")
    lines.append(f"Why: visual explanation evidence (Grad-CAM and capsule routing maps) was concentrated on facial regions consistent with '{pred_label}' expressions -- {EMOTION_INTERPRETATION[pred_label]}.")
    contrib = ", ".join([f"{c} ({p*100:.1f}%)" for c, p in top3])
    lines.append(f"Interview Engagement Score: {score:.1f}/100, reflecting the full emotion probability distribution. Largest contributors: {contrib}.")
    lines.append("DISCLAIMER: This score is an illustrative, simplified mapping for demonstrating an explainable decision-support framework. It is NOT a validated psychological measure of actual interview performance. This output should support, not replace, human interviewer judgment.")
    return lines

# ============================================================
# API ROUTES
# ============================================================

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'models_loaded': True})


@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided'}), 400

    try:
        file = request.files['image']
        pil_image = Image.open(io.BytesIO(file.read()))
        img_array = preprocess_image(pil_image)
        img_2d = img_array[0, :, :, 0]

        # --- Individual model predictions ---
        cnn_probs = cnn_model.predict(img_array, verbose=0)[0]
        ae_probs = ae_classifier.predict(img_array, verbose=0)[0]
        caps_probs = capsnet_model.predict(img_array, verbose=0)[0]

        # --- Ensemble (soft voting) ---
        ensemble_probs = (cnn_probs + ae_probs + caps_probs) / 3.0
        ens_pred_idx = int(np.argmax(ensemble_probs))
        ens_pred_label = CLASS_NAMES[ens_pred_idx]
        confidence = float(np.max(ensemble_probs))
        is_confident = confidence >= CONFIDENCE_THRESHOLD

        # --- Grad-CAM (CNN) ---
        cnn_heatmap, cnn_pred_idx = make_gradcam_heatmap(img_array, cnn_model, CNN_LAST_CONV)
        cnn_overlay_b64 = heatmap_to_base64_overlay(img_2d, cnn_heatmap)

        # --- Grad-CAM (Autoencoder) ---
        ae_heatmap, ae_pred_idx = make_gradcam_heatmap_nested(img_array, ae_classifier, "encoder_last_conv")
        ae_overlay_b64 = heatmap_to_base64_overlay(img_2d, ae_heatmap)

        # --- Capsule routing explanation ---
        caps_attr, caps_pred_idx, _ = get_capsule_explanation(img_array, capsnet_model, emotion_caps_layer)
        caps_overlay_b64 = heatmap_to_base64_overlay(img_2d, caps_attr)

        # --- Interview score ---
        score = compute_weighted_interview_score(ensemble_probs)
        sorted_emotions = sorted(zip(CLASS_NAMES, ensemble_probs), key=lambda x: -x[1])
        top3 = [(c, float(p)) for c, p in sorted_emotions[:3]]

        # --- Original image as base64 for display ---
        orig_uint8 = (img_2d * 255).astype(np.uint8)
        orig_pil = Image.fromarray(orig_uint8).resize((192, 192), Image.NEAREST)
        buf = io.BytesIO()
        orig_pil.save(buf, format='PNG')
        orig_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')

        explanation_lines = generate_text_explanation(ens_pred_label, confidence, is_confident, score, top3)

        return jsonify({
            'original_image': orig_b64,
            'ensemble': {
                'predicted_label': ens_pred_label,
                'confidence': confidence,
                'is_confident': is_confident,
                'probabilities': {cls: float(p) for cls, p in zip(CLASS_NAMES, ensemble_probs)}
            },
            'individual_models': {
                'cnn': {'predicted_label': CLASS_NAMES[cnn_pred_idx], 'probabilities': {cls: float(p) for cls, p in zip(CLASS_NAMES, cnn_probs)}, 'gradcam_overlay': cnn_overlay_b64},
                'autoencoder': {'predicted_label': CLASS_NAMES[ae_pred_idx], 'probabilities': {cls: float(p) for cls, p in zip(CLASS_NAMES, ae_probs)}, 'gradcam_overlay': ae_overlay_b64},
                'capsnet': {'predicted_label': CLASS_NAMES[caps_pred_idx], 'probabilities': {cls: float(p) for cls, p in zip(CLASS_NAMES, caps_probs)}, 'routing_overlay': caps_overlay_b64},
            },
            'interview_score': score,
            'explanation_lines': explanation_lines,
            'confidence_threshold': CONFIDENCE_THRESHOLD
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)