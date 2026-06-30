# Explainable AI Decision Support System — Web App

A local web app wrapping your trained CNN + Autoencoder + Capsule Network
ensemble: upload a face photo, get the ensemble prediction, per-model visual
explanations (Grad-CAM / capsule routing maps), a confidence/trust flag, and
a weighted interview engagement score.

## Folder structure

```
webapp/
├── backend/
│   ├── app.py              <- Flask API (loads models, runs inference)
│   ├── requirements.txt
│   └── models/              <- YOU create this, put your 3 .keras files here
│       ├── cnn_model.keras
│       ├── ae_classifier.keras
│       └── capsnet_model.keras
├── frontend/
│   └── index.html           <- Single-file web UI (open directly in a browser)
└── export_models_from_colab.py   <- run in Colab to download your trained models
```

## Setup steps

### 1. Export your trained models from Colab

In your Colab notebook (after Stages 3, 4, and 5 have already trained and
saved your models), paste `export_models_from_colab.py`'s contents as a new
cell and run it. It will download a `models_for_webapp.zip` file to your
computer containing the 3 `.keras` model files.

### 2. Set up the backend on your own machine

You need Python installed locally (3.9–3.11 recommended for TensorFlow
compatibility). Open a terminal:

```bash
# Navigate to the backend folder
cd webapp/backend

# Create the models folder and unzip your downloaded models into it
mkdir models
# (move/unzip your 3 .keras files into webapp/backend/models/)

# Create a virtual environment (recommended, keeps dependencies isolated)
python -m venv venv

# Activate it
# On Mac/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the server
python app.py
```

You should see output ending in something like:
```
All 3 models loaded successfully.
 * Running on http://0.0.0.0:5000
```

Leave this terminal window open and running — it's your backend server.

### 3. Open the frontend

Just double-click `frontend/index.html`, or right-click → "Open with" →
your browser. No build step, no server needed for the frontend itself —
it's a single static HTML file that calls your local Flask backend at
`http://localhost:5000`.

### 4. Use it

1. Upload or drag a face photo into the upload box
2. Click "Run assessment"
3. Review the prediction, confidence/trust flag, per-model visual
   explanations, probability breakdown, and interview engagement score

## Troubleshooting

**"Error: Failed to fetch" / can't reach localhost:5000**
The Flask backend isn't running, or crashed. Check the terminal window for
error messages. Make sure you're running `python app.py` from inside
`webapp/backend/` and that all 3 `.keras` files are in `webapp/backend/models/`.

**CORS errors in the browser console**
`flask-cors` is already enabled in `app.py` (the `CORS(app)` line), so this
shouldn't happen — but if it does, make sure you didn't remove that line.

**Model loading errors mentioning "PrimaryCaps" or "EmotionCaps"**
The Capsule Network uses custom layers that must be defined in `app.py`
exactly as they were in your Colab Stage 5 notebook. If you modified your
Stage 5 architecture after generating this web app, you'll need to update
the matching layer classes in `app.py`'s "CUSTOM CAPSULE NETWORK LAYERS"
section to match.

**TensorFlow installation issues**
TensorFlow can be picky about Python versions and OS. If `pip install -r
requirements.txt` fails, try `pip install tensorflow` alone first (without
pinning a version) to get a compatible version for your system, then
install the rest (`flask`, `flask-cors`, `pillow`, `numpy`, `matplotlib`)
separately.

**Predictions look completely wrong / random**
Double check the 3 `.keras` files in `models/` are actually your trained
models (not freshly initialized/untrained ones), and that they were
downloaded after training completed successfully in Colab.

## Notes on this being a course project demo

This local setup (Flask + static HTML, run on your own machine) is the
simplest path to a working, presentable demo — no hosting costs, no
deployment complexity, and you have full control for an in-person or
recorded demonstration. If you later want a permanent public link (e.g. to
share with your teacher without a live demo), the same `backend/` code can
be deployed to a free-tier host (Render, Railway, Hugging Face Spaces) with
minimal changes — ask if you'd like help with that step.
