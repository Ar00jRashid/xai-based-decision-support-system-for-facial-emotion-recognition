# ============================================================
# RUN THIS IN COLAB to download the 3 trained models for the web app.
# Paste as a new cell AFTER Stages 3, 4, and 5 have already run
# (so cnn_model.keras, ae_classifier.keras, capsnet_model.keras
# already exist on the Colab filesystem).
# ============================================================

import shutil
from google.colab import files

# Bundle the three model files into one zip for easy download
shutil.make_archive('trained_models', 'zip', '.', base_dir=None)

# The line above zips the ENTIRE current directory, which may include
# extra files (images, npy arrays). To zip ONLY the 3 needed models,
# use this more precise version instead:

import os
os.makedirs('models_for_webapp', exist_ok=True)
shutil.copy('cnn_model.keras', 'models_for_webapp/cnn_model.keras')
shutil.copy('ae_classifier.keras', 'models_for_webapp/ae_classifier.keras')
shutil.copy('capsnet_model.keras', 'models_for_webapp/capsnet_model.keras')

shutil.make_archive('models_for_webapp', 'zip', 'models_for_webapp')

print("Created models_for_webapp.zip containing:")
for f in os.listdir('models_for_webapp'):
    size_mb = os.path.getsize(os.path.join('models_for_webapp', f)) / (1024*1024)
    print(f"  {f}  ({size_mb:.1f} MB)")

# Download it to your computer
files.download('models_for_webapp.zip')

print("\nDownload should start automatically.")
print("Unzip it into your webapp's backend/models/ folder before running the Flask app.")
