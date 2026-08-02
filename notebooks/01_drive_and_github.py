# ============================================================
# CELL 2 — Mount Drive (for checkpoint persistence) + GitHub auth
# ============================================================

from google.colab import drive
drive.mount('/content/drive')

# Make a persistent folder for checkpoints so a Colab disconnect
# doesn't wipe your training progress
import os
CHECKPOINT_DIR = "/content/drive/MyDrive/qwen-vlm-hematology-lora/checkpoints"
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ---- GitHub auth ----
# 1. Create a GitHub Personal Access Token (fine-grained, repo write access):
#    github.com -> Settings -> Developer settings -> Personal access tokens
# 2. Store it as a Colab "Secret" (key icon in left sidebar) named GITHUB_TOKEN
#    -- never hardcode it in the notebook --
from google.colab import userdata
GITHUB_TOKEN = userdata.get('GITHUB_TOKEN')
GITHUB_USERNAME = "YOUR_GITHUB_USERNAME"   # <-- replace
REPO_NAME = "qwen-vlm-hematology-lora"     # <-- replace if different

REPO_URL = f"https://{GITHUB_TOKEN}@github.com/{GITHUB_USERNAME}/{REPO_NAME}.git"

!git clone {REPO_URL} /content/repo
%cd /content/repo
!git config user.email "your_email@example.com"   # <-- replace
!git config user.name "your_github_username"       # <-- replace

