# ============================================================
# CELL 3 — Clone official repo + download WBCMor-VQA dataset
# ============================================================
# Source confirmed directly from the paper (arXiv:2606.25246)
# and its official GitHub repo.

# 1) Clone the authors' repo to inspect their Qwen2-VL LoRA
#    training pipeline (we'll adapt this for Qwen 0.8B)
!git clone https://github.com/intelligentMachines-ITU/WBC-Mor-VQA-dataset.git /content/wbcmor_repo
!ls -R /content/wbcmor_repo/training/qwen2vl
!cat /content/wbcmor_repo/README.md

# 2) Dataset download
# Figshare item: https://figshare.com/articles/dataset/WBC-Mor-VQA_Multilingual_Hematology_Visual_Question_Answering_dataset/32727159
#
# Figshare items are usually downloadable via their API once we know the
# exact file IDs inside the item (an "article" can contain multiple files:
# images archive, train/test JSON/CSV for English, Urdu, etc).
# Open the Figshare link above in a browser once to see the individual
# file names/sizes, then either:
#   (a) copy each file's direct download URL and wget it below, or
#   (b) use the Figshare API to list files programmatically:

import requests
FIGSHARE_ARTICLE_ID = 32727159
resp = requests.get(f"https://api.figshare.com/v2/articles/{FIGSHARE_ARTICLE_ID}")
if resp.ok:
    article = resp.json()
    print("Title:", article.get("title"))
    for f in article.get("files", []):
        print(f"- {f['name']}  ({f['size']/1e6:.1f} MB)  -> {f['download_url']}")
else:
    print("Could not reach Figshare API from this environment, status:", resp.status_code)
    print("Open the link manually: https://figshare.com/articles/dataset/"
          "WBC-Mor-VQA_Multilingual_Hematology_Visual_Question_Answering_dataset/32727159")

# 3) Once you see the file list above, download the actual data files, e.g.:
# !mkdir -p /content/data
# !wget -O /content/data/<filename> "<download_url_from_listing_above>"
# !unzip -q /content/data/<filename> -d /content/data   # if it's an archive

