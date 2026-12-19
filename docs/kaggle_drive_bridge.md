# Kaggle using Google Drive data (<your-username>)

Kaggle notebooks cannot mount Google Drive the Colab way
(`google.colab.drive.mount` does not exist on Kaggle). Two working routes:

## Route A (recommended): Drive folder -> private Kaggle Dataset

Colab (which mounts Drive) pushes the folder to Kaggle as a **private**
dataset; the Kaggle notebook attaches it as input. Re-run the push whenever
the Drive folder changes; each push is a new dataset version.

Colab cell (Drive mounted, KAGGLE_API_TOKEN in Colab Secrets):

```python
import os, shutil, subprocess
from google.colab import drive, userdata

drive.mount("/content/drive")
os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_API_TOKEN")

SRC = "/content/drive/MyDrive/photomaker-reference"
STAGE = "/content/kaggle_stage/photomaker-reference"
shutil.rmtree("/content/kaggle_stage", ignore_errors=True)
shutil.copytree(SRC, STAGE)

# dataset-metadata.json in the stage folder:
# {"title": "photomaker-reference", "id": "<your-username>/photomaker-reference",
#  "licenses": [{"name": "other"}]}

# first time:
subprocess.run(["kaggle", "datasets", "create", "-p", STAGE, "--dir-mode", "zip"], check=True)
# later updates:
# subprocess.run(["kaggle", "datasets", "version", "-p", STAGE, "-m", "sync from Drive", "--dir-mode", "zip"], check=True)
print("KAGGLE_DATASET_SYNC_OK")
```

Kaggle notebook: Add Input -> your dataset `<your-username>/photomaker-reference`
(keep it private), then read from:

```python
from pathlib import Path
REF = Path("/kaggle/input/photomaker-reference")
print(sorted(p.name for p in REF.iterdir()))
```

Outputs land in `/kaggle/working/` and are downloadable from the notebook
Output panel after Save Version / commit.

Requirements: Kaggle phone verification unlocks GPU + internet in
notebooks. Accelerator: GPU T4 x2.

## Route B: Kaggle reads Drive directly via Drive API (OAuth)

- Enable Google Drive API in a Google Cloud project, create OAuth client,
  store client secrets / refresh token as Kaggle Secrets.
- In the Kaggle notebook (internet on), authenticate with PyDrive2 /
  google-api-python-client and download/upload by file ID.
- More moving parts and a standing Drive credential inside Kaggle;
  only worth it if the Drive folder changes constantly and Route A sync
  is too manual. Shared-link files can also be fetched with `gdown`,
  but that requires link-sharing the data.

## For PhotoMaker specifically

- Input: `MyDrive/photomaker-reference/` (face/ + body folders +
  input_prompt.md / input_negative.md) -> private dataset via Route A.
- Main notebook code needs Kaggle paths: reference root
  `/kaggle/input/photomaker-reference`, output `/kaggle/working/`,
  no Drive mount, no Colab Secrets.
- Prompt files travel inside the dataset, so editing them means
  re-syncing the dataset version from Colab (or editing in Kaggle).
