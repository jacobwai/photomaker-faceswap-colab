# Link Kaggle (<your-username>) to Google Colab

Account: https://www.kaggle.com/<your-username> (Google sign-in, <your-email>)

## One-time setup (the author does the secret step himself)

1. Kaggle > Settings > API: https://www.kaggle.com/settings/api
   Click **Generate New Token** under "API Tokens (Recommended)" and copy the token.
   Do not paste the token into chat.
2. In any Colab notebook, open the Secrets panel (key icon, left sidebar).
   Add a secret named `KAGGLE_API_TOKEN`, paste the token as its value,
   and turn on notebook access for the notebook you want to link.

## Colab cell to verify the link

```python
import os
from google.colab import userdata

os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_API_TOKEN")

# kagglehub is preinstalled in Colab; install if missing:
# !pip install -q kagglehub

import kagglehub
kagglehub.login()  # uses KAGGLE_API_TOKEN from the environment
print("KAGGLE_LINK_OK")
```

Then download a dataset/model, e.g.:

```python
path = kagglehub.dataset_download("owner/dataset-name")
print(path)
```

## Notes

- This links Kaggle data/competition access into Colab. It does not transfer
  Kaggle GPU quota into Colab; Kaggle GPU runs in Kaggle notebooks.
- Legacy alternative: "Create Legacy API Key" downloads kaggle.json
  (username + key) for the older `kaggle` CLI. The token above is preferred.
- Phone and identity verification on Kaggle are still outstanding; they may
  be required before Kaggle notebooks get GPU/internet access.
