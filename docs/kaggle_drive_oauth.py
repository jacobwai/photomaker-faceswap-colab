"""Drive API access from a Kaggle notebook (Route B).

Kaggle Secrets required (Add-ons > Secrets in the notebook editor):
  GOOGLE_OAUTH_CLIENT_ID
  GOOGLE_OAUTH_CLIENT_SECRET
  GOOGLE_OAUTH_REFRESH_TOKEN

Scopes minted with the refresh token:
  https://www.googleapis.com/auth/drive.readonly  (read reference data)
  https://www.googleapis.com/auth/drive.file      (upload outputs this app creates)

Usage in Kaggle (internet ON, phone-verified account):
  from kaggle_drive_oauth import drive_service, download_folder, upload_file
  svc = drive_service()
  download_folder(svc, "<your-drive-folder-id>",
                  "/kaggle/working/photomaker-reference")
"""

import io
from pathlib import Path

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

SCOPES = [
    "https://www.googleapis.com/auth/drive.readonly",
    "https://www.googleapis.com/auth/drive.file",
]
FOLDER_MIME = "application/vnd.google-apps.folder"


def _secret(name):
    from kaggle_secrets import UserSecretsClient

    return UserSecretsClient().get_secret(name)


def drive_service():
    creds = Credentials(
        token=None,
        refresh_token=_secret("GOOGLE_OAUTH_REFRESH_TOKEN"),
        client_id=_secret("GOOGLE_OAUTH_CLIENT_ID"),
        client_secret=_secret("GOOGLE_OAUTH_CLIENT_SECRET"),
        token_uri="https://oauth2.googleapis.com/token",
        scopes=SCOPES,
    )
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def _children(svc, folder_id):
    page_token = None
    while True:
        resp = (
            svc.files()
            .list(
                q=f"'{folder_id}' in parents and trashed = false",
                fields="nextPageToken, files(id, name, mimeType, size)",
                pageSize=1000,
                pageToken=page_token,
            )
            .execute()
        )
        yield from resp.get("files", [])
        page_token = resp.get("nextPageToken")
        if not page_token:
            break


def download_folder(svc, folder_id, dest):
    """Recursively download a Drive folder to a local path. Returns file count."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    for item in _children(svc, folder_id):
        target = dest / item["name"]
        if item["mimeType"] == FOLDER_MIME:
            count += download_folder(svc, item["id"], target)
        elif item["mimeType"].startswith("application/vnd.google-apps."):
            continue  # native Google docs need export; skip for reference data
        else:
            request = svc.files().get_media(fileId=item["id"])
            with io.FileIO(target, "wb") as fh:
                downloader = MediaIoBaseDownload(fh, request)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
            count += 1
    return count


def upload_file(svc, local_path, drive_folder_id, name=None):
    """Upload a local file into a Drive folder (drive.file scope). Returns file id."""
    local_path = Path(local_path)
    media = MediaFileUpload(str(local_path), resumable=True)
    created = (
        svc.files()
        .create(
            body={"name": name or local_path.name, "parents": [drive_folder_id]},
            media_body=media,
            fields="id, name",
        )
        .execute()
    )
    return created["id"]


if __name__ == "__main__":
    svc = drive_service()
    n = download_folder(
        svc,
        "<your-drive-folder-id>",  # MyDrive/photomaker-reference
        "/kaggle/working/photomaker-reference",
    )
    print(f"DRIVE_DOWNLOAD_OK files={n}")
