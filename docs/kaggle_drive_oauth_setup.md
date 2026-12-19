# Route B setup: Drive API OAuth inside Kaggle

Goal: Kaggle notebook (<your-username>) downloads `MyDrive/photomaker-reference/`
(folder id `<drive-id>`) at run time and can upload
outputs back to Drive. Helper code: `kaggle_drive_oauth.py` (compile-checked).

## Steps

1. **Kaggle phone verification** (the author): Kaggle Settings > Phone
   verification. Unlocks GPU T4 x2 + notebook internet. Without it the
   notebook cannot reach Drive API at all.
2. **Google Cloud OAuth client** (one time):
   - console.cloud.google.com as <your-email>; create/select a project
     (e.g. `kaggle-drive-bridge`).
   - Enable **Google Drive API**.
   - OAuth consent screen: External, app name e.g. `Kaggle Drive Bridge`,
     add <your-email> as test user. Scopes:
     `drive.readonly` + `drive.file`.
   - Credentials > Create OAuth client ID > **Desktop app**. Note client ID
     and client secret. Do not paste them into chat.
3. **Mint refresh token** (one time, the author approves consent):
   run the OAuth flow once (Colab or local) with the desktop client and
   scopes above, `access_type=offline`, `prompt=consent`; keep the
   refresh token. Test-user refresh tokens can expire after 7 days while
   the consent screen stays in Testing; publish the app (still only used
   by the author) or re-mint if Kaggle starts failing auth.
4. **Kaggle Secrets** (the author pastes values himself in notebook editor,
   Add-ons > Secrets):
   - `GOOGLE_OAUTH_CLIENT_ID`
   - `<drive-id>`
   - `<drive-id>`
5. **Kaggle notebook**: internet ON, accelerator GPU T4 x2, attach the
   three secrets, include `kaggle_drive_oauth.py`, run download first:
   `DRIVE_DOWNLOAD_OK files=<n>` into `/kaggle/working/photomaker-reference`,
   then PhotoMaker code reads that path; outputs upload via `upload_file`.

## Security notes

- `drive.readonly` can read all of the author's Drive, not just the reference
  folder. The credential lives only in Kaggle Secrets; never commit it to
  a public notebook/dataset, and revoke at myaccount.google.com/permissions
  if it ever leaks.
- Keep the Kaggle notebook private.
