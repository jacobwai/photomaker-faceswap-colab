# photomaker-faceswap-colab

PhotoMaker V2 + Juggernaut XL Colab notebook and a modular InsightFace
face-swap pipeline (still image and video), with documentation.

No test data, reference photos, targets, or generated results are included
in this repository — bring your own inputs.

## What's here

| Path | What |
| --- | --- |
| `notebooks/photomaker_juggernaut_xl_colab_ipadapter.ipynb` | Main PhotoMaker notebook (Colab, T4 GPU) |
| `notebooks/faceswap_tpu.ipynb` | Face-swap notebook (Colab; see free-tier warning below) |
| `faceswap/` | Modular face-swap package used by the notebook and local scripts |
| `scripts/run_local.py` | Still-image face swap on local CPU |
| `scripts/run_video.py` | Video face swap on local CPU (audio preserved) |
| `docs/` | Verification notes, realism prompts, IP-Adapter review, Kaggle notes |
| `CHAT_MEMORY.md` | Decision log for how this project evolved (no test data/results) |

## PhotoMaker notebook

Identity-preserving generation with PhotoMaker V2 on Juggernaut XL.

- **Default run:** one image, seed 42, waist-up 832×1024, 35 steps,
  CFG 5.0, Euler, `start_merge_step` 10 — the "B realism" settings chosen
  to avoid the plastic, beauty-render look of the original full-body
  studio setup (see `docs/realism_prompts.md`).
- **Prompts are file-based by default** (`PROMPT_SOURCE = "file"`):
  `input_prompt.md` / `input_negative.md` in your Drive reference folder.
  The loader joins fenced blocks (```` ```text ```` / ```` ```markdown ```` /
  ```` ```md ````) in order and ignores notes outside the fences; with no
  fence it uses the whole file. Keep the PhotoMaker trigger (`woman img`
  or `man img`) in the prompt.
- **IP-Adapter body references are ON by default** (scale 0.5): the first
  image from each non-face body folder (`chest`, `abdomen_waist`,
  `buttocks`, `back`, `arms`, `legs`, `hands`, `feet`, `hair`) is tiled
  into a contact sheet and passed as `ip_adapter_image`. Put
  `ip-adapter off` anywhere in the prompt to disable it for one run; the
  phrase is stripped before generation. Expect body/clothing influence
  from the tiles to compete with the text prompt, especially when folders
  are sparse.
- Optional guarded cells: B-settings 4-seed contact sheet, single image
  at the original settings, and an IP-Adapter ON-vs-OFF paired comparison.
  Run All executes only the default single image.

Inputs live in Google Drive under `MyDrive/photomaker-reference/`
(`face/` for identity references, body folders as above, prompt files);
outputs are written back to Drive.

## Face-swap pipeline

Modular package in `faceswap/`:

- `config.py` — settings, model sources (hash-checked), consent/research
  gates. `validate()` refuses to run until the gates are confirmed.
- `device.py` — explicit backend (`torchtpu`, legacy `xla`, or `cpu`),
  strict version checks, physical TPU probe. No CUDA anywhere.
- `drive_io.py` — Drive mounting, image/prompt loading (same fenced-parts
  convention), timestamped saving with JSON sidecar.
- `face_detect.py` — InsightFace SCRFD detection (CPU/ONNX).
- `face_embed.py` — ArcFace identity centroid from reference photos.
- `swap_engine.py` — two engines behind one interface:
  - **Diffusion (TPU):** SDXL inpainting + IP-Adapter Plus Face, prompt
    length-checked against both SDXL tokenizers (rejects overflow rather
    than truncating).
  - **Inswapper (CPU):** direct InsightFace `inswapper_128.onnx` swap
    from the ArcFace embedding and landmarks. No text conditioning —
    prompt, CFG, steps and seed do not affect it, and it is deterministic.
- `blend.py` — canvas framing, mask, colour match, single composite.
- `safety.py` — prompt/image guards and approved-input check.
- `pipeline.py` — scan → frame → swap → blend → verify → save.
- `video.py` — per-frame video extension: tracks the main face across
  frames, passes no-face frames through untouched, samples identity
  similarity about once a second, and muxes the original audio back with
  ffmpeg.

### Inputs and outputs (still image)

- Reference faces: one face per photo, same person, in the reference
  folder (default `data/photomaker-reference/face/` locally,
  `MyDrive/photomaker-reference/face/` in Colab).
- Target image (default `target.jpg` next to the reference folder).
- Optional prompt files for the diffusion engine; missing files fall back
  to built-in clothed-portrait defaults. The inswapper engine ignores text.
- Output: timestamped PNG plus a JSON sidecar (engine, seed, settings,
  references used, similarity before/after) in the output folder.

### Run locally (CPU inswapper)

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install insightface onnxruntime opencv-python-headless pillow numpy
# place references in data/photomaker-reference/face/ and data/photomaker-reference/target.jpg
FACESWAP_CONSENT=1 FACESWAP_RESEARCH=1 python scripts/run_local.py
```

Paths are configurable via `FACESWAP_REFERENCE_DIR`, `FACESWAP_PROMPT_DIR`,
`FACESWAP_TARGET`, `FACESWAP_OUTPUT_DIR`, `FACESWAP_MODEL_DIR`.
Models (`buffalo_l`, `inswapper_128.onnx`) download automatically into the
model dir and are SHA-256 checked.

### Run a video

```bash
FACESWAP_CONSENT=1 FACESWAP_RESEARCH=1 python scripts/run_video.py clip.mp4
# options: -o out.mp4, --max-seconds N
```

Per-frame CPU detection is slow (seconds per frame at 640px detection);
short clips or `--max-seconds` first.

### Run in Colab

Upload `notebooks/faceswap_tpu.ipynb` to Drive and open it in Colab.
Order: setup cell → Runtime > Restart session → module cells → mount
Drive → config cell → run-single cell. The notebook ships with the
consent and non-commercial-research gates set to `False` — confirm them
yourself for your own inputs before running.

> **Colab free-tier warning:** Colab disconnected this project's runtime
> for "executing code that is disallowed in our free-of-charge tier" when
> the face-swap notebook was run there. Repeating flagged execution can
> further restrict an account. The local CPU route above is the reliable
> path for the inswapper engine; paid compute or an appeal are the Colab
> alternatives.

## Kaggle route (paused)

Notes on linking Kaggle with Colab / Google Drive are in `docs/`
(`kaggle_colab_link.md`, `kaggle_drive_bridge.md`,
`kaggle_drive_oauth_setup.md`, `kaggle_drive_oauth.py`). The chosen
direction was Drive API OAuth inside Kaggle, but the route is paused:
phone verification could not be completed and the account was withdrawn.
Kaggle also cannot mount Drive like Colab, and its GPU/TPU quota does not
transfer to Colab. Treat those docs as prepared-but-unproven.

## Licences and responsible use

- **InsightFace model packs (`buffalo_l`, `inswapper_128.onnx`) are for
  non-commercial research only.** Inswapper licensing is via InsightFace.
- SDXL inpainting weights: OpenRAIL++-M. IP-Adapter: Apache-2.0.
  PhotoMaker and Juggernaut XL carry their own model licences — check
  them before any commercial use.
- Only swap faces of people who have consented to that use. Outputs are
  labelled AI-generated in PNG metadata (and optionally visibly).
- This repository contains source code and documentation only: no test
  data, no reference/target images, and no generated results.
