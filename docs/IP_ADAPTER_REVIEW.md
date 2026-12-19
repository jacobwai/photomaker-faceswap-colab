# IP-Adapter zip review — 17 Dec 2026

Source: newest `photomaker_colab_package.zip` in MyDrive/photomaker-reference/
(modified 17 Dec 2026 05:08 CST, 14,185 bytes; an older same-name zip from
04:35 also sits in that folder). Downloaded and unpacked under
`incoming-20261217/`; nothing in the zip was executed.

## What the zip changes
- Adds an explicit prompt switch: `ip-adapter on` anywhere in the prompt
  (case-insensitive) sets `USE_IP_ADAPTER_BODY_REFS = True`; default prompt
  has no phrase, so OFF by default. The phrase is stripped before generation.
- ON branch in GENERATE: first image from each non-face body folder
  (chest, abdomen_waist, buttocks, back, arms, legs, hands, feet, hair) is
  tiled into a 256px contact sheet, passed as `ip_adapter_image`;
  `h94/IP-Adapter` `sdxl_models/ip-adapter_sdxl_vit-h.bin` with
  `image_encoder_folder="models/image_encoder"` (correct ViT-H pairing;
  `ip-adapter_sdxl.bin` would need the ViT-bigG encoder), scale 0.5.
  Fails loudly if no body-folder images exist. OFF path unchanged.
- INSTRUCTIONS.md updated to match, clothed/tasteful default retained.

## Issues found
1. **File-based prompts removed in the zip notebook.** `input_prompt` is
   hardcoded again; the `input_prompt.md` / `input_negative.md` loader the author
   asked for is gone. Not incorporated — our copies keep the loader
   (main notebook) / deliberate embedded defaults (test notebooks).
   Relatedly, the switch must be evaluated *after* the prompt file loads;
   in the zip it sits after a hardcoded prompt, so copying that placement
   verbatim into the file-based notebook would read the default, not the file.
2. **README.md is stale**: still says body folders are "counted only
   (IP-Adapter disabled)".
3. **COLAB_BROWSER_EDIT.md targets a notebook not in the author's Drive**
   (`<drive-id>` returned 404 via Drive), so that
   live edit could not be applied or verified there.
4. Contact-sheet IP-Adapter input dilutes each body part (9 tiles shrunk
   into one encoder image) and scale 0.5 is moderate; expect body/clothing
   influence rather than precise anatomy, and possible likeness drop when ON.
   Untested on GPU — compile-checked only, per the edit note's own caution.

## Incorporated locally (compile-checked, not run)
- `photomaker/photomaker_juggernaut_xl_colab_ipadapter.ipynb`
  — main notebook + switch/branch, file-based prompts preserved, flag
  evaluated after prompt load.
- `photomaker/photomaker_b_4seeds_ipadapter.ipynb`
  — B-4seeds copy + switch evaluated from `SHORT_PROMPT` in the test cell;
  default prompt has no phrase, so OFF and B results stay comparable.
- Switch logic verified: default False, `ip-adapter on` True,
  `IP-ADAPTER ON` True. Both notebooks compile (all code cells).
- The B-4seeds run already in progress in Colab uses the pre-IP-Adapter
  upload and is unaffected.
