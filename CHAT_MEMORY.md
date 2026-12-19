# Chat memory — PhotoMaker + face-swap side chat

Decision log for the working session that produced this repository,
16–19 Dec 2026. Chronology and decisions only: no test data, no test
results, no image descriptions, no prompt-file contents.

## PhotoMaker setup (16–17 Dec)

- Starting point: a PhotoMaker V2 + Juggernaut XL Colab notebook built by
  another AI agent, identity references in a Google Drive folder
  (`photomaker-reference/face/` plus body-part folders), Tesla T4 runtime.
- Prompts were made file-based at the owner's instruction:
  `input_prompt.md` / `input_negative.md` in the reference folder
  (Markdown, not `.txt`), so scenes change by editing files, not code.
- Working rules set early: use only the owner's Google account; never
  terminate another active Colab GPU session without the owner's explicit
  decision; work directly in the main notebook rather than maintaining
  separate test notebooks; state provenance plainly (what was changed, by
  whom, on whose instruction).
- Multi-model routing for the project: deep reasoning through Microsoft
  Copilot (GPT-6.2 Sol) in the cloud browser, Claude as sparing QA,
  Gemini as QA when Claude quota runs out, Qwen/DeepSeek-Coder as
  backups; framing, memory, verification and execution stay with the
  orchestrating assistant. Copilot and Gemini are cloud-browser only.

## Realism work (17 Dec)

- Problem: outputs looked plastic — beauty-render wording, full-body
  framing leaving too few face pixels, CFG slightly overcooked.
- Direction agreed: waist-up framing, real camera situation (one window,
  overcast light, imperfect background, fabric wrinkles), visible skin
  imperfections, minimal makeup, lower CFG, avoid "flawless / perfect /
  ultra detailed / masterpiece" wording, keep the PhotoMaker trigger.
  Written up in `docs/realism_prompts.md`.
- A/B/C/D variants were compared in the main-code lineage; the closer
  real-skin variant ("B settings": waist-up 832×1024, 35 steps, CFG 5.0,
  Euler, `start_merge_step` 10) became the basis for the default, with a
  shortened prompt after long prompts hit CLIP token truncation and
  drifted off-pose.
- Owner's final default decision: **single image** (not a seed grid),
  seed 42, B realism settings, **prompt from file by default**
  (`PROMPT_SOURCE = "file"`; shortened built-in prompt remains an option).
  Multi-seed and old-settings runs stay as optional guarded cells.

## IP-Adapter body references (17 Dec)

- A zip package arrived in the reference folder adding IP-Adapter body
  references; it was reviewed before incorporation
  (`docs/IP_ADAPTER_REVIEW.md`). Findings: the zip dropped file-based
  prompts (regression, not incorporated), its switch placement needed
  moving after prompt-file loading, and its docs were stale.
- Incorporated into the main notebook: first image from each non-face
  body folder tiled into a contact sheet, `h94/IP-Adapter` SDXL weights,
  scale 0.5, explicit prompt switch phrase stripped before generation.
- Bug found and fixed: loading IP-Adapter after enabling attention
  slicing crashed in diffusers (`SlicedAttnProcessor` missing
  `slice_size`); fix disables attention slicing immediately before every
  `load_ip_adapter` call.
- Owner liked the ON effect and set **IP-Adapter ON as the default** for
  the single image; `ip-adapter off` in the prompt disables it per run.
- MD-parts prompt loader added from the owner's example and extended to
  both prompt files: fenced blocks joined in order, notes outside fences
  ignored, whole file when unfenced, whitespace collapsed, missing/empty
  file falls back to a default.

## Kaggle exploration (17 Dec)

- Explored Kaggle for extra GPU/TPU quota, including whether multiple
  accounts were viable (conclusion: one account per real person; persona
  accounts would breach Kaggle's rules).
- An account was created with Google sign-in. Direction was corrected by
  the owner: not Colab using Kaggle, but **Kaggle using Google Drive
  data**. Kaggle cannot mount Drive like Colab; routes prepared were a
  private Kaggle Dataset sync or Drive API OAuth inside Kaggle
  (`docs/kaggle_drive_bridge.md`, `docs/kaggle_drive_oauth.py`,
  `docs/kaggle_drive_oauth_setup.md`). Owner chose Drive API OAuth.
- Phone verification could not be completed; the owner then intentionally
  submitted account withdrawal, and the account was deleted by Kaggle
  Support. **Kaggle route paused**; prepared OAuth code kept for a future
  account. Do not build on the deleted account.
- Free TPU/GPU research summary: Colab free tier (dynamic unpublished
  quotas), Kaggle notebooks (verification-gated), Google TPU Research
  Cloud (application-based), Modal starter credits, Hugging Face ZeroGPU.
  PhotoMaker/Juggernaut XL is CUDA/PyTorch, so TPU use needs a torch_xla
  port with doubtful IP-Adapter support.

## Face-swap pipeline build (17 Dec)

- Owner's instruction: Claude generates modular TPU face-swap scripts,
  Copilot verifies, Gemini saves the notebook to Drive for Colab.
- Claude produced the modular package (`config`, `device`, `drive_io`,
  `face_detect`, `face_embed`, `blend`, `swap_engine`, `pipeline`,
  `safety`) and notebook; diffusion engine on TPU, inswapper CPU-only.
- Copilot verification verdict: **FAIL as submitted**, with must-fixes
  (full record in `docs/COPILOT_VERIFICATION.md`): strict backend/device
  probing so CPU cannot pose as TPU; prompt encoding checked against
  both SDXL tokenizers with overflow rejected; identity embeddings
  validated with a real output acceptance gate; single composite instead
  of double overlay; consent/research/approved-input gates and
  fail-closed moderation; hash-checked model downloads.
- Must-fix patches were applied locally before the next step; notebook
  module cells were re-synced from the patched modules.
- Gemini could not save directly to Drive or export to Colab from chat,
  so the patched notebook was uploaded to Drive via the Drive connector
  instead. Same destination, different hand.

## Colab quota and runtime saga (17–19 Dec)

- Colab repeatedly refused GPU and TPU connections with usage-limits
  messages while the paid compute balance was zero; no purchase was made.
  A mistaken claim about available compute units was checked against the
  signup page and corrected.
- PhotoMaker's default single image eventually ran on T4 after quota
  recovered; the face-swap TPU connect was left until the next day at the
  owner's decision, with a reminder scheduled rather than any automatic
  connection.
- v5e-1 TPU later connected, but before any smoke test the owner pivoted
  the design: **direct CPU inswapper, without text** — prompts do not
  affect that engine, and missing prompt files fall back to defaults.
- Owner confirmed the config gates for his own run (consent,
  non-commercial research, approved target input, similarity floor) and
  instructed that the prompt safety check be commented out, then also the
  NSFW image gate and the identity gate. Those checks remain in the code
  as comments with the instruction noted; similarity is still computed
  and logged. For publication the notebook gates were reset to `False`
  so public users confirm for themselves.
- Backend fixes followed the CPU pivot: setup/config backend set to
  `cpu`, and the CPU setup branch fixed to skip installing the TPU
  `torch_xla` stack. The NSFW gate constructor was also commented out
  locally so it no longer loads a model whose checks are disabled.
- When the smoke test was finally run in Colab, Colab disconnected the
  runtime for executing code disallowed in the free-of-charge tier, and
  the Drive mount failed. Decision: do not reconnect and repeat flagged
  execution; run outside Colab instead.

## Local CPU route and video extension (19 Dec)

- The inswapper pipeline was run locally on CPU: inputs downloaded from
  Drive, dependencies installed in a venv, outputs uploaded back to a
  Drive output folder. Filename case mattered (`Target.JPG` vs
  `target.jpg` are different files); the owner supplied successive
  targets and asked for manual reruns each time.
- Owner explicitly declined an automatic Drive watch: reruns happen only
  when he asks.
- The still-image script was then extended to video
  (`faceswap/video.py`, `scripts/run_video.py`): per-frame detection and
  swap with main-face tracking, no-face frames passed through, identity
  similarity sampled periodically, original audio muxed back with
  ffmpeg, JSON stats sidecar. Known limitation: per-frame CPU detection
  is slow; optimisation (smaller detection size, detection-only modules)
  was identified but not yet done.
- Finally, the owner asked for everything — source code and
  documentation — to be published to a new public GitHub project, with
  this chat memory included and test data/results excluded.
