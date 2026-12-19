# Next task brief — for Microsoft Copilot (main coder, GPT-6.2 Sol)

Prepared 19 Dec 2026. Repository:
https://github.com/jacobwai/photomaker-faceswap-colab (public, `main`,
commit `074380f`). Read `README.md`, `CHAT_MEMORY.md` and
`docs/OPERATING_MODEL.md` first. QA after Copilot: Claude, or
DeepSeek-Coder only if Claude's free quota is used up.

## Task: optimise CPU video face-swap without changing its output contract

This is the first open item where the project left off. Current state:

- `faceswap/video.py` swaps per frame: `FaceDetector.detect()` on every
  frame, main-face tracking (largest + proximity), no-face frames pass
  through, similarity sampled about once a second via a **second full
  detection pass** on the swapped frame, original audio muxed back
  with ffmpeg, JSON stats sidecar.
- `faceswap/face_detect.py` loads buffalo_l with
  `allowed_modules=["detection", "recognition", "genderage"]` and
  `det_size=(640, 640)` for every use: reference identity building,
  still-image target, and every video frame.
- Known limitation recorded at handover: per-frame CPU detection is
  slow (seconds per frame at 640px). Identified, not done: smaller
  detection size, detection-only modules, cheaper similarity sampling.

## Deliver

1. A concrete optimisation design with expected speed-up per change and
   its accuracy risk, ranked. Candidates to evaluate (not mandates):
   configurable `det_size` for video frames vs reference/still use;
   splitting detector profiles so per-frame work loads only the modules
   it needs (note: identity building needs recognition + the age check
   in `single_face`; inswapper needs bbox + landmarks; similarity
   sampling needs recognition); removing or cheapening the second
   detection pass; detection downscaling with bbox/kps rescaling;
   ONNX Runtime session options / thread tuning.
2. The code changes themselves, as complete replacement files or a
   unified diff against commit `074380f`, touching only the modules
   that need it (`face_detect.py`, `video.py`, `config.py`,
   `scripts/run_video.py`, README as needed).
3. A benchmark method that needs no test data in the repo (for example
   a synthetic clip generated locally), reporting seconds/frame before
   and after on the same machine, plus frames swapped / no-face counts
   and similarity mean so a speed-up that silently drops faces is
   visible.

## Constraints — do not weaken

- Output contract unchanged: same CLI, audio passthrough, JSON sidecar
  fields (additions allowed, removals/renames not), no-face frames
  pass through untouched, main-face tracking behaviour preserved.
- Consent / non-commercial-research gates, approved-input check,
  reference single-face and age checks, hash-checked model downloads,
  and AI-generated labelling stay exactly as they are.
- Still-image path (`scripts/run_local.py`, `pipeline.py`) must not
  regress; if detector profiles split, the still path keeps full
  detection + recognition + genderage at 640px unless you justify a
  change and flag it explicitly for QA.
- No test data, reference/target images, or generated results in the
  repo. No personal paths, emails, or Drive IDs in code or docs.
- CPU execution route and Drive output paths follow
  `docs/OPERATING_MODEL.md`, including the Colab free-tier face-swap
  warning: do not design a step that reruns flagged face-swap
  execution in free-tier Colab.
- State provenance in your reply: which files you changed and why, so
  QA (Claude, or DeepSeek-Coder if Claude quota is exhausted) can
  review the diff rather than a summary.

## Acceptance checks (Muse verifies locally before accepting)

- All modules compile; notebooks still parse.
- Synthetic-clip benchmark runs end to end: frames in = frames out,
  audio preserved when present, sidecar written.
- Before/after seconds-per-frame reported from the same machine;
  swapped/no-face counts and similarity mean do not materially worsen.
- QA verdict recorded (reviewer named; must-fixes applied or the
  change is not accepted).
