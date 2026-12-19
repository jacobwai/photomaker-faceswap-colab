# Operating model — continuation from 19 Dec 2026

Set by the project owner on 19 Dec 2026 for continuing this project.
This replaces the earlier routing recorded in `CHAT_MEMORY.md`
(Copilot verification / Gemini QA) for new work. `CHAT_MEMORY.md`
remains the historical decision log.

## Roles

| Role | Who | Notes |
| --- | --- | --- |
| Main coder | Microsoft Copilot on GPT-6.2 Sol | Writes the code / notebook changes for each task. Cloud browser only. Owner confirmed 19 Dec 2026: use GPT-6.2 Sol (in this Copilot UI the model choice and the "Think deeper" mode are mutually exclusive, so Sol is the selection, not Think deeper). Verify the selector reads GPT-6.2 Sol before sending each packet; a new chat can reset it to Auto. |
| QA | Claude | Reviews Copilot's output before it is accepted. Free plan, used sparingly. |
| Backup QA | DeepSeek-Coder | Only when Claude's free quota is used up. Record in the QA note which reviewer actually ran. |
| Orchestration | Muse | Framing, memory, verification against the repo, execution, Drive/GitHub handling, and reporting. Muse does not silently rewrite Copilot's code: provenance (what Copilot wrote, what QA required, what Muse patched) is stated plainly. |

## Where code runs

| Workload | Host | Input / output |
| --- | --- | --- |
| GPU or TPU required (PhotoMaker T4 generation; diffusion face-swap on TPU) | Google Colab | Drive: inputs under `MyDrive/photomaker-reference/`; outputs written back to Drive |
| CPU code (inswapper still image and video) | Microsoft Copilot if it can actually execute it; otherwise Colab | Output paths are Google Drive paths (see below) |

"Copilot can execute it" means all of: run Python with
`insightface`, `onnxruntime`, `opencv`, `ffmpeg`; read the reference
and target inputs; and write the output plus JSON sidecar to the Drive
output folder. Writing code in chat is not execution. If any part is
unavailable, that is recorded and the fallback is used — the run is
not described as Copilot-run.

### Binding constraint: Colab free tier and face-swap

Colab already disconnected this project's runtime for "executing code
that is disallowed in our free-of-charge tier" when the face-swap
notebook was run there (see README). So the Colab fallback for CPU
face-swap code is **not** automatic: repeating flagged execution can
further restrict the account. Before any CPU face-swap run in Colab,
the owner decides explicitly (for example paid compute, an appeal, or
accepting the risk). The previously proven route — local CPU execution
with outputs uploaded to Drive `face-swap-output/` — remains available
as an alternative if the owner chooses it. PhotoMaker GPU generation
in Colab is unaffected by this constraint.

## Canonical Drive paths

- References: `MyDrive/photomaker-reference/face/` (check the actual
  file count before every run; it has changed before)
- Body-reference folders and prompt files:
  `MyDrive/photomaker-reference/` (`input_prompt.md`,
  `input_negative.md`)
- Still-image target: `MyDrive/photomaker-reference/target.jpg`
  (filename case matters; `Target.JPG` is a different file)
- Face-swap outputs: `MyDrive/face-swap-output/` (timestamped PNG/MP4
  plus JSON sidecar)
- PhotoMaker output: written back to Drive by the notebook

No test data, reference photos, targets, or generated results are
committed to this repository.

## Where the project left off (19 Dec 2026, commit `074380f`)

Done and published: PhotoMaker notebook (single seed-42 B-realism
default, file prompts, IP-Adapter ON), modular face-swap package,
still-image CPU inswapper, video extension with audio passthrough,
documentation and `CHAT_MEMORY.md`. 25 files, public repo.

Open items, in the order they were left:

1. **Video CPU optimisation** — per-frame detection is slow
   (seconds per frame at 640px detection). Identified but not done:
   smaller detection size, detection-only InsightFace modules, and
   avoiding the extra full detection pass used for similarity sampling.
2. **Diffusion/TPU path untested** — the SDXL inpainting + IP-Adapter
   Plus Face engine has never smoke-tested on TPU; gates must be
   confirmed before any run.
3. Kaggle route paused (account withdrawn); do not build on it.

Reruns of face-swap targets happen only when the owner asks; no
automatic Drive watch (owner decision, 19 Dec 2026).
