# Copilot verification (GPT-6.2 Sol, 17 Dec 2026)

Verdict: FAIL as submitted (Claude-generated faceswap_tpu.ipynb + modules).
Chat: <link removed>

Must-fix findings, all patched in this copy before Gemini/Drive step:
1. Installed vs executed backend not tied; XLA probe could accept CPU. -> Explicit backend="torchtpu" matching setup cell, strict pin checks (raise, incl. torchvision/accelerate/safetensors/onnxruntime presence), physical TPU BF16 matmul probe, xr.device_type()=="TPU" for XLA, compile=False eager first, pip check, pipeline import inside try.
2. Long-prompt code reused tokenizer-1 IDs for both SDXL encoders. -> Removed _chunks/_encode; fenced parts joined in order, both tokenizers checked, overflow rejected, prompt/negative_prompt passed directly.
3. ArcFace conditioning vs verification confused; SWAP_OK ungated. -> checked_embedding validation, all_sources recorded, min_output_similarity floor required and after>before gate before save.
4. Double composite via padding_mask_crop + custom blend. -> padding_mask_crop=None, hard mask to pipeline, pipeline soft-mask composite once. Removed force_upcast=False override.
5. Licence/safety not enforced; ImageGate fail-open. -> noncommercial_research_confirmed + approved_inputs required, require_approved(target), moderation fail-closed on missing/invalid nsfw score. Inswapper provider + (5,2) landmark checks added.

Not done / still unproven: no TPU smoke test yet (Colab GPU quota exhausted; TPU v5e-1 selectable), joint dependency resolution on Colab unverified, similarity floor needs calibration on labelled fixtures, InsightFace/SDXL/IP-Adapter licence review before commercial use.
