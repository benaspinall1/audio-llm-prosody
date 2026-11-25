"""Counterfactual prosody fine-tuning of Qwen2.5-Omni-3B (proposal section 3.2).

- ``prosody``: pitch, energy and duration features, pitch flattening, pitch transplants (Praat).
- ``prepare``: writes the ``pitch_flat_v1`` and ``transplant_v1`` variants and the speaker stats.
- ``data``: training items from the split files, lexically matched batches.
- ``model``: LoRA on the language model plus the prosody token adapter.
- ``train``: SFT, then flip-consistency DPO.
- ``backend``: a fine-tuned checkpoint as a backend for ``python -m baselines``.
- ``score``: macro-F1 and flip rate for prediction files.
- ``plots``: training curves, validation progress and test charts for a run.

See docs/finetuning.md.
"""

FLAT_VARIANT = "pitch_flat_v1"
TRANSPLANT_VARIANT = "transplant_v1"
