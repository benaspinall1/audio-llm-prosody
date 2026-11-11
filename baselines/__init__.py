"""Zero-shot baselines: four prompt conditions over the data loader's exported instances.

Prompts are built from a fixed list of example fields. True labels are not
loaded into baseline examples. See docs/zero_shot_baselines.md.
"""

CONDITIONS = ("text_only", "text_context", "audio_only", "audio_context")
