import json
import tempfile
import unittest
from pathlib import Path

from baselines import CONDITIONS
from baselines.data import AudioReference, BaselineExample, ContextUtterance
from baselines.prompts import (ConfigError, build_request, build_user_prompt, load_config,
                               prompt_template_sha256, validate_config)
from tests.baseline_helpers import NATIVE_LABELS, synthetic_examples

CONFIG = Path(__file__).resolve().parents[1] / "baselines" / "configs" / "fixture_v1.json"
HCRC_CONFIG = CONFIG.with_name("hcrc_native_proposed_v1.json")


def _fake_audio(example, config):
    from baselines.audio_input import AudioInput
    return AudioInput(b"RIFF", 16000, 1, 1, 0.0, 1.0, "test", 0)


def _example(target_text="TARGET_TEXT_SENTINEL", n_context=4):
    context = tuple(ContextUtterance(f"c{i}", "A" if i % 2 else "B", f"CONTEXT_{i}_SENTINEL",
                                     float(i), i + 0.5, "before") for i in range(n_context))
    context += (ContextUtterance("f1", "A", "FOLLOWING_SENTINEL", 9.0, 9.5, "after"),)
    return BaselineExample("s1", "fixture", "corpus", "conv", "t1", "B", target_text, 5.0, 5.5,
                           context, AudioReference(None, None, None, None, None, 0.0, None))


class PromptMatrixTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(CONFIG)

    def test_four_condition_matrix(self):
        example = _example()
        prompts = {c: build_request(example, c, self.config, audio_loader=_fake_audio) for c in CONDITIONS}
        for condition, request in prompts.items():
            text = request.system_prompt + request.user_prompt
            self.assertEqual("TARGET_TEXT_SENTINEL" in text, condition.startswith("text_"), condition)
            self.assertEqual("CONTEXT_3_SENTINEL" in text, condition.endswith("_context"), condition)
            self.assertEqual(request.audio is not None, condition.startswith("audio_"), condition)
            self.assertNotIn("FOLLOWING_SENTINEL", text)
            self.assertNotIn("s1", text)  # sample ID routes only
        # Context conditions show the same preceding text.
        self.assertEqual(prompts["text_context"].user_prompt.split("\n\n")[2],
                         prompts["audio_context"].user_prompt.split("\n\n")[2])

    def test_common_labels_and_output_format(self):
        example = _example()
        prompts = [build_user_prompt(example, c, self.config).split("\n\n") for c in CONDITIONS]
        self.assertTrue(all(p[:2] == prompts[0][:2] and p[-1] == prompts[0][-1] for p in prompts))
        self.assertIn('{"label": "<label>"}', prompts[0][-1])
        for name in self.config["label_policy"]["labels"]:
            self.assertIn(f"- {name}:", prompts[0][1])

    def test_context_runs_are_shown_whole_in_order(self):
        prompt = build_user_prompt(_example(n_context=5), "text_context", self.config)
        block = prompt.split("\n\n")[2]
        self.assertIn("up to 8 words", block)
        positions = [block.index(f"CONTEXT_{i}_SENTINEL") for i in range(5)]
        self.assertEqual(positions, sorted(positions))
        empty = build_user_prompt(_example(n_context=0), "audio_context", self.config)
        self.assertIn("none (the target is at the start", empty)
        no_context = dict(self.config, context_policy=dict(self.config["context_policy"], before=0))
        self.assertNotIn("CONTEXT_0_SENTINEL", build_user_prompt(_example(), "text_context", no_context))

    def test_target_text_in_audio_condition_is_never_present_even_when_quoted(self):
        example = _example(target_text='he said "TT_SENTINEL"')
        for condition in ("audio_only", "audio_context"):
            request = build_request(example, condition, self.config, audio_loader=_fake_audio)
            self.assertNotIn("TT_SENTINEL", json.dumps(request.describe()))

    def test_config_validation(self):
        bad = dict(self.config, context_policy=dict(self.config["context_policy"], after=1))
        with self.assertRaisesRegex(ConfigError, "following context"):
            validate_config(bad)
        bad = dict(self.config, prompt_version="other")
        with self.assertRaises(ConfigError):
            validate_config(bad)
        validate_config(load_config(HCRC_CONFIG))
        self.assertNotIn("uncodable", load_config(HCRC_CONFIG)["label_policy"]["labels"])

    def test_template_hash_is_stable_and_input_independent(self):
        self.assertEqual(prompt_template_sha256(self.config), prompt_template_sha256(load_config(CONFIG)))


class TrueLabelLeakageTests(unittest.TestCase):
    """The export's tag-bearing clip id and folder must never reach a request."""

    def test_no_true_label_or_path_leakage_through_real_export(self):
        config = load_config(CONFIG)
        with tempfile.TemporaryDirectory() as tmp:
            examples, _ = synthetic_examples(tmp, root="TRUE_LABEL_DIR_SENTINEL")
            for example in examples.values():
                for condition in CONDITIONS:
                    request = build_request(example, condition, config)
                    text = json.dumps(request.describe())
                    self.assertNotIn("SENTINEL", text)
                    self.assertFalse(set(NATIVE_LABELS) & set(text.replace('"', " ").split()), text)
                    self.assertNotIn("/target/0", text)
                    self.assertNotIn(tmp.replace("\\", "/"), text.replace("\\\\", "/"))

    def test_audio_conditions_never_contain_target_words_from_the_window(self):
        # The exported "before" window text ends with the target words; the prompt must not.
        config = load_config(CONFIG)
        with tempfile.TemporaryDirectory() as tmp:
            examples, _ = synthetic_examples(tmp)
            for condition in ("audio_only", "audio_context"):
                request = build_request(examples["target/yes"], condition, config)
                self.assertNotIn('"yes"', request.user_prompt)
                self.assertNotIn(" yes", request.user_prompt)
            self.assertIn('A: "are you"', build_request(examples["target/yes"], "audio_context",
                                                         config).user_prompt)


if __name__ == "__main__":
    unittest.main()
