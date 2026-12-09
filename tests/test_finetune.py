import importlib.util
import io
import json
import math
import tempfile
import unittest
import wave
from pathlib import Path

from baselines.__main__ import main as baselines_main
from baselines.data import with_variant
from baselines.runner import parse_prediction
from finetune import TRANSPLANT_VARIANT
from finetune.data import TrainItem, make_batches, move_from_sample_id, pair_partners, speaker_key
from finetune.model import N_PROSODY_TOKENS, PROSODY_TOKEN, build_messages, response_text
from finetune.score import flip_metrics, macro_f1, metrics
from tests.baseline_helpers import synthetic_examples

HAS_PRAAT = all(importlib.util.find_spec(m) for m in ("numpy", "parselmouth"))


def record(move, word, label):
    conversation = move.split(".")[0]
    return {"move": move, "word": word, "true_label": label, "conversation_id": conversation,
            "sample_id": f"{label}/{move}/target/0"}


class Example:
    def __init__(self, target_id):
        self.target_id = target_id


def item(group, word, label, kind="original"):
    return TrainItem(Example(group), label, word, group, kind)


class PairingTests(unittest.TestCase):
    def test_partner_has_the_same_word_and_another_label(self):
        records = [record("q1ec1.f.move.1", "okay", "acknowledge"),
                   record("q1ec1.f.move.2", "okay", "align"),
                   record("q1ec1.g.move.3", "okay", "align"),
                   record("q2ec1.f.move.4", "yeah", "reply_y")]
        pairs = pair_partners(records)
        self.assertNotIn("q2ec1.f.move.4", pairs)  # "yeah" has one label here
        partner, pairing = pairs["q1ec1.f.move.1"]
        self.assertEqual((partner["word"], partner["true_label"]), ("okay", "align"))
        self.assertEqual((partner["move"], pairing), ("q1ec1.f.move.2", "same_speaker"))
        partner, pairing = pairs["q1ec1.g.move.3"]
        self.assertEqual((partner["move"], pairing), ("q1ec1.f.move.1", "same_conversation"))

    def test_uncodable_is_never_paired(self):
        records = [record("q1ec1.f.move.1", "okay", "acknowledge"),
                   record("q1ec1.f.move.2", "okay", "uncodable")]
        self.assertEqual(pair_partners(records), {})

    def test_pairing_is_deterministic(self):
        records = [record(f"q1ec{i % 3 + 1}.f.move.{i}", "okay", ["acknowledge", "align", "ready"][i % 3])
                   for i in range(30)]
        self.assertEqual(pair_partners(records, seed=1), pair_partners(records, seed=1))


class BatchTests(unittest.TestCase):
    def items(self):
        out = []
        for i in range(12):
            word = "okay" if i < 8 else "yeah"
            out.append(item(f"m{i}", word, "acknowledge" if i % 2 else "align"))
            if i % 3 == 0:
                out.append(item(f"m{i}", word, "ready", "twin"))
        return out

    def test_matched_batches_hold_one_word_and_keep_twins_together(self):
        items = self.items()
        batches = make_batches(items, 4, seed=3)
        self.assertEqual(sorted(id(i) for b in batches for i in b), sorted(id(i) for i in items))
        for batch in batches:
            self.assertEqual(len({i.word for i in batch}), 1)
            self.assertLessEqual(len(batch), 4)
        where = {(i.group, i.kind): n for n, b in enumerate(batches) for i in b}
        for (group, kind), n in where.items():
            if kind == "twin":
                self.assertEqual(where[(group, "original")], n)

    def test_unmatched_batches_still_keep_twins_together(self):
        batches = make_batches(self.items(), 4, matched=False, seed=3)
        where = {(i.group, i.kind): n for n, b in enumerate(batches) for i in b}
        for (group, kind), n in where.items():
            if kind == "twin":
                self.assertEqual(where[(group, "original")], n)

    def test_batch_order_depends_on_seed(self):
        a = [[i.group for i in b] for b in make_batches(self.items(), 4, seed=1)]
        b = [[i.group for i in b] for b in make_batches(self.items(), 4, seed=1)]
        self.assertEqual(a, b)
        with self.assertRaises(ValueError):
            make_batches(self.items(), 1)


class BalancedBatchTests(unittest.TestCase):
    def items(self):
        """'okay': 18 acknowledge, 3 align, 3 check groups; 'mm': 5 uncodable only. Every 4th has a twin."""
        out = []
        tags = ["acknowledge"] * 18 + ["align"] * 3 + ["check"] * 3
        for i, tag in enumerate(tags):
            out.append(item(f"k{i}", "okay", tag))
            if i % 4 == 0:
                out.append(item(f"k{i}", "okay", "align" if tag != "align" else "acknowledge", "twin"))
        out += [item(f"u{i}", "mm", "uncodable") for i in range(5)]
        return out

    @staticmethod
    def original_tags(batches, word):
        from collections import Counter
        return Counter(i.label for b in batches for i in b if i.word == word and i.kind == "original")

    def test_each_word_has_equal_tags_and_keeps_its_size(self):
        batches = make_batches(self.items(), 4, balanced=True, seed=7)
        self.assertEqual(self.original_tags(batches, "okay"), {"acknowledge": 8, "align": 8, "check": 8})
        # A single-tag word is left as it is.
        self.assertEqual(self.original_tags(batches, "mm"), {"uncodable": 5})

    def test_balanced_batches_stay_matched_and_keep_twins_with_their_clip(self):
        batches = make_batches(self.items(), 4, balanced=True, seed=7)
        for batch in batches:
            self.assertEqual(len({i.word for i in batch}), 1)
            self.assertLessEqual(len(batch), 4)
            originals = {i.group for i in batch if i.kind == "original"}
            for twin in (i for i in batch if i.kind == "twin"):
                self.assertIn(twin.group, originals)

    def test_majority_subset_changes_with_the_seed(self):
        def ack(seed):
            return sorted(i.group for b in make_batches(self.items(), 4, balanced=True, seed=seed)
                          for i in b if i.label == "acknowledge" and i.kind == "original")
        self.assertEqual(ack(1), ack(1))
        self.assertNotEqual(ack(1), ack(2))

    def test_balancing_needs_matched_batches(self):
        with self.assertRaises(ValueError):
            make_batches(self.items(), 4, matched=False, balanced=True)

    def test_unbalanced_default_keeps_every_item_once(self):
        items = self.items()
        batches = make_batches(items, 4, seed=7)
        self.assertEqual(sorted(id(i) for b in batches for i in b), sorted(id(i) for i in items))


class IdentifierTests(unittest.TestCase):
    def test_speaker_and_move_keys(self):
        self.assertEqual(speaker_key("q5ec1.f.move.15"), "q5ec1.f")
        self.assertEqual(move_from_sample_id("hcrc:q5ec1:q5ec1.f.move.2"), "q5ec1.f.move.2")


class PromptTests(unittest.TestCase):
    class Request:
        def __init__(self, audio):
            self.audio, self.system_prompt, self.user_prompt = audio, "system", "user"

    def test_prosody_placeholders_follow_the_audio(self):
        messages = build_messages(self.Request(audio=object()), use_prosody=True)
        parts = messages[1]["content"]
        self.assertEqual([p["type"] for p in parts], ["audio", "text", "text"])
        self.assertEqual(parts[1]["text"], PROSODY_TOKEN * N_PROSODY_TOKENS)
        self.assertEqual(parts[2]["text"], "user")

    def test_no_placeholders_without_audio_or_adapter(self):
        for request, use in ((self.Request(audio=None), True), (self.Request(audio=object()), False)):
            parts = build_messages(request, use_prosody=use)[1]["content"]
            self.assertNotIn(PROSODY_TOKEN * N_PROSODY_TOKENS, [p.get("text") for p in parts])

    def test_training_target_parses_as_a_baseline_answer(self):
        text = response_text("reply_y").removesuffix("<|im_end|>")
        self.assertEqual(parse_prediction(text, ("reply_y", "acknowledge")), ("reply_y", "ok", None))


class ScoreTests(unittest.TestCase):
    def test_macro_f1(self):
        self.assertAlmostEqual(macro_f1(["a", "a", "b"], ["a", "a", "b"]), 1.0)
        # a: tp1 fp0 fn1 -> 2/3; b: tp1 fp1 fn0 -> 2/3; None is wrong but not a label.
        self.assertAlmostEqual(macro_f1(["a", "a", "b"], ["a", "b", "b"]), 2 / 3)
        self.assertAlmostEqual(macro_f1(["a", "b"], [None, "b"]), 0.5)
        self.assertEqual(metrics(["a", "b"], [None, "b"])["failed"], 1)

    def test_flip_metrics(self):
        result = flip_metrics({"m1": "a", "m2": "a", "m3": "b"}, {"m1": "b", "m2": "a", "m3": "b"},
                              {"m1": "b", "m2": "b", "m3": "a"})
        self.assertEqual(result["pairs"], 3)
        self.assertAlmostEqual(result["flip_rate"], 1 / 3)
        self.assertAlmostEqual(result["follows_twin_label"], 1 / 3)


class ScoreReadsRunnerOutputTests(unittest.TestCase):
    def test_score_and_plots_read_what_the_runner_writes(self):
        from finetune.plots import _read_predictions
        from finetune.score import _read
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            self.assertEqual(baselines_main(["--backend", "fake", "--fixture", "--conditions", "all",
                                             "--output", str(out)]), 0)
            diagnostics = [json.loads(line) for line in (out / "diagnostics.jsonl").read_text().splitlines()]
            scored = _read(out / "predictions.jsonl")
            plotted = _read_predictions(out / "predictions.jsonl")
            self.assertEqual(sum(len(rows) for rows in scored.values()), len(diagnostics))
            for row in diagnostics:
                move = row["sample_id"].split("/")[1]
                expected = row["predicted_label"] if row["status"] == "ok" else None
                self.assertEqual(scored[row["experiment_id"]][move], expected)
                self.assertEqual(plotted[row["condition"]][move], expected)


class VariantTests(unittest.TestCase):
    def test_variant_audio_has_no_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            examples, _ = synthetic_examples(tmp)
            example = examples["target/yes"]
            swapped = with_variant(example, TRANSPLANT_VARIANT)
            self.assertEqual(swapped.audio.clip_path,
                             example.audio.clip_path.parent / "variants" / f"{TRANSPLANT_VARIANT}.wav")
            self.assertIsNone(swapped.audio.source_path)
            self.assertEqual(swapped.provenance["audio_variant"], TRANSPLANT_VARIANT)
            self.assertEqual(swapped.sample_id, example.sample_id)

    def test_cli_marks_variant_runs_and_reports_missing_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            code = baselines_main(["--backend", "fake", "--fixture", "--conditions", "audio_only",
                                   "--audio-variant", "pitch_flat_v1", "--no-default-fixture-failures",
                                   "--output", str(out)])
            self.assertEqual(code, 0)  # every row written; the fixture has no variants, so all are missing_audio
            rows = [json.loads(line) for line in (out / "predictions.jsonl").read_text().splitlines()]
            self.assertTrue(rows)
            # Shared rows say "error"; the reason is in diagnostics.jsonl.
            self.assertEqual({r["status"] for r in rows}, {"error"})
            reasons = [json.loads(line)["reason"] for line in (out / "diagnostics.jsonl").read_text().splitlines()]
            self.assertEqual(set(reasons), {"missing_audio"})
            self.assertEqual({r["experiment_id"] for r in rows},
                             {"fixture_fake_pitch_flat_v1_audio_only_zs_prompt_v2"})


def harmonic(rate, seconds, f0_start, f0_end):
    """A voiced-like signal: harmonics of a gliding fundamental."""
    import numpy as np
    t = np.arange(int(rate * seconds)) / rate
    f0 = np.linspace(f0_start, f0_end, len(t))
    phase = 2 * np.pi * np.cumsum(f0) / rate
    return 0.3 * sum(np.sin(k * phase) / k for k in range(1, 8))


@unittest.skipUnless(HAS_PRAAT, "needs numpy and praat-parselmouth")
class ProsodyTests(unittest.TestCase):
    RATE = 16000
    STATS = {"mean_log_f0": math.log(150), "std_log_f0": 0.2, "mean_db": -20.0, "std_db": 6.0}

    def slope(self, samples):
        import numpy as np
        from finetune.prosody import track_pitch
        times, f0 = track_pitch(samples, self.RATE)
        keep = f0 > 0
        return np.polyfit(times[keep], 12 * np.log2(f0[keep]), 1)[0]  # semitones per second

    def test_features_shape_and_rising_contour(self):
        from finetune.prosody import FEATURE_DIM, features
        table = features(harmonic(self.RATE, 0.6, 120, 220), self.RATE, self.STATS)
        self.assertEqual(table.shape[1], FEATURE_DIM)
        voiced = table[:, 1] > 0
        self.assertGreater(voiced.sum(), 20)
        self.assertGreater(table[voiced, 0][-5:].mean(), table[voiced, 0][:5].mean())

    def test_flatten_removes_the_glide(self):
        from finetune.prosody import flatten
        rising = harmonic(self.RATE, 0.6, 120, 220)
        flat, error = flatten(rising, self.RATE)
        self.assertLess(error, 1.5)
        self.assertGreater(self.slope(rising), 10)
        self.assertLess(abs(self.slope(flat)), 3)

    def test_transplant_copies_the_partner_direction(self):
        from finetune.prosody import transplant
        falling = harmonic(self.RATE, 0.5, 200, 120)
        rising = harmonic(self.RATE, 0.7, 120, 200)
        out, error = transplant(falling, self.RATE, self.STATS, rising, self.RATE, self.STATS)
        self.assertLess(error, 2.0)
        self.assertEqual(len(out), len(falling))
        self.assertGreater(self.slope(out), 10)

    def test_too_short_or_unvoiced_clips_are_rejected(self):
        import numpy as np
        from finetune.prosody import ProsodyError, flatten
        with self.assertRaises(ProsodyError):
            flatten(np.zeros(self.RATE // 2), self.RATE)

    def test_wav_round_trip_keeps_the_frame_count(self):
        import numpy as np
        from finetune.prosody import read_wav, write_wav
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.wav"
            write_wav(path, np.zeros(10), 8000, 25)
            samples, rate, frames = read_wav(path)
            self.assertEqual((len(samples), rate, frames), (25, 8000, 25))
            with wave.open(io.BytesIO(path.read_bytes())) as check:
                self.assertEqual(check.getnchannels(), 1)


if __name__ == "__main__":
    unittest.main()
