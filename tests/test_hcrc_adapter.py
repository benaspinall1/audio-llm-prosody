import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import hcrc.maptask_align as maptask_align
from dialogue_data.adapters.hcrc import HCRCAdapter


class HCRCTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "moves").mkdir()
        (self.root / "timed-units").mkdir()
        for speaker in ("g", "f"):
            units = ('<tu id="g1" start="1" end="2">go</tu>'
                     '<sil id="g2" start="2" end="3"/>'
                     '<tu id="g3" start="3" end="4">north</tu>') if speaker == "g" else (
                     '<noise id="f1" start="0" end="0.5"/>')
            child = "g1)..id(g3" if speaker == "g" else "f1"
            label = "instruct" if speaker == "g" else "uncodable"
            moves = (f'<move id="demo.{speaker}.move.1" label="{label}" cont="true_cont" aban="false_aban">'
                     f'<child href="demo.{speaker}.timed-units.xml#id({child})"/></move>')
            (self.root / "moves" / f"demo.{speaker}.moves.xml").write_text(f"<root>{moves}</root>")
            (self.root / "timed-units" / f"demo.{speaker}.timed-units.xml").write_text(f"<root>{units}</root>")

    def test_xml_references_word_boundaries_and_noise_fallback(self):
        adapter = HCRCAdapter(self.root)
        self.assertEqual(adapter.list_conversations(), ["demo"])
        conversation = adapter.load_conversation("demo")
        self.assertEqual([u.speaker for u in conversation.utterances], ["f", "g"])
        noise, speech = conversation.utterances
        self.assertEqual((noise.start, noise.end, noise.words), (0, 0.5, []))
        self.assertEqual((speech.start, speech.end, speech.text), (1, 4, "go north"))
        self.assertEqual([w.id for w in speech.words], ["g1", "g3"])
        self.assertEqual(speech.metadata["cont"], "true_cont")
        self.assertEqual(speech.role, "giver")
        self.assertEqual(speech.source_index, 0)
        self.assertFalse(conversation.audio_sources["main"].available)
        self.assertFalse(adapter.ensure_audio("demo"))

    def test_legacy_wrapper_retains_original_fields(self):
        moves = maptask_align.load_dialogue("demo", self.root)
        self.assertEqual(set(asdict(moves[1])), {
            "dialogue", "speaker", "id", "label", "start", "end", "text", "words"})
        self.assertEqual(moves[1].role, "giver")
        self.assertEqual(maptask_align.list_dialogues(self.root), ["demo"])
        self.assertEqual(maptask_align.audio_path("demo", self.root), self.root / "signals/demo.mix.wav")


if __name__ == "__main__":
    unittest.main()
