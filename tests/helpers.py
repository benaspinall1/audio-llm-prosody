import struct
import wave

from dialogue_data.models import AudioSource, Conversation, Utterance, Word


def write_wav(path, frames=100, rate=10):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(2)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(b"".join(struct.pack("<hh", i, -i) for i in range(frames)))


class SyntheticAdapter:
    """No dotted identifiers, fixed roles, filename rules, or available recordings."""

    def list_conversations(self):
        return ["conversation / arbitrary"]

    def load_conversation(self, conversation_id):
        if conversation_id not in self.list_conversations():
            raise KeyError(conversation_id)
        utterances = [
            Utterance(conversation_id, "A", "prior?", "question", 0.0, 3.0,
                      "are you sure", [Word("w:1", "are", 0, 0.5), Word("w:2", "you", 0.5, 1),
                                       Word("w:3", "sure", 2.5, 3)], audio_source="recording"),
            Utterance(conversation_id, "B", "target/yes", "answer", 1.0, 2.0,
                      "yes", [Word("w:4", "yes", 1, 2)], audio_source="recording"),
            Utterance(conversation_id, "A", "later!", "ack", 4.0, 5.0,
                      "okay", [Word("w:5", "okay", 4, 5)], audio_source="recording"),
        ]
        return Conversation("synthetic", conversation_id, utterances,
                            speakers={"A": None, "B": None},
                            audio_sources={"recording": AudioSource("recording")},
                            label_set="example-native", label_descriptions={
                                "question": "Requests confirmation", "answer": "Answers a question",
                                "ack": "Acknowledges a statement"},
                            description="An informal conversation.")


def conversation():
    adapter = SyntheticAdapter()
    return adapter.load_conversation(adapter.list_conversations()[0])
