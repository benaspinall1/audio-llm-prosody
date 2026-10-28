from typing import Protocol

from ..models import Conversation


class CorpusAdapter(Protocol):
    def list_conversations(self) -> list[str]: ...

    def load_conversation(self, conversation_id: str) -> Conversation: ...
