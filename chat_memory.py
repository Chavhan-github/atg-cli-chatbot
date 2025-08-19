
from collections import deque
from typing import Deque, List, Tuple

class ChatMemory:
    """
    Simple sliding-window memory over the last N user/bot turns.
    Stores pairs (user, bot).
    """
    def __init__(self, max_turns: int = 4):
        self.max_turns = max_turns
        self.history: Deque[Tuple[str, str]] = deque(maxlen=max_turns)

    def add_turn(self, user_msg: str, bot_msg: str):
        self.history.append((user_msg.strip(), bot_msg.strip()))

    def clear(self):
        self.history.clear()

    def get_context(self) -> str:
        """
        Render context like:
        User: hi
        Bot: hello!
        User: how are you?
        Bot: I'm good.
        """
        lines: List[str] = []
        for u, b in self.history:
            lines.append(f"User: {u}")
            lines.append(f"Bot: {b}")
        return "\n".join(lines)

    def build_prompt(self, user_input: str) -> str:
        """
        Build the full prompt including memory and the new user input, ending with 'Bot:'
        so the model knows to complete the assistant's turn.
        """
        context = self.get_context()
        if context:
            return f"{context}\nUser: {user_input}\nBot:"
        else:
            return f"User: {user_input}\nBot:"
