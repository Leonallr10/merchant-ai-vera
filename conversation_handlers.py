"""
Conversation state management, auto-reply detection, intent transitions, and graceful exits.
"""

from collections import defaultdict
from typing import Optional


class ConversationManager:
    def __init__(self):
        self._conversations: dict[str, dict] = {}
        self._auto_reply_tracker: dict[str, list[str]] = defaultdict(list)
        self._global_auto_messages: list[str] = []

    def start_conversation(self, conv_id: str, merchant_id: str, customer_id: Optional[str], trigger: dict):
        self._conversations[conv_id] = {
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "trigger": trigger,
            "turns": [],
            "active": True,
            "auto_reply_count": 0,
        }

    def has_active_conversation(self, conv_id: str) -> bool:
        conv = self._conversations.get(conv_id)
        return conv is not None and conv.get("active", False)

    def add_turn(self, conv_id: str, sender: str, message: str):
        if conv_id not in self._conversations:
            self._conversations[conv_id] = {
                "merchant_id": None,
                "customer_id": None,
                "trigger": {},
                "turns": [],
                "active": True,
                "auto_reply_count": 0,
            }
        self._conversations[conv_id]["turns"].append({"from": sender, "body": message})

    def get_history(self, conv_id: str) -> list:
        conv = self._conversations.get(conv_id)
        if not conv:
            return []
        return conv["turns"]

    def end_conversation(self, conv_id: str):
        if conv_id in self._conversations:
            self._conversations[conv_id]["active"] = False

    def check_auto_reply(self, conv_id: str, message: str) -> Optional[dict]:
        """
        Detect canned WhatsApp Business auto-replies.
        Returns an action dict if auto-reply detected and we should exit, else None.
        """
        msg_lower = message.lower().strip()

        # Strong auto-reply patterns — these are almost certainly canned messages
        strong_auto_patterns = [
            "thank you for contacting",
            "thanks for reaching out",
            "our team will respond",
            "will get back to you",
            "automated response",
            "i am an automated assistant",
            "we have received your message",
            "currently unavailable",
            "out of office",
        ]

        # Weaker patterns that could be auto or real
        weak_auto_patterns = [
            "bahut-bahut shukriya",
            "aapki jaankari ke liye",
            "hamari team tak pahuncha",
        ]

        is_strong_auto = any(p in msg_lower for p in strong_auto_patterns)
        is_weak_auto = any(p in msg_lower for p in weak_auto_patterns)

        # Check for repeated identical messages across conversations (global tracker)
        self._auto_reply_tracker[conv_id].append(msg_lower)
        self._global_auto_messages.append(msg_lower)

        # Count how many times this exact message has been seen globally
        global_auto_count = sum(1 for m in self._global_auto_messages if m == msg_lower)

        if not is_strong_auto and not is_weak_auto:
            # Check repeated message pattern (same conv)
            tracker = self._auto_reply_tracker[conv_id]
            if len(tracker) >= 2 and tracker[-1] == tracker[-2]:
                is_strong_auto = True
            # Same message seen 3+ times globally = definitely auto-reply
            elif global_auto_count >= 3:
                is_strong_auto = True

        if not is_strong_auto and not is_weak_auto:
            return None

        auto_count = 0
        if conv_id in self._conversations:
            auto_count = self._conversations[conv_id].get("auto_reply_count", 0) + 1
            self._conversations[conv_id]["auto_reply_count"] = auto_count

        # End immediately if auto-reply seen globally 3+ times (cross-conversation pattern)
        if is_strong_auto and global_auto_count >= 3:
            self.end_conversation(conv_id)
            return {
                "action": "end",
                "body": "Samajh gayi — auto-reply detect ho raha hai. Jab owner available ho, tab connect karungi. Best wishes!",
                "rationale": f"Auto-reply detected repeatedly (global count={global_auto_count}) — gracefully exiting",
            }

        # End if same conversation has seen 2+ auto-replies
        if is_strong_auto and auto_count >= 2:
            self.end_conversation(conv_id)
            return {
                "action": "end",
                "body": "Samajh gayi — auto-reply detect ho raha hai. Jab owner available ho, tab connect karungi. Best wishes!",
                "rationale": f"Auto-reply detected {auto_count} times in conversation — gracefully exiting",
            }

        if is_strong_auto and auto_count <= 1:
            return {
                "action": "send",
                "body": "Looks like this might be an auto-reply. Is the owner/manager available? I have something quick and specific — 2 min max.",
                "cta": "binary_yes_stop",
                "rationale": "First auto-reply detected — trying once to reach the actual person",
            }

        # Weak auto — try once then end
        if is_weak_auto:
            if auto_count >= 1:
                self.end_conversation(conv_id)
                return {
                    "action": "end",
                    "body": "Koi baat nahi — jab convenient ho tab baat karte hain. Best wishes!",
                    "rationale": "Repeated weak auto-reply detected, exiting gracefully",
                }
            return {
                "action": "send",
                "body": "Kya owner/manager available hain? Unke liye ek quick update hai — 2 minute ka kaam hai.",
                "cta": "binary_yes_stop",
                "rationale": "Possible auto-reply detected — trying once",
            }

        return None

    def check_hostile(self, message: str) -> Optional[dict]:
        """
        Detect hostile, opt-out, or not-interested signals.
        """
        msg_lower = message.lower().strip()

        hard_stop_signals = [
            "stop messaging",
            "don't message",
            "unsubscribe",
            "remove me",
            "block",
            "spam",
            "report",
            "useless",
            "waste of time",
        ]

        soft_stop_signals = [
            "not interested",
            "no thanks",
            "nahi chahiye",
            "band karo",
            "mat bhejo",
        ]

        if any(sig in msg_lower for sig in hard_stop_signals):
            return {
                "action": "end",
                "body": "Apologies for the interruption. Won't message again on this topic. Wishing you well!",
                "rationale": "Hard stop/hostile signal detected — immediately ending",
            }

        if any(sig in msg_lower for sig in soft_stop_signals):
            return {
                "action": "end",
                "body": "No problem, understood. I'll only reach out if something highly relevant comes up. Take care!",
                "rationale": "Soft opt-out detected — ending gracefully",
            }

        return None

    def clear(self):
        self._conversations.clear()
        self._auto_reply_tracker.clear()
        self._global_auto_messages.clear()
