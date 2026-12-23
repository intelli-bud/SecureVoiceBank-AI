from abc import ABC, abstractmethod
from typing import Any


class AIProvider(ABC):
    """
    Common interface for all CallShield AI providers.

    CallShield talks to this interface instead of directly
    depending on Gemini, Groq, or any other AI service.
    """

    @abstractmethod
    def analyze_conversation(
        self,
        conversation: str,
    ) -> dict[str, Any]:
        """
        Assess the supplied transcript and return the provider's risk fields.

        The manager expects risk_level (LOW, MEDIUM, HIGH or CRITICAL),
        risk_score (0 to 100), reasons (a list of strings) and recommendation
        (text). Raise on request or validation failure so the manager can
        report the error and supply its local assessment.
        """
        raise NotImplementedError