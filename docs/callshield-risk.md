# CallShield risk analysis

## Identify the selected provider

[AIManager](../SecureVoiceBank-Backend/ai/manager.py) trims and lowercases `SCAM_AI_PROVIDER`. It accepts `groq` and `gemini`. When the variable is absent, a nonempty `GROQ_API_KEY` selects Groq. Otherwise the default is Gemini.

An explicitly blank provider name bypasses that default. If initialization fails, the manager records the error and uses local rules.
