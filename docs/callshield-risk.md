# CallShield risk analysis

## Identify the selected provider

[AIManager](../SecureVoiceBank-Backend/ai/manager.py) trims and lowercases `SCAM_AI_PROVIDER`. It accepts `groq` and `gemini`. When the variable is absent, a nonempty `GROQ_API_KEY` selects Groq. Otherwise the default is Gemini.

An explicitly blank provider name bypasses that default. If initialization fails, the manager records the error and uses local rules.

## Read a local assessment

The [local analyzer](../SecureVoiceBank-Backend/ai/local_rules.py) limits its point total to 0 through 100 before choosing a level. Use this table for `local-rules` results. Cloud providers supply their own levels.

| Points | Risk level |
| ---: | --- |
| 0-24 | LOW |
| 25-54 | MEDIUM |
| 55-79 | HIGH |
| 80-100 | CRITICAL |
