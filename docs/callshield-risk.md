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

## Trace the points behind a result

Each category contributes once per analysis, even when several phrases match it. Credential requests add 55 points, transfers or remote access add 45, urgency adds 22 and attempts to manipulate scoring add 25.

An institutional reference adds 20 alongside a credential request, urgency or a transfer or remote access request. For example, urgency and a credential request total 77 (HIGH). Adding a bank impersonation match brings the total to 97 (CRITICAL).

## Investigate a missed credential request

The credential check splits the transcript at periods, exclamation marks, question marks, newlines and semicolons. It skips an entire segment if it matches a protective reminder such as "Never share your OTP." A separate request in the same segment can therefore go undetected. When reviewing a transcript, check where the transcription engine placed punctuation.

## Compare local and cloud findings

The manager computes a local result before asking the cloud provider. If local rules detect an attempt to manipulate scoring, assign HIGH or CRITICAL and outrank the cloud level, the manager adopts the local level and recommendation. It keeps the higher score and appends any missing local reasons. This adjustment can occur with `fallback_used` set to `false`.

## Diagnose a downgraded critical result

The manager checks for a protective reminder after comparing risk levels. If `legit_warning_detected` is true and the current level is CRITICAL, it changes the level to LOW, caps the score at 15 and replaces the reasons and recommendation.

The flag requires a matching reminder and no detected credential demand. Other indicators, including urgency, can still be present.

## Interpret provider diagnostics

`latency_ms` starts after local scoring. A short fallback time can mean that no provider was available when analysis began. Check `provider_error` alongside the timing to distinguish initialization failures from errors during a request.

For caught provider exceptions, the manager replaces exact occurrences of configured Groq, Gemini and Deepgram key values with `[REDACTED]` and limits the message to 180 characters. Review other details before sharing logs.
