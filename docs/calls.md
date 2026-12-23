# Voice rooms and CallShield

## Join a room

Connect both peers to `/ws/{room_id}`. Avoid `detect` and `callshield` as room IDs because [FastAPI registers those paths first](../SecureVoiceBank-Backend/main.py).

The first participant receives `waiting`. When the second joins, the newcomer receives `peer-present` and the waiting participant receives `peer-joined`.

## Diagnose a closed signaling socket

The [room manager](../SecureVoiceBank-Backend/api/signaling.py) accepts the socket before checking capacity. Inspect the close code if the connection ends immediately.

| Code | Cause | Next step |
| --- | --- | --- |
| 4001 | `room-full` | Wait for one of the two participants to leave. |
| 4002 | `room-limit` | Retry creating a room when fewer than 200 rooms are active in the manager. |
| 1009 | Oversized signaling message | Keep each JSON message within 65,536 UTF-8 bytes. |

## Follow the signaling exchange

The server forwards `offer`, `answer` and `ice-candidate` JSON messages to the other participant. A `leave` message exits the receive loop. Handle `peer-left` on the remaining client for both explicit departures and socket disconnects.

## Start transcription

On [WS /ws/callshield](../SecureVoiceBank-Backend/api/callshield.py), send `{"type":"config","sample_rate":48000}` with the actual input rate before sending audio. The handler ignores audio while there is no transcriber.

Send raw signed 16-bit little-endian PCM. Omit the [detection socket header](detection-socket.md#encode-a-frame). CallShield converts the stream to 16 kHz and passes through audio already at that rate. Text and binary messages each have a 1 MiB limit.

## Render transcript events

Use `is_final` to distinguish a temporary caption from a completed turn. Each `transcript` event includes `text`, `stt_engine` and a server timestamp in milliseconds. Only final text that remains nonempty after trimming enters the conversation for risk analysis.

## Interpret delayed risk updates

The first turn can trigger analysis immediately. During normal operation the handler spaces analysis starts at least four seconds apart, so several turns can share one update. It joins the latest 20 turns with newlines and passes only the last 3,000 characters of that text to the analyzer.

## Display risk and provider status

In a `scam-analysis` event, read `risk_level`, `risk_score`, `reasons` and `recommendation` from `analysis`. Read `provider`, `fallback_used`, `provider_warning` and `latency_ms` from the outer event. A provider initialization failure can produce a `provider-warning` announcing local rules. A `scam-analysis-error` carries a message without a risk score.

## Check transcript logging before a call

With `LOG_TRANSCRIPTS` unset, the final transcript log line reports the engine and character count. Enabling it prints the trimmed final text. This flag controls that log line only. Transcript events still carry text to the client and completed turns still feed risk analysis.
