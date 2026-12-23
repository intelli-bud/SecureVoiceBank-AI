# Live detection socket

## Configure a session

Connect to [WS /ws/detect](../SecureVoiceBank-Backend/api/ws_detection.py) and send a JSON text frame such as `{"type":"config","session_id":"demo-1","source":"mic","sample_rate":48000}`. Use `voip` for call audio. Check `success` in the `ready` reply before streaming. An unavailable model still produces a `ready` message with `success` set to `false`.

## Encode a frame

Use little-endian byte order throughout. Send the header and samples in one binary message.

| Byte offset | Type | Contents |
| ---: | --- | --- |
| 0 | uint32 | Sequence number |
| 4 | uint32 | Sample rate in Hz |
| 8 | uint32 | Flags |
| 12 | float32 array | Mono PCM samples |

At 48 kHz, one second occupies 192,012 bytes including the header.

## Diagnose rejected audio

For a `type: error` reply, read `message` and check the frame in this order.

1. Verify that the header occupies all 12 bytes.
2. Subtract 12 from the message length. The remainder must be positive and divisible by four.
3. Check the rate in the header against the inclusive range 8,000 to 192,000 Hz.
4. Divide the payload byte count by four and then by the rate. Split frames longer than 12 seconds.

## Inspect a running stream

Send `{"type":"ping"}` for a `pong` carrying `model_status`. To report WebRTC measurements, send a `stats` message such as `{"type":"stats","jitter_ms":2.1,"packets_lost":0}`. The server returns the updated statistics under `webrtc_stats` in `stats_ack`.

## Recover after a track change

Send `{"type":"reset","reason":"track_replaced"}` to clear buffered audio. The handler waits for any active inference task before resetting, so acknowledgment can be delayed. Look for `reset_ack` with the reason, collecting state and updated diagnostics.

## Finish streaming

Send `{"type":"end"}` and keep the socket open for `final`. The handler waits for pending inference, finalizes the session and sends `session_summary` and `cleaned` before leaving its receive loop. Match the result to the stream using `session_id` and `source_mode`.
