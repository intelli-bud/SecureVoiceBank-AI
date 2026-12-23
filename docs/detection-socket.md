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
