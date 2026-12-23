# Live detection socket

## Configure a session

Connect to [WS /ws/detect](../SecureVoiceBank-Backend/api/ws_detection.py) and send a JSON text frame such as `{"type":"config","session_id":"demo-1","source":"mic","sample_rate":48000}`. Use `voip` for call audio. Check `success` in the `ready` reply before streaming. An unavailable model still produces a `ready` message with `success` set to `false`.
