# HTTP detection API

## Upload a recording

Send a multipart `file` field with a filename to [POST /api/detect](../SecureVoiceBank-Backend/api/detection.py). Replace `sample.wav` with a local audio path.

```sh
curl -F "file=@sample.wav" http://127.0.0.1:8000/api/detect
```
