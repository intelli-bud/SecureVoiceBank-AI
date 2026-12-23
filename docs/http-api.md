# HTTP detection API

## Upload a recording

Send a multipart `file` field with a filename to [POST /api/detect](../SecureVoiceBank-Backend/api/detection.py). Replace `sample.wav` with a local audio path.

```sh
curl -F "file=@sample.wav" http://127.0.0.1:8000/api/detect
```

## Diagnose a rejected file

The handler reads 1 MiB chunks and returns HTTP 413 once the file exceeds 20 MiB (20,971,520 bytes). For HTTP 400, check `detail` for an empty file, missing filename or decoding failure before retrying.

## Check for usable speech

Read `speech_detected` before accessing `detection`. The handler can return `success: true` with `speech_detected: false` when it finds no segments, extracts no usable audio or extracts less than one second. Display `message` to distinguish these outcomes.

## Interpret the two durations

`duration` measures the prepared recording. `speech_duration` measures the extracted audio passed to the detector. Both values are in seconds rounded to two decimal places. Extraction preserves pauses up to 800 ms, so the latter can include silence.
