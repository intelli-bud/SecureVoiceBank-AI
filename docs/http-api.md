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

## Handle temporary inference failures

Both an unavailable model and a full inference queue produce HTTP 503. The `detail` field is an object here. Use `detail.message` for the explanation and `detail.model_status` for diagnostics. A full queue alone does not establish that model initialization failed.

## Send live chunks

[POST /api/live-detect](../SecureVoiceBank-Backend/api/live_detection.py) accepts multipart `file` plus optional form fields `session_id`, `source`, `seq` (integer) and `telemetry` (string). Keep the session ID consistent across chunks. Each file has its own 20 MiB limit. Empty chunks return HTTP 400.

## End a session

Send `POST /api/live-detect/end` with a JSON body such as `{"session_id":"demo-1","source":"mic"}`. A nonblank `session_id` in the query string takes precedence and skips body parsing, so include `source` in the query too if using that form.

Inspect `cleaned` to check cleanup and `session_summary` for the result. The handler returns `success: true` independently of `cleaned`.
