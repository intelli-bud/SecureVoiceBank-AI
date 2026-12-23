# Local development

## Start from any checkout

The [Bash launcher](../start_securevoicebank.sh) assumes fixed repository and Conda paths under `/home/user3`. With dependencies installed and the backend environment active, open two terminals at the repository root.

```sh
cd SecureVoiceBank-Backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

```sh
cd SecureVoiceBank-Demo
npm run dev
```

## Find the browser URL

Open `http://127.0.0.1:5173` for the default setup. [Vite](../SecureVoiceBank-Demo/vite.config.js) uses strict port selection by default, so a busy port stops startup. Setting `VITE_PORT` supplies a preferred port and disables strict selection. Check the URL printed by Vite in that case.

## Point the proxy at another backend

If Uvicorn runs on port 9000, set `VITE_BACKEND_URL=http://127.0.0.1:9000` when starting Vite. Use the server origin without `/api`. Vite forwards `/api` to that origin and derives the `/ws` target by replacing the leading `http` with `ws`.

## Check model availability

Open `/api/health` through Vite and compare it with `http://127.0.0.1:8000/api/health` to isolate proxy issues. Read the JSON body even when the request succeeds. The [health handler](../SecureVoiceBank-Backend/main.py) returns `status: unavailable` when `model_status` is `UNAVAILABLE`, while `/` still reports `status: running`.

## Prepare the upload checks

[The F1 script](../tests/test_f1_upload.py) resolves `audio/` beside the script. Keep the recordings under `tests/audio/`, which Git ignores.

- `speech.wav` enables the speech API case and the browser sequence that checks history counts.
- `stereo.wav` and `8khz.wav` are required even when the speech case is skipped.
- `silence.wav`, `short_0.5s.wav`, `corrupt.wav` and `large_22mb.wav` exercise the remaining API cases.
