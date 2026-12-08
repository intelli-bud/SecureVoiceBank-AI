#!/usr/bin/env python3
"""
SecureVoiceBank — Real-File Live vs. Upload Evaluation Harness.

Evaluates labeled recordings placed in:
  demo_samples/custom/real_human/   (ground truth: GENUINE)
  demo_samples/custom/ai_clone/     (ground truth: AI)

Or runs a smoke verification on existing synthetic fixtures when --synthetic-smoke is passed.

Measures per file and per condition:
  - Upload (/api/detect) baseline & condition upload scores
  - Live Voice (Chromium fake mic): legacy, accumulate (proc OFF), accumulate (proc ON)
  - Acoustic channel/level conditions through live accumulate (+ upload comparison):
      opus_24k, tel_8khz, noise_20db, noise_10db, level_-30dbfs, level_-20dbfs, level_-10dbfs
  - Signed delta: upload_score - live_accumulate_score (negative = live pushed toward AI)
  - Time-to-first-scored-window (TTFV) grouped by measured VAD pause profile
  - Per-class counts with small-sample caveat when n < 30 per class
  - Optional read-only threshold sweep (--threshold-sweep); NEVER modifies config or thresholds.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import wave

import httpx
import numpy as np
from playwright.sync_api import sync_playwright

PROJECT_ROOT = Path(__file__).resolve().parents[1]
START_SCRIPT = PROJECT_ROOT / "start_securevoicebank.sh"
CONDA_BIN = Path("/home/user3/miniconda3/envs/securevoicebank-gpu/bin")
CONDA_PYTHON = CONDA_BIN / "python"
FFMPEG_BIN = CONDA_BIN / "ffmpeg" if (CONDA_BIN / "ffmpeg").exists() else Path(shutil.which("ffmpeg") or "ffmpeg")
FFPROBE_BIN = CONDA_BIN / "ffprobe" if (CONDA_BIN / "ffprobe").exists() else Path(shutil.which("ffprobe") or "ffprobe")

REAL_HUMAN_DIR = PROJECT_ROOT / "demo_samples" / "custom" / "real_human"
AI_CLONE_DIR = PROJECT_ROOT / "demo_samples" / "custom" / "ai_clone"
SYNTHETIC_AUDIO_DIR = PROJECT_ROOT / "tests" / "audio"
OUT_DIR = PROJECT_ROOT / "demo_output" / "eval"

BASE_URL = "http://localhost:5173"
API_BASE = "http://127.0.0.1:8000"
AI_THRESHOLD = 45.0
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac", ".webm", ".opus"}

COMMON_ARGS = [
    "--use-fake-ui-for-media-stream",
    "--use-fake-device-for-media-stream",
    "--autoplay-policy=no-user-gesture-required",
    "--disable-features=WebRtcHideLocalIpsWithMdns",
]

ACOUSTIC_CONDITIONS = [
    "opus_24k",
    "tel_8khz",
    "noise_20db",
    "noise_10db",
    "level_-30dbfs",
    "level_-20dbfs",
    "level_-10dbfs",
]


def restart_stack_mode(mode: str):
    env = os.environ.copy()
    env["SVB_LIVE_WINDOW_MODE"] = mode
    env["SVB_DEBUG_DUMP_WINDOWS"] = "false"
    proc = subprocess.run(
        [str(START_SCRIPT), "restart"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to restart stack in mode={mode}:\n{proc.stdout}\n{proc.stderr}")
    r = httpx.get(f"{API_BASE}/api/health", timeout=10.0)
    if r.status_code != 200:
        raise RuntimeError(f"Backend health check failed after restart: HTTP {r.status_code}")


def read_wav_f32(path: Path):
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV at {path}, got {sw * 8}-bit")
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1).astype(np.float32)
    return arr, sr


def write_wav_pcm16(path: Path, audio: np.ndarray, sr: int = 16000):
    clipped = np.clip(audio, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def convert_to_pcm_wav(src: Path, dst: Path, sample_rate: int = 16000):
    cmd = [
        str(FFMPEG_BIN), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src), "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(dst),
    ]
    subprocess.run(cmd, check=True)


def convert_to_16k_pcm_wav(src: Path, dst: Path):
    convert_to_pcm_wav(src, dst, sample_rate=16000)


def add_leading_silence(src_wav: Path, dst_wav: Path, lead_s: float = 1.0):
    arr, sr = read_wav_f32(src_wav)
    pad = np.zeros(int(round(lead_s * sr)), dtype=np.float32)
    write_wav_pcm16(dst_wav, np.concatenate([pad, arr]), sr)


def probe_format(src: Path) -> dict:
    try:
        out = subprocess.check_output(
            [
                str(FFPROBE_BIN), "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=codec_name,sample_rate,channels,duration",
                "-of", "json", str(src),
            ],
            text=True,
            timeout=15,
        )
        streams = json.loads(out).get("streams") or []
        if streams:
            st = streams[0]
            return {
                "format": src.suffix.lstrip(".").lower() or st.get("codec_name", "unknown"),
                "codec": st.get("codec_name", "unknown"),
                "orig_sr": int(st.get("sample_rate") or 0),
                "channels": int(st.get("channels") or 1),
            }
    except Exception:
        pass
    return {"format": src.suffix.lstrip(".").lower() or "unknown", "codec": "unknown", "orig_sr": 0, "channels": 1}


def compute_vad_inventory(wav_paths: list[Path]) -> dict:
    """Compute exact Silero VAD speech fraction and pause profile using the backend conda environment."""
    helper = r"""
import json, sys, torch, soundfile as sf
from silero_vad import load_silero_vad, get_speech_timestamps

model = load_silero_vad()
results = {}
for p in sys.argv[1:]:
    audio, sr = sf.read(p, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    dur = len(audio) / float(sr) if sr else 0.0
    segs = get_speech_timestamps(torch.from_numpy(audio), model, sampling_rate=sr)
    speech_samples = sum(int(s["end"]) - int(s["start"]) for s in segs)
    speech_frac = (speech_samples / float(len(audio))) if len(audio) else 0.0
    pauses = []
    for i in range(1, len(segs)):
        gap = (int(segs[i]["start"]) - int(segs[i - 1]["end"])) / float(sr)
        if gap > 0.05:
            pauses.append(gap)
    max_pause = max(pauses) if pauses else 0.0
    long_pauses = sum(1 for g in pauses if g >= 0.5)
    if speech_frac < 0.55 or max_pause >= 2.0:
        profile = "heavy_pauses"
    elif speech_frac < 0.80 or max_pause >= 0.8:
        profile = "moderate_pauses"
    else:
        profile = "continuous"
    results[p] = {
        "duration_s": round(dur, 2),
        "speech_duration_s": round(speech_samples / float(sr), 2) if sr else 0.0,
        "vad_speech_fraction": round(speech_frac, 4),
        "speech_segments": len(segs),
        "long_pauses_ge_0_5s": long_pauses,
        "max_pause_s": round(max_pause, 2),
        "pause_profile": profile,
    }
print(json.dumps(results))
"""
    proc = subprocess.run(
        [str(CONDA_PYTHON), "-c", helper] + [str(p) for p in wav_paths],
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def make_acoustic_variant(clean_wav: Path, condition: str, dst_wav: Path, target_sr: int = 44100):
    arr, sr = read_wav_f32(clean_wav)
    if condition == "opus_24k":
        tmp_opus = dst_wav.with_suffix(".ogg")
        subprocess.run(
            [str(FFMPEG_BIN), "-hide_banner", "-loglevel", "error", "-y",
             "-i", str(clean_wav), "-ac", "1", "-ar", "48000", "-c:a", "libopus", "-b:a", "24k", str(tmp_opus)],
            check=True,
        )
        convert_to_pcm_wav(tmp_opus, dst_wav, sample_rate=target_sr)
        tmp_opus.unlink(missing_ok=True)
        return

    if condition == "tel_8khz":
        tmp_8k = dst_wav.with_suffix(".8k.wav")
        subprocess.run(
            [str(FFMPEG_BIN), "-hide_banner", "-loglevel", "error", "-y",
             "-i", str(clean_wav), "-ac", "1", "-ar", "8000",
             "-af", "highpass=f=300,lowpass=f=3400", "-c:a", "pcm_s16le", str(tmp_8k)],
            check=True,
        )
        convert_to_pcm_wav(tmp_8k, dst_wav, sample_rate=target_sr)
        tmp_8k.unlink(missing_ok=True)
        return

    if condition in ("noise_20db", "noise_10db"):
        snr_db = 20.0 if condition == "noise_20db" else 10.0
        rng = np.random.default_rng(42)
        active = arr[np.abs(arr) > 0.005]
        sig_rms = float(np.sqrt(np.mean(active ** 2))) if len(active) else float(np.sqrt(np.mean(arr ** 2)) + 1e-8)
        # Scale fullband white noise so 0-8 kHz in-band SNR equals target snr_db at native rate
        band_scale = math.sqrt(float(sr) / 16000.0) if sr > 16000 else 1.0
        noise_rms = (sig_rms / (10.0 ** (snr_db / 20.0))) * band_scale
        noise = rng.normal(0.0, noise_rms, size=len(arr)).astype(np.float32)
        write_wav_pcm16(dst_wav, arr + noise, sr)
        return

    if condition in ("level_-30dbfs", "level_-20dbfs", "level_-10dbfs"):
        target_db = float(condition.replace("level_", "").replace("dbfs", ""))
        active = arr[np.abs(arr) > 0.005]
        cur_rms = float(np.sqrt(np.mean(active ** 2))) if len(active) else float(np.sqrt(np.mean(arr ** 2)) + 1e-8)
        target_rms = 10.0 ** (target_db / 20.0)
        gain = target_rms / max(cur_rms, 1e-8)
        write_wav_pcm16(dst_wav, arr * gain, sr)
        return

    raise ValueError(f"Unknown acoustic condition: {condition}")


def score_upload(wav_path: Path) -> dict:
    with wav_path.open("rb") as f:
        r = httpx.post(f"{API_BASE}/api/detect", files={"file": (wav_path.name, f, "audio/wav")}, timeout=60.0)
    if r.status_code != 200:
        return {"http": r.status_code, "mean_ai": None, "peak_ai": None, "verdict": "ERROR", "windows": 0}
    d = r.json()
    det = d.get("detection") or {}
    return {
        "http": 200,
        "speech_detected": d.get("speech_detected"),
        "mean_ai": det.get("ai_probability"),
        "peak_ai": det.get("maximum_ai_probability"),
        "verdict": det.get("verdict") if d.get("speech_detected") else "NO_SPEECH",
        "windows": det.get("windows_analyzed") or 0,
    }


def login_live(page, name: str, email: str):
    page.goto(BASE_URL, wait_until="networkidle")
    page.get_by_role("button", name="Create account").click()
    page.fill("#securevoicebank-name", name)
    page.fill("#securevoicebank-signup-email", email)
    page.fill("#securevoicebank-signup-password", "password123")
    page.fill("#securevoicebank-confirm-password", "password123")
    page.locator("label.signup-terms").click()
    page.get_by_role("button", name="CREATE ACCOUNT").click()
    page.wait_for_selector("#securevoicebank-email", timeout=5000)
    page.fill("#securevoicebank-email", email)
    page.fill("#securevoicebank-password", "password123")
    page.get_by_role("button", name="SIGN IN").click()
    page.wait_for_selector("text=Security Dashboard", timeout=5000)
    page.get_by_role("button", name="Live Voice").click()
    page.wait_for_selector("button.live-start-button", timeout=5000)


def score_live_browser(
    playwright,
    fake_mic_wav: Path,
    run_seconds: float,
    tag: str,
    force_browser_proc_on: bool = False,
) -> dict:
    b = playwright.chromium.launch(
        headless=True,
        args=COMMON_ARGS + [f"--use-file-for-fake-audio-capture={fake_mic_wav}"],
    )
    c = b.new_context(permissions=["microphone"], viewport={"width": 1366, "height": 768})
    pg = c.new_page()
    if force_browser_proc_on:
        pg.add_init_script("""
            (() => {
                const orig = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
                navigator.mediaDevices.getUserMedia = async (constraints) => {
                    return orig({
                        audio: {
                            channelCount: 1,
                            echoCancellation: true,
                            noiseSuppression: true,
                            autoGainControl: true,
                        },
                        video: false,
                    });
                };
            })();
        """)

    t0 = None
    first_scored_s = None
    scored_windows = []
    uncertain_count = 0
    collecting_count = 0
    low_conf_count = 0

    def on_resp(resp):
        nonlocal first_scored_s, uncertain_count, collecting_count, low_conf_count
        if "/api/live-detect" in resp.url and "/end" not in resp.url and resp.status == 200:
            try:
                body = resp.json()
                el = round(time.monotonic() - t0, 2) if t0 else 0.0
                st = body.get("state")
                if st == "collecting":
                    collecting_count += 1
                elif st == "scored" and body.get("detection"):
                    lv = body.get("live_verdict") or {}
                    if lv.get("low_confidence"):
                        low_conf_count += 1
                    else:
                        if first_scored_s is None:
                            first_scored_s = el
                        scored_windows.append(float(body["detection"]["ai_probability"]))
                        if lv.get("window_verdict") == "UNCERTAIN":
                            uncertain_count += 1
            except Exception:
                pass

    pg.on("response", on_resp)
    try:
        login_live(pg, f"Ev_{tag[:12]}", f"ev_{tag[:24]}@test.local")
        t0 = time.monotonic()
        pg.get_by_role("button", name="Start Live Detection").click()
        pg.wait_for_selector("text=MICROPHONE ACTIVE", timeout=5000)
        deadline = t0 + run_seconds
        while time.monotonic() < deadline:
            pg.wait_for_timeout(250)
        pg.get_by_role("button", name="Stop Detection").click()
        pg.wait_for_selector("button.live-start-button", timeout=8000)
        pg.wait_for_timeout(1200)
    finally:
        c.close()
        b.close()

    mean_ai = round(float(np.mean(scored_windows)), 2) if scored_windows else None
    peak_ai = round(float(np.max(scored_windows)), 2) if scored_windows else None
    verdict = ("AI" if mean_ai >= AI_THRESHOLD else "GENUINE") if mean_ai is not None else "NO_SPEECH"
    return {
        "scored_windows": len(scored_windows),
        "mean_ai": mean_ai,
        "peak_ai": peak_ai,
        "verdict": verdict,
        "uncertain_windows": uncertain_count,
        "collecting_chunks": collecting_count,
        "low_confidence_windows": low_conf_count,
        "time_to_first_scored_s": first_scored_s,
    }


def fmt_signed(val):
    if val is None:
        return "n/a"
    return f"{val:+.2f}"


def build_threshold_sweep(rows: list[dict], thresholds=(25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75)) -> list[dict]:
    """Read-only ROC-style counts across candidate thresholds; never mutates app config."""
    out = []
    for cond in ("upload", "live_legacy", "live_accumulate"):
        subset = [r for r in rows if r["condition"] == cond and r["mean_ai"] is not None]
        if not subset:
            continue
        for th in thresholds:
            tp = fp = tn = fn = 0
            for r in subset:
                pred_ai = r["mean_ai"] >= th
                truth_ai = r["ground_truth"] == "AI"
                if truth_ai and pred_ai:
                    tp += 1
                elif truth_ai and not pred_ai:
                    fn += 1
                elif not truth_ai and pred_ai:
                    fp += 1
                else:
                    tn += 1
            out.append({
                "condition": cond,
                "threshold": th,
                "TP": tp,
                "FN": fn,
                "TN": tn,
                "FP": fp,
                "genuine_flagged_ai": f"{fp}/{fp + tn}" if (fp + tn) else "0/0",
                "clone_missed": f"{fn}/{tp + fn}" if (tp + fn) else "0/0",
            })
    return out


def discover_files(synthetic_smoke: bool, tmp_dir: Path) -> list[dict]:
    items = []
    if synthetic_smoke:
        # Use existing synthetic fixtures + one paused synthetic variant to exercise multiple pause profiles
        smoke_defs = [
            ("speech.wav", "synthetic_tts", "AI", SYNTHETIC_AUDIO_DIR / "speech.wav"),
            ("scam_otp.wav", "synthetic_tts", "AI", SYNTHETIC_AUDIO_DIR / "scam_otp.wav"),
            ("benign_long.wav", "synthetic_tts", "AI", SYNTHETIC_AUDIO_DIR / "benign_long.wav"),
        ]
        for label, cls, truth, p in smoke_defs:
            if p.exists():
                items.append({"name": label, "class_label": cls, "ground_truth": truth, "src_path": p})
        # Also create 1 synthetic paused variant (2s speech / 2s silence) to exercise heavy_pauses latency row
        if (SYNTHETIC_AUDIO_DIR / "speech.wav").exists():
            arr, sr = read_wav_f32(SYNTHETIC_AUDIO_DIR / "speech.wav")
            nz = np.where(np.abs(arr) > 0.005)[0]
            act = arr[nz[0]:nz[-1] + 1]
            parts = []
            sp_n, pa_n = sr * 2, sr * 2
            pos = 0
            while pos + sp_n <= len(act) and sum(len(x) for x in parts) < sr * 20:
                parts.append(act[pos:pos + sp_n])
                parts.append(np.zeros(pa_n, dtype=np.float32))
                pos += sp_n
            paused_p = tmp_dir / "speech_paused_50pct.wav"
            write_wav_pcm16(paused_p, np.concatenate(parts), sr)
            items.append({"name": "speech_paused_50pct.wav", "class_label": "synthetic_tts", "ground_truth": "AI", "src_path": paused_p})
        return items

    for cls, truth, folder in [
        ("real_human", "GENUINE", REAL_HUMAN_DIR),
        ("ai_clone", "AI", AI_CLONE_DIR),
    ]:
        if folder.exists():
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
                    items.append({"name": p.name, "class_label": cls, "ground_truth": truth, "src_path": p})
    return items


def main():
    parser = argparse.ArgumentParser(description="Evaluate SecureVoiceBank live vs upload on labeled recordings.")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Run smoke test on existing synthetic fixtures.")
    parser.add_argument("--threshold-sweep", action="store_true", help="Include read-only ROC-style threshold sweep table.")
    parser.add_argument("--skip-acoustic", action="store_true", help="Skip Opus/8kHz/noise/level conditions (faster).")
    parser.add_argument("--max-run-seconds", type=float, default=18.0, help="Base capture seconds per live browser run (auto-extended for heavy-pause clips).")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output directory for CSV & Markdown reports.")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="svb_eval_"))

    try:
        items = discover_files(args.synthetic_smoke, tmp_dir)
        if not items:
            print(
                "No audio files found.\n"
                f"Place recordings in:\n  {REAL_HUMAN_DIR}\n  {AI_CLONE_DIR}\n"
                "Or pass --synthetic-smoke to verify the harness on synthetic fixtures.",
                file=sys.stderr,
            )
            sys.exit(2)

        # 1. Transcode inputs: 16 kHz for VAD inventory; 44.1 kHz native browser rate for fair fake-mic + upload parity
        clean_wavs = []
        for idx, it in enumerate(items):
            clean_16k = tmp_dir / f"clean16_{idx:03d}_{Path(it['name']).stem}.wav"
            clean_native = tmp_dir / f"clean44_{idx:03d}_{Path(it['name']).stem}.wav"
            fake_wav = tmp_dir / f"fakemic_{idx:03d}_{Path(it['name']).stem}.wav"
            convert_to_16k_pcm_wav(it["src_path"], clean_16k)
            convert_to_pcm_wav(it["src_path"], clean_native, sample_rate=44100)
            add_leading_silence(clean_native, fake_wav, lead_s=1.0)
            it["clean_16k_wav"] = clean_16k
            it["clean_wav"] = clean_native
            it["fake_mic_wav"] = fake_wav
            it.update(probe_format(it["src_path"]))
            clean_wavs.append(clean_16k)

        vad_map = compute_vad_inventory(clean_wavs)
        for it in items:
            it.update(vad_map[str(it["clean_16k_wav"])])

        print("=== FILE INVENTORY ===", flush=True)
        for it in items:
            print(
                f"  [{it['class_label']:13s}] {it['name']:24s} fmt={it['format']} dur={it['duration_s']}s "
                f"vad={it['vad_speech_fraction']:.2f} max_pause={it['max_pause_s']}s profile={it['pause_profile']}",
                flush=True,
            )

        rows = []
        base_upload_map = {}
        legacy_ttfv_map = {}

        # 2. Baseline Upload on clean files
        for it in items:
            u = score_upload(it["clean_wav"])
            base_upload_map[it["name"]] = u
            rows.append({
                "file": it["name"],
                "class_label": it["class_label"],
                "ground_truth": it["ground_truth"],
                "pause_profile": it["pause_profile"],
                "condition": "upload",
                "upload_mean_ai": u["mean_ai"],
                "mean_ai": u["mean_ai"],
                "peak_ai": u["peak_ai"],
                "verdict": u["verdict"],
                "uncertain_windows": 0,
                "flip_vs_upload_45": False,
                "upload_minus_live_acc": 0.0 if u["mean_ai"] is not None else None,
                "ttfv_s": None,
                "latency_added_s": None,
            })

        with sync_playwright() as p:
            # 3. Live Legacy pass
            restart_stack_mode("legacy")
            for idx, it in enumerate(items):
                run_s = min(14.0, max(10.0, it["duration_s"] + 2.0))
                res = score_live_browser(p, it["fake_mic_wav"], run_s, f"leg_{idx}", force_browser_proc_on=False)
                legacy_ttfv_map[it["name"]] = res["time_to_first_scored_s"]
                u_base = base_upload_map[it["name"]]
                flip = (res["verdict"] in ("AI", "GENUINE") and u_base["verdict"] in ("AI", "GENUINE") and res["verdict"] != u_base["verdict"])
                delta_u_minus_l = (
                    round(u_base["mean_ai"] - res["mean_ai"], 2)
                    if (u_base["mean_ai"] is not None and res["mean_ai"] is not None)
                    else None
                )
                rows.append({
                    "file": it["name"],
                    "class_label": it["class_label"],
                    "ground_truth": it["ground_truth"],
                    "pause_profile": it["pause_profile"],
                    "condition": "live_legacy",
                    "upload_mean_ai": u_base["mean_ai"],
                    "mean_ai": res["mean_ai"],
                    "peak_ai": res["peak_ai"],
                    "verdict": res["verdict"],
                    "uncertain_windows": res["uncertain_windows"],
                    "flip_vs_upload_45": flip,
                    "upload_minus_live_acc": delta_u_minus_l,
                    "ttfv_s": res["time_to_first_scored_s"],
                    "latency_added_s": 0.0 if res["time_to_first_scored_s"] is not None else None,
                })
                print(f"  live_legacy       {it['name']:24s} -> mean={res['mean_ai']} verdict={res['verdict']} ttfv={res['time_to_first_scored_s']}s", flush=True)

            # 4. Live Accumulate pass (proc OFF, proc ON, plus acoustic conditions)
            restart_stack_mode("accumulate")
            for idx, it in enumerate(items):
                # Allow extra seconds for paused clips so at least 1-2 full 4.04s speech windows complete
                base_cap = args.max_run_seconds + (6.0 if it["pause_profile"] == "heavy_pauses" else 0.0)
                run_s = min(base_cap, max(15.0, it["duration_s"] + 4.0))
                if it["pause_profile"] == "heavy_pauses":
                    run_s = max(run_s, 23.0)
                u_base = base_upload_map[it["name"]]
                leg_t = legacy_ttfv_map.get(it["name"])

                for cond_name, proc_on in [("live_accumulate", False), ("live_acc_proc_on", True)]:
                    res = score_live_browser(p, it["fake_mic_wav"], run_s, f"{cond_name}_{idx}", force_browser_proc_on=proc_on)
                    flip = (res["verdict"] in ("AI", "GENUINE") and u_base["verdict"] in ("AI", "GENUINE") and res["verdict"] != u_base["verdict"])
                    delta = (
                        round(u_base["mean_ai"] - res["mean_ai"], 2)
                        if (u_base["mean_ai"] is not None and res["mean_ai"] is not None)
                        else None
                    )
                    lat_add = (
                        round(res["time_to_first_scored_s"] - leg_t, 2)
                        if (res["time_to_first_scored_s"] is not None and leg_t is not None)
                        else None
                    )
                    rows.append({
                        "file": it["name"],
                        "class_label": it["class_label"],
                        "ground_truth": it["ground_truth"],
                        "pause_profile": it["pause_profile"],
                        "condition": cond_name,
                        "upload_mean_ai": u_base["mean_ai"],
                        "mean_ai": res["mean_ai"],
                        "peak_ai": res["peak_ai"],
                        "verdict": res["verdict"],
                        "uncertain_windows": res["uncertain_windows"],
                        "flip_vs_upload_45": flip,
                        "upload_minus_live_acc": delta,
                        "ttfv_s": res["time_to_first_scored_s"],
                        "latency_added_s": lat_add,
                    })
                    print(
                        f"  {cond_name:17s} {it['name']:24s} -> mean={res['mean_ai']} (up-acc={fmt_signed(delta)}) "
                        f"verdict={res['verdict']} ttfv={res['time_to_first_scored_s']}s (+{lat_add}s)",
                        flush=True,
                    )

                if not args.skip_acoustic:
                    for ac in ACOUSTIC_CONDITIONS:
                        ac_wav = tmp_dir / f"ac_{idx:03d}_{ac}.wav"
                        ac_fake = tmp_dir / f"acfake_{idx:03d}_{ac}.wav"
                        make_acoustic_variant(it["clean_wav"], ac, ac_wav)
                        add_leading_silence(ac_wav, ac_fake, lead_s=1.0)
                        u_cond = score_upload(ac_wav)
                        res = score_live_browser(p, ac_fake, run_s, f"ac_{idx}_{ac}", force_browser_proc_on=False)
                        flip = (res["verdict"] in ("AI", "GENUINE") and u_base["verdict"] in ("AI", "GENUINE") and res["verdict"] != u_base["verdict"])
                        delta = (
                            round(u_cond["mean_ai"] - res["mean_ai"], 2)
                            if (u_cond["mean_ai"] is not None and res["mean_ai"] is not None)
                            else None
                        )
                        lat_add = (
                            round(res["time_to_first_scored_s"] - leg_t, 2)
                            if (res["time_to_first_scored_s"] is not None and leg_t is not None)
                            else None
                        )
                        rows.append({
                            "file": it["name"],
                            "class_label": it["class_label"],
                            "ground_truth": it["ground_truth"],
                            "pause_profile": it["pause_profile"],
                            "condition": ac,
                            "upload_mean_ai": u_cond["mean_ai"],
                            "mean_ai": res["mean_ai"],
                            "peak_ai": res["peak_ai"],
                            "verdict": res["verdict"],
                            "uncertain_windows": res["uncertain_windows"],
                            "flip_vs_upload_45": flip,
                            "upload_minus_live_acc": delta,
                            "ttfv_s": res["time_to_first_scored_s"],
                            "latency_added_s": lat_add,
                        })
                        print(
                            f"  {ac:17s} {it['name']:24s} -> up={u_cond['mean_ai']} live_acc={res['mean_ai']} "
                            f"(up-acc={fmt_signed(delta)}) verdict={res['verdict']}",
                            flush=True,
                        )

        # 5. Write CSV
        csv_path = out_dir / "eval_results.csv"
        fieldnames = [
            "file", "class_label", "ground_truth", "pause_profile", "condition",
            "upload_mean_ai", "mean_ai", "peak_ai", "verdict", "uncertain_windows",
            "flip_vs_upload_45", "upload_minus_live_acc", "ttfv_s", "latency_added_s",
        ]
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

        # 6. Build Markdown Report
        md = []
        md.append("# SecureVoiceBank Live vs. Upload Evaluation Report\n")
        md.append(f"- **Generated (UTC):** `{datetime.now(timezone.utc).isoformat()}`")
        md.append(f"- **Mode:** `{'synthetic-smoke' if args.synthetic_smoke else 'real-labeled'}`")
        md.append(f"- **Threshold:** `{AI_THRESHOLD}%` *(fixed; never tuned by this harness)*")
        md.append("- **Signed Delta Convention (`upload - live_acc`):** Negative (`-`) means live-accumulate scored **higher** (pushed toward AI); Positive (`+`) means upload scored higher.\n")

        # Small-sample warning
        class_counts = {}
        for it in items:
            class_counts[it["class_label"]] = class_counts.get(it["class_label"], 0) + 1
        if any(cnt < 30 for cnt in class_counts.values()):
            md.append("> **Small-sample caveat (`n < 30` per class):** Counts below are diagnostic only and **NOT a statistical accuracy claim**.\n")

        # Inventory table
        md.append("## 1. File Inventory\n")
        md.append("| File | Class | Format | Duration (s) | Speech (s) | VAD Speech Fraction | Long Pauses (>=0.5s) | Max Pause (s) | Pause Profile |")
        md.append("|---|---|---|---:|---:|---:|---:|---:|---|")
        for it in items:
            md.append(
                f"| `{it['name']}` | {it['class_label']} | {it['format']} | {it['duration_s']} | {it['speech_duration_s']} "
                f"| {it['vad_speech_fraction']:.2f} | {it['long_pauses_ge_0_5s']} | {it['max_pause_s']} | `{it['pause_profile']}` |"
            )
        md.append("")

        # Main per-file & per-condition table
        md.append("## 2. Per-File & Per-Condition Results\n")
        md.append("| File | Class | Condition | Upload AI % | Live AI % | Peak AI % | Upload − Live (pp) | Verdict @45% | Flip vs Clean Upload | Uncertain Win | TTFV (s) | Latency Added (s) |")
        md.append("|---|---|---|---:|---:|---:|---:|---|---|---:|---:|---:|")
        for r in rows:
            up_s = f"{r['upload_mean_ai']:.2f}" if r["upload_mean_ai"] is not None else "n/a"
            lv_s = f"{r['mean_ai']:.2f}" if r["mean_ai"] is not None else "n/a"
            pk_s = f"{r['peak_ai']:.2f}" if r["peak_ai"] is not None else "n/a"
            dl_s = fmt_signed(r["upload_minus_live_acc"])
            tt_s = f"{r['ttfv_s']:.2f}" if r["ttfv_s"] is not None else "—"
            la_s = fmt_signed(r["latency_added_s"]) if r["latency_added_s"] is not None else "—"
            md.append(
                f"| `{r['file']}` | {r['class_label']} | `{r['condition']}` | {up_s} | {lv_s} | {pk_s} | `{dl_s}` "
                f"| {r['verdict']} | {'YES' if r['flip_vs_upload_45'] else 'no'} | {r['uncertain_windows']} | {tt_s} | {la_s} |"
            )
        md.append("")

        # Latency by pause profile section
        md.append("## 3. Time-to-First-Scored-Window (TTFV) by Pause Profile\n")
        md.append("| Pause Profile | Files | Legacy TTFV mean (s) | Accumulate TTFV mean (s) | Accumulate TTFV min–max (s) | Mean Latency Added (s) |")
        md.append("|---|---:|---:|---:|---:|---:|")
        for prof in ("continuous", "moderate_pauses", "heavy_pauses"):
            leg_vals = [r["ttfv_s"] for r in rows if r["pause_profile"] == prof and r["condition"] == "live_legacy" and r["ttfv_s"] is not None]
            acc_vals = [r["ttfv_s"] for r in rows if r["pause_profile"] == prof and r["condition"] == "live_accumulate" and r["ttfv_s"] is not None]
            add_vals = [r["latency_added_s"] for r in rows if r["pause_profile"] == prof and r["condition"] == "live_accumulate" and r["latency_added_s"] is not None]
            n_prof = sum(1 for it in items if it["pause_profile"] == prof)
            if n_prof == 0:
                continue
            leg_m = f"{float(np.mean(leg_vals)):.2f}" if leg_vals else "n/a"
            acc_m = f"{float(np.mean(acc_vals)):.2f}" if acc_vals else "n/a"
            acc_rng = f"{min(acc_vals):.2f}–{max(acc_vals):.2f}" if acc_vals else "n/a"
            add_m = fmt_signed(float(np.mean(add_vals))) if add_vals else "n/a"
            md.append(f"| `{prof}` | {n_prof} | {leg_m} | {acc_m} | {acc_rng} | `{add_m}` |")
        md.append("")

        # Per-class counts summary
        md.append("## 4. Per-Class Summary Counts (at fixed 45% threshold)\n")
        md.append("| Class | Condition | Files (`n`) | Genuine Flagged AI | AI-Clone Missed | Uncertain Windows | Mean `Upload − Live` (pp) |")
        md.append("|---|---|---:|---:|---:|---:|---:|")
        all_conds = ["upload", "live_legacy", "live_accumulate", "live_acc_proc_on"] + ([] if args.skip_acoustic else ACOUSTIC_CONDITIONS)
        for cls in sorted(class_counts.keys()):
            for cond in all_conds:
                sub = [r for r in rows if r["class_label"] == cls and r["condition"] == cond]
                if not sub:
                    continue
                n = len(sub)
                gen_sub = [r for r in sub if r["ground_truth"] == "GENUINE"]
                ai_sub = [r for r in sub if r["ground_truth"] == "AI"]
                fp = sum(1 for r in gen_sub if r["verdict"] == "AI")
                fn = sum(1 for r in ai_sub if r["verdict"] != "AI")
                unc = sum(int(r["uncertain_windows"]) for r in sub)
                deltas = [r["upload_minus_live_acc"] for r in sub if r["upload_minus_live_acc"] is not None]
                d_mean = fmt_signed(float(np.mean(deltas))) if deltas else "n/a"
                fp_str = f"{fp}/{len(gen_sub)}" if gen_sub else "n/a"
                fn_str = f"{fn}/{len(ai_sub)}" if ai_sub else "n/a"
                md.append(f"| `{cls}` | `{cond}` | {n} | {fp_str} | {fn_str} | {unc} | `{d_mean}` |")
        md.append("")

        # Optional read-only threshold sweep
        if args.threshold_sweep:
            sweep = build_threshold_sweep(rows)
            md.append("## 5. Read-Only Threshold Sweep (Diagnostic Only — Config Unchanged)\n")
            md.append("| Condition | Threshold (%) | TP | FN | TN | FP | Genuine Flagged AI | AI-Clone Missed |")
            md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
            for s in sweep:
                md.append(
                    f"| `{s['condition']}` | {s['threshold']} | {s['TP']} | {s['FN']} | {s['TN']} | {s['FP']} "
                    f"| {s['genuine_flagged_ai']} | {s['clone_missed']} |"
                )
            md.append("")

        md_text = "\n".join(md)
        md_path = out_dir / "eval_report.md"
        md_path.write_text(md_text)

        print("\n" + md_text)
        print(f"Saved CSV: {csv_path}")
        print(f"Saved Markdown: {md_path}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        # Always restore default accumulate mode so the stack is never left in legacy mode
        try:
            restart_stack_mode("accumulate")
        except Exception as exc:
            print(f"WARNING: could not restore default stack mode: {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()
