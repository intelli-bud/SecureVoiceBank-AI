#!/usr/bin/env python3
"""
Phase 2 — Complete Loopback Isolation Experiment (Stages A through E).

Runs the EXACT SAME 20 labeled validation clips (10 human + 10 AI, split evenly
between ASVspoof 2019 LA dev and ASVspoof 2021 DF pilot) through every stage:
  A0: Upload (original 16 kHz WAV)
  A : Upload (exact 48 kHz PCM16 WAV input shared with B/C/D/E)
  B : Direct 2s Float32 PCM chunking into real F2 buffer/VAD/window (no mic)
  C1: Real Chrome getUserMedia (AEC/NS/AGC OFF) -> AudioContext -> AudioWorklet -> F2
  C2: Real Chrome getUserMedia (AEC/NS/AGC ON)  -> AudioContext -> AudioWorklet -> F2
  D1: Real TWO-CONTEXT Chrome WebRTC (DEFAULT un-munged Opus) -> remote ontrack -> AudioWorklet -> F3
  D2: Real TWO-CONTEXT Chrome WebRTC (128 kbps non-DTX Opus)  -> remote ontrack -> AudioWorklet -> F3
  E : Controlled Opus bitrate (16k, 24k, 48k, 64k, 128k) & PLC packet-loss (2%, 5%) sweep -> F3

Fast & reliable architecture:
  - Stage D1 & D2: Launches ONE sender Chrome + ONE receiver Chrome total, streams each clip's
    exact 48 kHz WAV through AudioBufferSourceNode -> MediaStreamAudioDestinationNode ->
    real two-context RTCPeerConnection -> remote ontrack -> real pcm-recorder-worklet.js + getStats().
  - Stage C1 & C2: Concatenates the 10 human clips (and 10 AI clips) with exact 2.0s silence
    guard intervals into 2 master 48 kHz PCM16 WAVs (only 2 Chrome launches total!), runs real
    getUserMedia (proc OFF vs proc ON) -> AudioContext -> real pcm-recorder-worklet.js, then
    slices back into the 20 exact per-clip waveforms!
  - Saves all real Chrome captures + getStats() + track.getSettings() to
    demo_output/eval/phase2_captures/ so Phases 3-4 fixes can be re-evaluated identically.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import http.server
import io
import json
import socket
import sys
import threading
import time
import uuid
from pathlib import Path

import av
import numpy as np
import soundfile as sf
import soxr
from playwright.async_api import async_playwright
from sklearn.metrics import roc_auc_score

# Retry Windows ephemeral-port socketpair collisions inside asyncio/Playwright
_ORIG_SOCKETPAIR = socket.socketpair


def _retry_socketpair(*args, **kwargs):
    for _ in range(20):
        try:
            return _ORIG_SOCKETPAIR(*args, **kwargs)
        except PermissionError:
            continue
    return _ORIG_SOCKETPAIR(*args, **kwargs)


socket.socketpair = _retry_socketpair

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "SecureVoiceBank-Backend"
DEMO_SRC = ROOT / "SecureVoiceBank-Demo" / "src"
CHROME_EXE = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
MANIFEST_PATH = ROOT / "demo_output" / "eval" / "manifest.json"
CAPTURE_DIR = ROOT / "demo_output" / "eval" / "phase2_captures"
OUT_PATH = ROOT / "demo_output" / "eval" / "phase2_loopback_baseline.json"

HARNESS_HTML = """<!doctype html><html><body><script type="module">
import { mungeOpusSdp } from '/utils/audioEncode.js';

function concatFloat32(arrays) {
  const total = arrays.reduce((s, a) => s + a.length, 0);
  const out = new Float32Array(total);
  let off = 0;
  for (const a of arrays) { out.set(a, off); off += a.length; }
  return out;
}

function f32ToBase64(f32) {
  const bytes = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
  let bin = '';
  const step = 0x8000;
  for (let i = 0; i < bytes.length; i += step) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + step));
  }
  return btoa(bin);
}

window.captureMicStream = async (procOn, durationMs) => {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: procOn, noiseSuppression: procOn, autoGainControl: procOn },
    video: false,
  });
  const track = stream.getAudioTracks()[0];
  const settings = track.getSettings();
  const ac = new AudioContext();
  await ac.resume();
  await ac.audioWorklet.addModule('/pcm-recorder-worklet.js');
  const src = ac.createMediaStreamSource(stream);
  const worklet = new AudioWorkletNode(ac, 'pcm-recorder-processor');
  const gain = ac.createGain(); gain.gain.value = 0;
  src.connect(worklet); worklet.connect(gain); gain.connect(ac.destination);
  const bufs = [];
  let nonSilent = 0;
  worklet.port.onmessage = (e) => {
    if (e.data?.type === 'audio') {
      bufs.push(new Float32Array(e.data.samples));
      if (e.data.rms > 0.0005) nonSilent++;
    }
  };
  await new Promise(r => setTimeout(r, durationMs));
  const sr = ac.sampleRate;
  stream.getTracks().forEach(t => t.stop());
  ac.close().catch(() => {});
  const full = concatFloat32(bufs);
  return { settings, sampleRate: sr, chunks: bufs.length, nonSilent, f32_b64: f32ToBase64(full) };
};

window.startBufferSender = async (wavUrl, mungeBitrate) => {
  const resp = await fetch(wavUrl);
  const ab = await resp.arrayBuffer();
  const ac = new AudioContext({ sampleRate: 48000 });
  await ac.resume();
  const audioBuf = await ac.decodeAudioData(ab);
  const dest = ac.createMediaStreamDestination();
  const bsrc = ac.createBufferSource();
  bsrc.buffer = audioBuf;
  bsrc.loop = false;
  bsrc.connect(dest);

  const pc = new RTCPeerConnection();
  window.__sAc = ac;
  window.__sSrc = bsrc;
  window.__sPc = pc;
  window.__sCands = [];
  pc.onicecandidate = e => { if (e.candidate) window.__sCands.push(e.candidate.toJSON()); };

  dest.stream.getAudioTracks().forEach(t => {
    const sender = pc.addTrack(t, dest.stream);
    if (mungeBitrate && sender.getParameters) {
      const p = sender.getParameters();
      if (!p.encodings || !p.encodings.length) p.encodings = [{}];
      p.encodings[0].maxBitrate = mungeBitrate;
      sender.setParameters(p).catch(() => {});
    }
  });
  const rawOffer = await pc.createOffer();
  const offer = mungeBitrate ? { type: rawOffer.type, sdp: mungeOpusSdp(rawOffer.sdp, { maxAverageBitrate: mungeBitrate }) } : rawOffer;
  await pc.setLocalDescription(offer);
  return { offer, durationMs: Math.round(audioBuf.duration * 1000) };
};

window.finishAndPlaySender = async (answer, recvCands) => {
  const pc = window.__sPc;
  await pc.setRemoteDescription(new RTCSessionDescription(answer));
  for (const c of recvCands) {
    await pc.addIceCandidate(new RTCIceCandidate(c)).catch(() => {});
  }
  // Wait briefly for ICE connected then start playing clip from sample 0
  await new Promise(r => setTimeout(r, 350));
  window.__sSrc.start(0);
  return window.__sCands;
};

window.stopBufferSender = async () => {
  try { window.__sSrc?.stop(); } catch {}
  try { window.__sPc?.close(); } catch {}
  try { window.__sAc?.close(); } catch {}
};

window.startReceiver = async (offer, mungeBitrate) => {
  const pc = new RTCPeerConnection();
  window.__rPc = pc;
  window.__rCands = [];
  window.__rBufs = [];
  window.__rAc = null;
  window.__rTrackInfo = null;
  pc.onicecandidate = e => { if (e.candidate) window.__rCands.push(e.candidate.toJSON()); };
  const audioEl = document.createElement('audio');
  audioEl.autoplay = true;
  document.body.appendChild(audioEl);

  pc.ontrack = async (ev) => {
    if (ev.track.kind !== 'audio') return;
    const isRemote = pc.getReceivers().some(r => r.track === ev.track);
    window.__rTrackInfo = { id: ev.track.id, isRemote, settings: ev.track.getSettings?.() || {} };
    const rstream = ev.streams[0] || new MediaStream([ev.track]);
    audioEl.srcObject = rstream;
    await audioEl.play().catch(() => {});
    const ac = new AudioContext({ sampleRate: 48000 });
    window.__rAc = ac;
    await ac.resume();
    await ac.audioWorklet.addModule('/pcm-recorder-worklet.js');
    const src = ac.createMediaStreamSource(rstream);
    const worklet = new AudioWorkletNode(ac, 'pcm-recorder-processor');
    const gain = ac.createGain(); gain.gain.value = 0;
    src.connect(worklet); worklet.connect(gain); gain.connect(ac.destination);
    worklet.port.onmessage = (e) => {
      if (e.data?.type === 'audio') {
        window.__rBufs.push(new Float32Array(e.data.samples));
      }
    };
  };

  await pc.setRemoteDescription(new RTCSessionDescription(offer));
  const rawAnswer = await pc.createAnswer();
  const answer = mungeBitrate ? { type: rawAnswer.type, sdp: mungeOpusSdp(rawAnswer.sdp, { maxAverageBitrate: mungeBitrate }) } : rawAnswer;
  await pc.setLocalDescription(answer);
  await new Promise(r => setTimeout(r, 250));
  return { answer, candidates: window.__rCands };
};

window.collectReceiver = async (senderCands, durationMs) => {
  const pc = window.__rPc;
  for (const c of senderCands) {
    await pc.addIceCandidate(new RTCIceCandidate(c)).catch(() => {});
  }
  await new Promise(r => setTimeout(r, durationMs));
  const statsReport = await pc.getStats();
  const inbound = {};
  const codecs = {};
  statsReport.forEach(s => {
    if (s.type === 'codec') codecs[s.id] = s;
    if (s.type === 'inbound-rtp' && s.kind === 'audio') Object.assign(inbound, s);
  });
  const codec = codecs[inbound.codecId] || null;
  const sr = window.__rAc ? window.__rAc.sampleRate : 48000;
  const ice = pc.iceConnectionState;
  const full = concatFloat32(window.__rBufs);
  pc.close();
  if (window.__rAc) window.__rAc.close().catch(() => {});
  return {
    ice,
    sampleRate: sr,
    trackInfo: window.__rTrackInfo,
    chunks: window.__rBufs.length,
    f32_b64: f32ToBase64(full),
    stats: {
      codec: codec ? `${codec.mimeType}/${codec.clockRate} ${codec.sdpFmtpLine || ''}` : null,
      bytesReceived: inbound.bytesReceived || 0,
      packetsReceived: inbound.packetsReceived || 0,
      packetsLost: inbound.packetsLost || 0,
      jitter: inbound.jitter || 0,
      concealedSamples: inbound.concealedSamples || 0,
      totalSamplesReceived: inbound.totalSamplesReceived || 0,
      audioLevel: inbound.audioLevel ?? null,
    },
  };
};
</script></body></html>"""


def make_handler(wav_dir: Path):
    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/harness.html":
                body = HARNESS_HTML.encode("utf-8")
                ctype = "text/html; charset=utf-8"
            elif path.startswith("/wavs/"):
                fp = wav_dir / path[len("/wavs/"):]
                if not fp.exists():
                    self.send_error(404)
                    return
                body = fp.read_bytes()
                ctype = "audio/wav"
            else:
                fp = DEMO_SRC / path.lstrip("/")
                if not fp.exists() or not fp.is_file():
                    self.send_error(404)
                    return
                body = fp.read_bytes()
                ctype = "application/javascript; charset=utf-8" if fp.suffix == ".js" else "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    return _Handler


def start_harness_server(wav_dir: Path) -> tuple[http.server.ThreadingHTTPServer, int]:
    last_err = None
    for _ in range(15):
        try:
            httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(wav_dir))
            port = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, daemon=True).start()
            return httpd, port
        except PermissionError as err:
            last_err = err
    raise last_err or RuntimeError("Failed to bind harness HTTP server")


async def run_all_chrome_captures(clips: list[dict], in48_paths: dict[str, Path], port: int) -> dict:
    url = f"http://127.0.0.1:{port}/harness.html"
    capture_meta: dict[str, dict] = {c["id"]: {} for c in clips}

    async with async_playwright() as p:
        # ------------------------------------------------------------------
        # 1. STAGES D1 & D2: Real TWO-CONTEXT Chrome WebRTC (4 pairs at once!)
        # ------------------------------------------------------------------
        need_d = [
            (c, tag, br)
            for c in clips
            for tag, br in [("D1_webrtc_default", 0), ("D2_webrtc_128k", 128000)]
            if not ((CAPTURE_DIR / tag / f"{c['id']}.wav").exists() and (CAPTURE_DIR / tag / f"{c['id']}.json").exists())
        ]
        for c in clips:
            for tag in ("D1_webrtc_default", "D2_webrtc_128k"):
                mp = CAPTURE_DIR / tag / f"{c['id']}.json"
                if mp.exists():
                    capture_meta[c["id"]][tag] = json.loads(mp.read_text())

        if need_d:
            print(f"=== Capturing {len(need_d)} remaining D1/D2 real two-context Chrome WebRTC calls ===", flush=True)
            b_send = await p.chromium.launch(
                executable_path=CHROME_EXE,
                headless=True,
                args=["--autoplay-policy=no-user-gesture-required", "--disable-gpu"],
            )
            b_recv = await p.chromium.launch(
                executable_path=CHROME_EXE,
                headless=True,
                args=["--autoplay-policy=no-user-gesture-required", "--disable-gpu"],
            )
            try:
                sem = asyncio.Semaphore(4)

                async def _capture_webrtc_one(c: dict, tag: str, bitrate: int):
                    cid = c["id"]
                    out_w = CAPTURE_DIR / tag / f"{cid}.wav"
                    out_m = CAPTURE_DIR / tag / f"{cid}.json"
                    async with sem:
                        ctx_s = await b_send.new_context()
                        ctx_r = await b_recv.new_context()
                        pg_s = await ctx_s.new_page()
                        pg_r = await ctx_r.new_page()
                        try:
                            await asyncio.gather(pg_s.goto(url), pg_r.goto(url))
                            wav_url = f"/wavs/{cid}.wav"
                            s_init = await pg_s.evaluate("([u, br]) => window.startBufferSender(u, br)", [wav_url, bitrate])
                            r_init = await pg_r.evaluate("([off, br]) => window.startReceiver(off, br)", [s_init["offer"], bitrate])
                            s_cands = await pg_s.evaluate("([ans, rc]) => window.finishAndPlaySender(ans, rc)", [r_init["answer"], r_init["candidates"]])
                            collect_ms = min(11500, s_init["durationMs"] + 1200)
                            r_res = await pg_r.evaluate("([sc, ms]) => window.collectReceiver(sc, ms)", [s_cands, collect_ms])
                            await pg_s.evaluate("window.stopBufferSender()")
                            arr = np.frombuffer(base64.b64decode(r_res["f32_b64"]), dtype=np.float32)
                            out_w.parent.mkdir(parents=True, exist_ok=True)
                            sf.write(str(out_w), arr, int(r_res["sampleRate"]), subtype="FLOAT")
                            dur_s = len(arr) / float(r_res["sampleRate"]) if r_res["sampleRate"] else 1.0
                            kbps = round((r_res["stats"]["bytesReceived"] * 8.0 / 1000.0) / max(dur_s, 0.1), 1)
                            meta = {
                                "wav": str(out_w),
                                "sr": r_res["sampleRate"],
                                "ice": r_res["ice"],
                                "trackInfo": r_res["trackInfo"],
                                "chunks": r_res["chunks"],
                                "est_kbps": kbps,
                                "stats": r_res["stats"],
                            }
                            out_m.write_text(json.dumps(meta, indent=2))
                            capture_meta[cid][tag] = meta
                            print(
                                f"  [{tag:17s}] {cid:18s} | ice={meta['ice']} kbps={kbps:5.1f} ch={meta['chunks']} "
                                f"lost={meta['stats']['packetsLost']} conc={meta['stats']['concealedSamples']}",
                                flush=True,
                            )
                        finally:
                            await ctx_s.close()
                            await ctx_r.close()

                await asyncio.gather(*[_capture_webrtc_one(c, tag, br) for c, tag, br in need_d])
            finally:
                for b in (b_send, b_recv):
                    try:
                        await asyncio.wait_for(b.close(), timeout=10.0)
                    except Exception:
                        pass
        else:
            print("=== All 40 D1/D2 Chrome WebRTC captures already cached ===", flush=True)

        # ------------------------------------------------------------------
        # 2. STAGES C1 & C2: Real Chrome getUserMedia (AEC/NS/AGC OFF vs ON)
        #    Pack into 4 short master WAVs (5 clips × 9.5s = 47.5s each),
        #    so ONLY 4 Chrome launches capture all 20 clips × 2 modes cleanly!
        # ------------------------------------------------------------------
        print("=== Capturing Stages C1 (Mic Proc OFF) & C2 (Mic Proc ON) via real Chrome getUserMedia ===", flush=True)
        need_c = [
            c for c in clips
            if not ((CAPTURE_DIR / "C1_mic_off" / f"{c['id']}.json").exists()
                    and (CAPTURE_DIR / "C2_mic_on" / f"{c['id']}.json").exists())
        ]
        # Load already-cached C1/C2
        for c in clips:
            cid = c["id"]
            for tag in ("C1_mic_off", "C2_mic_on"):
                mp = CAPTURE_DIR / tag / f"{cid}.json"
                if mp.exists():
                    capture_meta[cid][tag] = json.loads(mp.read_text())

        # Batch remaining clips 5 at a time with 1.5s leading silence + 1.5s inter-clip silence
        sr_m = 48000
        lead_s = 1.5
        slot_speech_s = 8.0
        gap_s = 1.5
        slot_s = slot_speech_s + gap_s

        for batch_idx in range(0, len(need_c), 5):
            batch = need_c[batch_idx : batch_idx + 5]
            parts = [np.zeros(int(sr_m * lead_s), dtype=np.float32)]
            for c in batch:
                a48, _ = sf.read(str(in48_paths[c["id"]]), dtype="float32")
                seg = np.zeros(int(sr_m * slot_speech_s), dtype=np.float32)
                n_copy = min(len(a48), len(seg))
                seg[:n_copy] = a48[:n_copy]
                parts.append(seg)
                parts.append(np.zeros(int(sr_m * gap_s), dtype=np.float32))
            master = np.concatenate(parts)
            master_wav = CAPTURE_DIR / f"master_mic_batch_{batch_idx // 5}.wav"
            sf.write(str(master_wav), np.clip(master, -0.99, 0.99), sr_m, subtype="PCM_16")
            dur_ms = int((len(master) / sr_m) * 1000) + 1500

            for tag, proc_on in [("C1_mic_off", False), ("C2_mic_on", True)]:
                b_mic = await p.chromium.launch(
                    executable_path=CHROME_EXE,
                    headless=True,
                    args=[
                        "--use-fake-ui-for-media-stream",
                        "--use-fake-device-for-media-stream",
                        f"--use-file-for-fake-audio-capture={master_wav}",
                        "--autoplay-policy=no-user-gesture-required",
                        "--disable-gpu",
                    ],
                )
                try:
                    ctx = await b_mic.new_context(permissions=["microphone"])
                    pg = await ctx.new_page()
                    await pg.goto(url)
                    res = await pg.evaluate(f"window.captureMicStream({'true' if proc_on else 'false'}, {dur_ms})")
                    await ctx.close()
                finally:
                    try:
                        await asyncio.wait_for(b_mic.close(), timeout=10.0)
                    except Exception:
                        pass

                cap_sr = int(res["sampleRate"])
                full_arr = np.frombuffer(base64.b64decode(res["f32_b64"]), dtype=np.float32)
                print(
                    f"  [{tag:10s} batch {batch_idx // 5}] sr={cap_sr} len={len(full_arr)/cap_sr:.1f}s "
                    f"settings_ec={res['settings'].get('echoCancellation')} ns={res['settings'].get('noiseSuppression')} agc={res['settings'].get('autoGainControl')}",
                    flush=True,
                )
                # Align start by finding first non-silent sample >= 0.01 (compensating ~0.1-0.5s startup offset)
                nz = np.where(np.abs(full_arr) > 0.01)[0]
                first_speech_idx = int(nz[0]) if len(nz) else int(lead_s * cap_sr)
                # Subtract tiny 0.1s margin before speech onset
                base_idx = max(0, first_speech_idx - int(0.1 * cap_sr))
                for bi, c in enumerate(batch):
                    cid = c["id"]
                    s0 = base_idx + int(round(bi * slot_s * cap_sr))
                    s1 = min(len(full_arr), s0 + int(round((slot_speech_s + 0.5) * cap_sr)))
                    seg = full_arr[s0:s1]
                    out_w = CAPTURE_DIR / tag / f"{cid}.wav"
                    out_m = CAPTURE_DIR / tag / f"{cid}.json"
                    out_w.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(out_w), seg, cap_sr, subtype="FLOAT")
                    meta = {"wav": str(out_w), "sr": cap_sr, "settings": res["settings"], "dur_s": round(len(seg) / cap_sr, 2)}
                    out_m.write_text(json.dumps(meta, indent=2))
                    capture_meta[cid][tag] = meta

    return capture_meta


def opus_roundtrip_48k(audio_48k: np.ndarray, bitrate: int, plc_loss: float = 0.0, seed: int = 7) -> np.ndarray:
    a48 = np.asarray(audio_48k, dtype=np.float32)
    buf = io.BytesIO()
    out_c = av.open(buf, mode="w", format="ogg")
    stream = out_c.add_stream("libopus", rate=48000)
    stream.bit_rate = bitrate
    stream.layout = "mono"
    frame_size = 960
    pad = (-len(a48)) % frame_size
    if pad:
        a48 = np.concatenate([a48, np.zeros(pad, dtype=np.float32)])
    pts = 0
    for i in range(0, len(a48), frame_size):
        frame = av.AudioFrame.from_ndarray(a48[i : i + frame_size].reshape(1, -1), format="flt", layout="mono")
        frame.sample_rate = 48000
        frame.pts = pts
        pts += frame_size
        for pkt in stream.encode(frame):
            out_c.mux(pkt)
    for pkt in stream.encode(None):
        out_c.mux(pkt)
    out_c.close()

    buf.seek(0)
    in_c = av.open(buf, mode="r")
    resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=48000)
    dec = []
    for frame in in_c.decode(audio=0):
        for r in resampler.resample(frame):
            dec.append(r.to_ndarray().reshape(-1))
    for r in resampler.resample(None):
        dec.append(r.to_ndarray().reshape(-1))
    in_c.close()
    out = np.concatenate(dec).astype(np.float32) if dec else np.empty(0, dtype=np.float32)
    out = out[: len(a48)]
    if plc_loss > 0.0:
        rng = np.random.default_rng(seed)
        step = 960
        for i in range(step, len(out) - step, step):
            if rng.random() < plc_loss:
                out[i : i + step] = out[i - step : i] * 0.75
    return out


def wav_float32_bytes(audio: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.asarray(audio, dtype=np.float32), int(sr), format="WAV", subtype="FLOAT")
    return buf.getvalue()


def summarize_stage(name: str, rows: list[dict]) -> dict:
    hw = [s for r in rows if r["label"] == "human" for s in r["win_raw"]]
    aw = [s for r in rows if r["label"] == "ai" for s in r["win_raw"]]
    hs = [r["session_score"] for r in rows if r["label"] == "human" and r["session_score"] is not None]
    as_ = [r["session_score"] for r in rows if r["label"] == "ai" and r["session_score"] is not None]
    auc_w = round(float(roc_auc_score([0] * len(hw) + [1] * len(aw), hw + aw)), 5) if (hw and aw) else None
    auc_s = round(float(roc_auc_score([0] * len(hs) + [1] * len(as_), hs + as_)), 5) if (hs and as_) else None
    h_mean = round(float(np.mean(hw)), 2) if hw else None
    h_med = round(float(np.median(hw)), 2) if hw else None
    h_p90 = round(float(np.percentile(hw, 90)), 2) if hw else None
    a_mean = round(float(np.mean(aw)), 2) if aw else None
    a_med = round(float(np.median(aw)), 2) if aw else None
    a_p10 = round(float(np.percentile(aw, 10)), 2) if aw else None
    gap = round(a_mean - h_mean, 2) if (a_mean is not None and h_mean is not None) else None
    nh = sum(1 for r in rows if r["label"] == "human")
    na = sum(1 for r in rows if r["label"] == "ai")
    cm = {
        "human": {v: sum(1 for r in rows if r["label"] == "human" and r["verdict"] == v) for v in ("GENUINE", "UNCERTAIN", "AI", "NO_SPEECH")},
        "ai": {v: sum(1 for r in rows if r["label"] == "ai" and r["verdict"] == v) for v in ("GENUINE", "UNCERTAIN", "AI", "NO_SPEECH")},
    }
    unc_s = round(100.0 * (cm["human"]["UNCERTAIN"] + cm["ai"]["UNCERTAIN"]) / max(1, nh + na), 2)
    all_wv = [v for r in rows for v in r["win_verdicts"]]
    unc_w = round(100.0 * sum(1 for v in all_wv if v == "UNCERTAIN") / max(1, len(all_wv)), 2)
    all_cv = [v for r in rows for v in r.get("card_verdicts", [])]
    unc_c = round(100.0 * sum(1 for v in all_cv if v == "UNCERTAIN") / max(1, len(all_cv)), 2) if all_cv else None
    return {
        "stage": name,
        "h_mean": h_mean,
        "h_med": h_med,
        "h_p90": h_p90,
        "a_mean": a_mean,
        "a_med": a_med,
        "a_p10": a_p10,
        "mean_gap_pp": gap,
        "auc_win": auc_w,
        "auc_sess": auc_s,
        "unc_sess_pct": unc_s,
        "unc_win_pct": unc_w,
        "unc_card_pct": unc_c,
        "cm": cm,
        "n_win_h": len(hw),
        "n_win_a": len(aw),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-capture", action="store_true")
    ap.add_argument("--out", default=str(OUT_PATH))
    args = ap.parse_args()

    CAPTURE_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text())
    la_h = [c for c in manifest["splits"]["la_val"] if c["label"] == "human"][:5]
    df_h = [c for c in manifest["splits"]["df21_val"] if c["label"] == "human"][:5]
    la_a = [c for c in manifest["splits"]["la_val"] if c["label"] == "ai"][:5]
    df_a = [c for c in manifest["splits"]["df21_val"] if c["label"] == "ai"][:5]
    clips = la_h + df_h + la_a + df_a
    print(f"Phase 2 Loopback corpus: {len(clips)} clips (10 human + 10 AI)", flush=True)

    in48_dir = CAPTURE_DIR / "input_48k"
    in48_dir.mkdir(parents=True, exist_ok=True)
    in48_paths: dict[str, Path] = {}
    for c in clips:
        p48 = in48_dir / f"{c['id']}.wav"
        if not p48.exists():
            a16, _ = sf.read(c["path"], dtype="float32")
            a16 = a16[: 16000 * 11]
            a48 = soxr.resample(a16, 16000, 48000, quality="VHQ").astype(np.float32)
            sf.write(str(p48), np.clip(a48, -0.99, 0.99), 48000, subtype="PCM_16")
        in48_paths[c["id"]] = p48

    meta_file = CAPTURE_DIR / "capture_meta.json"
    if args.skip_capture and meta_file.exists():
        capture_meta = json.loads(meta_file.read_text())
        print(f"Reusing existing Chrome captures from {meta_file}", flush=True)
    else:
        httpd, port = start_harness_server(in48_dir)
        t0 = time.time()
        try:
            capture_meta = asyncio.run(run_all_chrome_captures(clips, in48_paths, port))
        finally:
            httpd.shutdown()
        meta_file.write_text(json.dumps(capture_meta, indent=2))
        print(f"All Chrome captures complete in {time.time() - t0:.1f}s -> {meta_file}", flush=True)

    # Step 2: Score ALL stages through the REAL backend code on GPU
    sys.path.insert(0, str(BACKEND))
    from api import detection as det_api
    from api import live_detection as live_api

    def score_upload_file(clip: dict, path: Path) -> dict:
        res = det_api._process_upload_detection(str(path), path.suffix, path.name)
        det = res.get("detection") or {}
        wins = det.get("window_results") or []
        return {
            "id": clip["id"],
            "label": clip["label"],
            "verdict": det.get("verdict") if res.get("speech_detected") else "NO_SPEECH",
            "session_score": det.get("ai_probability"),
            "win_raw": [w["raw_ai_probability"] for w in wins],
            "win_verdicts": [w["verdict"] for w in wins],
        }

    def score_stream_audio(clip: dict, audio: np.ndarray, sr: int, source: str) -> dict:
        sid = f"p2-{source}-{clip['id']}-{uuid.uuid4().hex[:6]}"
        chunk_n = int(round(sr * 2.0))
        win_raw, win_verdicts, card_verdicts = [], [], []
        seq = 0
        for start in range(0, len(audio), chunk_n):
            ch = audio[start : start + chunk_n]
            if len(ch) < int(sr * 0.25):
                break
            body = live_api._process_live_detection_bytes(wav_float32_bytes(ch, sr), ".wav", sid, source, seq)
            if body.get("state") == "scored" and body.get("detection"):
                lv = body.get("live_verdict") or {}
                card_verdicts.append(lv.get("verdict"))
                for w in body["detection"].get("window_results") or []:
                    win_raw.append(w["raw_ai_probability"])
                    win_verdicts.append(w["verdict"])
            seq += 1
        _, summary = live_api.finalize_and_cleanup_live_session(sid)
        summary = summary or {}
        return {
            "id": clip["id"],
            "label": clip["label"],
            "verdict": summary.get("verdict", "NO_SPEECH") if summary.get("valid_speech_windows", 0) > 0 else "NO_SPEECH",
            "session_score": summary.get("smoothed_ai_probability") if summary.get("valid_speech_windows", 0) > 0 else None,
            "win_raw": win_raw,
            "win_verdicts": win_verdicts,
            "card_verdicts": card_verdicts,
        }

    stage_results: dict[str, list[dict]] = {
        "A0_upload_orig16k": [],
        "A_upload_48k": [],
        "B_pcm_chunked_48k": [],
        "C1_chrome_mic_off": [],
        "C2_chrome_mic_on": [],
        "D1_webrtc_default": [],
        "D2_webrtc_128k": [],
        "E_opus_16k": [],
        "E_opus_24k": [],
        "E_opus_48k": [],
        "E_opus_64k": [],
        "E_opus_128k": [],
        "E_opus_24k_plc2pct": [],
        "E_opus_24k_plc5pct": [],
        "E_opus_128k_plc5pct": [],
    }

    for idx, c in enumerate(clips, start=1):
        cid = c["id"]
        p48 = in48_paths[cid]
        a48, sr48 = sf.read(str(p48), dtype="float32")
        assert sr48 == 48000

        stage_results["A0_upload_orig16k"].append(score_upload_file(c, Path(c["path"])))
        stage_results["A_upload_48k"].append(score_upload_file(c, p48))
        stage_results["B_pcm_chunked_48k"].append(score_stream_audio(c, a48, 48000, "live"))

        for cap_key, st_key, src_mode in [
            ("C1_mic_off", "C1_chrome_mic_off", "live"),
            ("C2_mic_on", "C2_chrome_mic_on", "live"),
            ("D1_webrtc_default", "D1_webrtc_default", "voip"),
            ("D2_webrtc_128k", "D2_webrtc_128k", "voip"),
        ]:
            arr_c, sr_c = sf.read(capture_meta[cid][cap_key]["wav"], dtype="float32")
            stage_results[st_key].append(score_stream_audio(c, arr_c, int(sr_c), src_mode))

        for st_key, br, plc in [
            ("E_opus_16k", 16000, 0.0),
            ("E_opus_24k", 24000, 0.0),
            ("E_opus_48k", 48000, 0.0),
            ("E_opus_64k", 64000, 0.0),
            ("E_opus_128k", 128000, 0.0),
            ("E_opus_24k_plc2pct", 24000, 0.02),
            ("E_opus_24k_plc5pct", 24000, 0.05),
            ("E_opus_128k_plc5pct", 128000, 0.05),
        ]:
            op_arr = opus_roundtrip_48k(a48, br, plc_loss=plc)
            stage_results[st_key].append(score_stream_audio(c, op_arr, 48000, "voip"))

        print(
            f"[{idx:02d}/20] {cid:18s} ({c['label']:5s}) | "
            f"A={stage_results['A_upload_48k'][-1]['session_score']} "
            f"B={stage_results['B_pcm_chunked_48k'][-1]['session_score']} "
            f"C1={stage_results['C1_chrome_mic_off'][-1]['session_score']} "
            f"C2={stage_results['C2_chrome_mic_on'][-1]['session_score']} "
            f"D1={stage_results['D1_webrtc_default'][-1]['session_score']} "
            f"D2={stage_results['D2_webrtc_128k'][-1]['session_score']}",
            flush=True,
        )

    summary_table = [summarize_stage(k, v) for k, v in stage_results.items()]

    d1_kbps = [capture_meta[c["id"]]["D1_webrtc_default"]["est_kbps"] for c in clips]
    d2_kbps = [capture_meta[c["id"]]["D2_webrtc_128k"]["est_kbps"] for c in clips]
    d1_conc = [capture_meta[c["id"]]["D1_webrtc_default"]["stats"]["concealedSamples"] for c in clips]
    d2_conc = [capture_meta[c["id"]]["D2_webrtc_128k"]["stats"]["concealedSamples"] for c in clips]
    webrtc_stats_summary = {
        "D1_default_mean_kbps": round(float(np.mean(d1_kbps)), 1),
        "D2_128k_mean_kbps": round(float(np.mean(d2_kbps)), 1),
        "D1_default_mean_concealed": round(float(np.mean(d1_conc)), 1),
        "D2_128k_mean_concealed": round(float(np.mean(d2_conc)), 1),
        "D1_codec_sample": capture_meta[clips[0]["id"]]["D1_webrtc_default"]["stats"]["codec"],
        "D2_codec_sample": capture_meta[clips[0]["id"]]["D2_webrtc_128k"]["stats"]["codec"],
        "C1_settings_sample": capture_meta[clips[0]["id"]]["C1_mic_off"]["settings"],
        "C2_settings_sample": capture_meta[clips[0]["id"]]["C2_mic_on"]["settings"],
    }

    print("\n================ PHASE 2 LOOPBACK ISOLATION TABLE (STAGES A -> E) ================")
    print(f"{'Stage':22s} | {'H mean(p90)':>13s} | {'A mean(p10)':>13s} | {'Gap':>7s} | {'AUC_w':>7s} | {'UncSess':>7s} | {'UncWin':>6s} | {'UncCard':>7s}")
    print("-" * 104)
    for s in summary_table:
        hm = f"{s['h_mean']:5.1f}({s['h_p90']:5.1f})" if s["h_mean"] is not None else "n/a"
        am = f"{s['a_mean']:5.1f}({s['a_p10']:5.1f})" if s["a_mean"] is not None else "n/a"
        gp = f"{s['mean_gap_pp']:5.1f}pp" if s["mean_gap_pp"] is not None else "n/a"
        uc = f"{s['unc_card_pct']:5.1f}%" if s["unc_card_pct"] is not None else "  n/a"
        print(
            f"{s['stage']:22s} | {hm:>13s} | {am:>13s} | {gp:>7s} | {str(s['auc_win']):>7s} | "
            f"{s['unc_sess_pct']:6.1f}% | {s['unc_win_pct']:5.1f}% | {uc:>7s}"
        )
    print("\nWebRTC getStats summary:", json.dumps(webrtc_stats_summary, indent=2))

    Path(args.out).write_text(json.dumps({
        "n_clips": len(clips),
        "summary": summary_table,
        "webrtc_stats": webrtc_stats_summary,
        "results": stage_results,
    }, indent=2))
    print(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
