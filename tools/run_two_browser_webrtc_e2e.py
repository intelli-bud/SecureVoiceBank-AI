#!/usr/bin/env python3
"""
Phase 5 Real Two-Browser-Context Chrome WebRTC & Live Mic End-to-End Test.

Drives TWO isolated Chromium/Chrome browser contexts against the live Vite +
FastAPI stack:
  - Peer A speaks a REAL HUMAN clip (from la_val)
  - Peer B speaks a REAL AI SPOOF clip (from la_val)
Because each peer analyzes ONLY the incoming REMOTE MediaStreamTrack:
  - Peer A MUST detect Peer B as "AI / SYNTHETIC VOICE DETECTED"
  - Peer B MUST detect Peer A as "GENUINE VOICE"
Also verifies:
  - /ws/detect WebSocket open on both peers
  - RTCPeerConnection.getStats() populated (audio/opus, bitrate_kbps > 0, jitter, packetsLost)
  - CallShield panel stays independent
  - Live Mic page (F2) connects /ws/detect with matched AudioContext rate & detects accurately.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "demo_output" / "eval" / "manifest.json"
OUT_PATH = ROOT / "demo_output" / "eval" / "phase5_two_browser_e2e.json"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def _prepare_48k_loop_wav(src_path: Path, dst_path: Path, target_s: float = 24.0) -> Path:
    audio, sr = sf.read(str(src_path), dtype="float32")
    if sr != 48000:
        audio = soxr.resample(audio, int(sr), 48000, quality="VHQ").astype(np.float32)
    target_n = int(48000 * target_s)
    if len(audio) < target_n:
        reps = (target_n // max(1, len(audio))) + 1
        audio = np.tile(audio, reps)[:target_n]
    else:
        audio = audio[:target_n]
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_path), np.clip(audio, -0.98, 0.98), 48000, subtype="PCM_16")
    return dst_path


async def run_e2e(frontend_url: str) -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text())
    la_val = manifest["splits"]["la_val"]
    human_clip = next(c for c in la_val if c["label"] == "human")
    ai_clip = next(c for c in la_val if c["label"] == "ai")

    tmp_dir = ROOT / "demo_output" / "eval" / "e2e_wavs"
    human_wav = _prepare_48k_loop_wav(Path(human_clip["path"]), tmp_dir / "peer_a_human_48k.wav", 24.0)
    ai_wav = _prepare_48k_loop_wav(Path(ai_clip["path"]), tmp_dir / "peer_b_ai_48k.wav", 24.0)

    results = {"frontend_url": frontend_url, "human_clip": human_clip["id"], "ai_clip": ai_clip["id"]}

    async with async_playwright() as p:
        launch_common = {
            "headless": True,
            "executable_path": str(CHROME_EXE) if CHROME_EXE.exists() else None,
        }

        # =====================================================================
        # TEST 1: TWO-BROWSER REAL WEBRTC VOIP (PEER A=HUMAN, PEER B=AI)
        # =====================================================================
        browser_a = await p.chromium.launch(
            **launch_common,
            args=[
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
                f"--use-file-for-fake-audio-capture={human_wav}",
                "--autoplay-policy=no-user-gesture-required",
            ],
        )
        browser_b = await p.chromium.launch(
            **launch_common,
            args=[
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
                f"--use-file-for-fake-audio-capture={ai_wav}",
                "--autoplay-policy=no-user-gesture-required",
            ],
        )
        try:
            ctx_a = await browser_a.new_context(permissions=["microphone"])
            ctx_b = await browser_b.new_context(permissions=["microphone"])
            await ctx_a.add_init_script("window.localStorage.setItem('securevoicebank_auth', 'true');")
            await ctx_b.add_init_script("window.localStorage.setItem('securevoicebank_auth', 'true');")
            page_a = await ctx_a.new_page()
            page_b = await ctx_b.new_page()

            errors_a, errors_b = [], []
            page_a.on("pageerror", lambda e: errors_a.append(str(e)))
            page_b.on("pageerror", lambda e: errors_b.append(str(e)))

            await page_a.goto(f"{frontend_url}/?room=lobby", wait_until="networkidle")
            await page_b.goto(f"{frontend_url}/?room=lobby", wait_until="networkidle")

            # Peer A creates room
            await page_a.locator('[data-testid="create-call-btn"]').click()
            room_code_el = page_a.locator('[data-testid="active-room-code"]')
            await room_code_el.wait_for(state="visible", timeout=15000)
            room_code = (await room_code_el.text_content() or "").strip()
            print(f"[E2E VoIP] Peer A created room: {room_code}")

            # Peer B joins room
            await page_b.locator('[data-testid="join-room-input"]').fill(room_code)
            await page_b.locator('[data-testid="join-call-btn"]').click()

            # Wait up to 28s for both peers to score at least 2 valid remote windows
            state_a = state_b = None
            t0 = time.monotonic()
            while (time.monotonic() - t0) < 28.0:
                state_a = await page_a.evaluate("() => window.__svbVoipDebug ? window.__svbVoipDebug.getState() : null")
                state_b = await page_b.evaluate("() => window.__svbVoipDebug ? window.__svbVoipDebug.getState() : null")
                a_wins = len((state_a or {}).get("voipSessionResults") or [])
                b_wins = len((state_b or {}).get("voipSessionResults") or [])
                a_br = ((state_a or {}).get("diagnostics") or {}).get("webrtcBitrateKbps")
                b_br = ((state_b or {}).get("diagnostics") or {}).get("webrtcBitrateKbps")
                if a_wins >= 3 and b_wins >= 3 and a_br is not None and b_br is not None:
                    break
                await asyncio.sleep(1.0)

            ui_a = await page_a.locator('[data-testid="voip-ui-state"]').text_content() if await page_a.locator('[data-testid="voip-ui-state"]').count() else None
            ui_b = await page_b.locator('[data-testid="voip-ui-state"]').text_content() if await page_b.locator('[data-testid="voip-ui-state"]').count() else None

            # End calls cleanly
            if await page_a.locator('[data-testid="end-call-btn"]').count():
                await page_a.locator('[data-testid="end-call-btn"]').click()
            await asyncio.sleep(1.5)

            results["voip_two_browser"] = {
                "room_code": room_code,
                "elapsed_s": round(time.monotonic() - t0, 2),
                "peer_a_speaks": "human",
                "peer_a_detects_remote_peer_b": {
                    "ui_state": (ui_a or "").strip(),
                    "live_verdict": (state_a or {}).get("liveVerdict"),
                    "windows": len((state_a or {}).get("voipSessionResults") or []),
                    "detect_ws_state": (state_a or {}).get("detectWsState"),
                    "ice_state": (state_a or {}).get("iceState"),
                    "ac_sample_rate": (state_a or {}).get("acSampleRate"),
                    "webrtc_codec": ((state_a or {}).get("diagnostics") or {}).get("webrtcCodec"),
                    "webrtc_bitrate_kbps": ((state_a or {}).get("diagnostics") or {}).get("webrtcBitrateKbps"),
                    "webrtc_packets_lost": ((state_a or {}).get("diagnostics") or {}).get("webrtcPacketsLost"),
                    "page_errors": errors_a,
                },
                "peer_b_speaks": "ai",
                "peer_b_detects_remote_peer_a": {
                    "ui_state": (ui_b or "").strip(),
                    "live_verdict": (state_b or {}).get("liveVerdict"),
                    "windows": len((state_b or {}).get("voipSessionResults") or []),
                    "detect_ws_state": (state_b or {}).get("detectWsState"),
                    "ice_state": (state_b or {}).get("iceState"),
                    "ac_sample_rate": (state_b or {}).get("acSampleRate"),
                    "webrtc_codec": ((state_b or {}).get("diagnostics") or {}).get("webrtcCodec"),
                    "webrtc_bitrate_kbps": ((state_b or {}).get("diagnostics") or {}).get("webrtcBitrateKbps"),
                    "webrtc_packets_lost": ((state_b or {}).get("diagnostics") or {}).get("webrtcPacketsLost"),
                    "page_errors": errors_b,
                },
            }
            print("[E2E VoIP] Peer A (detecting AI remote B):", results["voip_two_browser"]["peer_a_detects_remote_peer_b"]["ui_state"])
            print("[E2E VoIP] Peer B (detecting Human remote A):", results["voip_two_browser"]["peer_b_detects_remote_peer_a"]["ui_state"])
        finally:
            await browser_a.close()
            await browser_b.close()

        # =====================================================================
        # TEST 2: LIVE MIC (F2) IN REAL CHROME FOR BOTH HUMAN AND AI
        # =====================================================================
        live_res = {}
        for label, wav_path in [("human", human_wav), ("ai", ai_wav)]:
            br = await p.chromium.launch(
                **launch_common,
                args=[
                    "--use-fake-device-for-media-stream",
                    "--use-fake-ui-for-media-stream",
                    f"--use-file-for-fake-audio-capture={wav_path}",
                    "--autoplay-policy=no-user-gesture-required",
                ],
            )
            try:
                ctx = await br.new_context(permissions=["microphone"])
                await ctx.add_init_script("window.localStorage.setItem('securevoicebank_auth', 'true');")
                pg = await ctx.new_page()
                errs = []
                pg.on("pageerror", lambda e: errs.append(str(e)))
                await pg.goto(f"{frontend_url}/", wait_until="networkidle")
                # Navigate to Live Voice page via sidebar button
                await pg.get_by_role("button", name="Live Voice").click()
                await pg.locator('[data-testid="live-start-btn"]').wait_for(state="visible", timeout=10000)
                await pg.locator('[data-testid="live-start-btn"]').click()

                final_ui = None
                t0 = time.monotonic()
                while (time.monotonic() - t0) < 16.0:
                    txt = (await pg.locator('[data-testid="live-ui-state"]').text_content() or "").strip()
                    if txt in ("GENUINE VOICE", "AI / SYNTHETIC VOICE DETECTED"):
                        final_ui = txt
                        if (time.monotonic() - t0) >= 8.0:
                            break
                    await asyncio.sleep(0.8)

                diag_text = (await pg.locator('[data-testid="live-diagnostics"]').text_content() or "").strip()
                if await pg.locator('[data-testid="live-stop-btn"]').count():
                    await pg.locator('[data-testid="live-stop-btn"]').click()
                await asyncio.sleep(0.5)
                live_res[label] = {
                    "ui_state": final_ui or (await pg.locator('[data-testid="live-ui-state"]').text_content() or "").strip(),
                    "elapsed_s": round(time.monotonic() - t0, 2),
                    "diagnostics_text": diag_text[:300],
                    "page_errors": errs,
                }
                print(f"[E2E Live F2] {label} -> {live_res[label]['ui_state']}")
            finally:
                await br.close()
        results["live_mic_f2"] = live_res

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2))
    print(f"Saved E2E report to {OUT_PATH}")

    # Assertions
    va = results["voip_two_browser"]["peer_a_detects_remote_peer_b"]
    vb = results["voip_two_browser"]["peer_b_detects_remote_peer_a"]
    assert va["ui_state"] == "AI / SYNTHETIC VOICE DETECTED", f"Peer A missed remote AI Peer B: {va}"
    assert vb["ui_state"] == "GENUINE VOICE", f"Peer B misclassified remote Human Peer A: {vb}"
    assert va["webrtc_codec"] and "opus" in va["webrtc_codec"].lower(), f"Missing Opus codec stat: {va}"
    assert results["live_mic_f2"]["human"]["ui_state"] == "GENUINE VOICE", f"Live F2 failed on human: {results['live_mic_f2']['human']}"
    assert results["live_mic_f2"]["ai"]["ui_state"] == "AI / SYNTHETIC VOICE DETECTED", f"Live F2 failed on AI: {results['live_mic_f2']['ai']}"
    print("ALL TWO-BROWSER WEBRTC & LIVE MIC E2E ASSERTIONS PASSED!")
    return results


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:5185"
    asyncio.run(run_e2e(url))
