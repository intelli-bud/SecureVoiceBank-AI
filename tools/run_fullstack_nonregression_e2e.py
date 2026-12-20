#!/usr/bin/env python3
"""
Full-Stack Non-Regression E2E Test Suite (F1 Upload + F2 Live Mic + F3 VoIP + CallShield).

Runs against the live combined Vite frontend (http://127.0.0.1:5186) + FastAPI
backend (http://127.0.0.1:8006), verifying every existing feature remains intact:
  1. F1 Upload API: human, AI, anti-phase stereo 48k, 8kHz, silence, short 0.5s, corrupt (400), >20MB (413)
  2. F1 Upload UI: Signup -> Login -> Dashboard SYSTEM ONLINE -> Upload human & silence -> History saved
  3. F2 Live Mic UI: Pure silence -> NO SPEECH DETECTED, 0 fake history saved on stop
  4. F3 VoIP + CallShield Simultaneous Two-Browser WebRTC E2E:
     - Privacy consent accepted -> BOTH WS /ws/detect AND WS /ws/callshield open simultaneously
     - Peer A (speaks human) detects remote Peer B as AI / SYNTHETIC VOICE DETECTED
     - Peer B (speaks AI) detects remote Peer A as GENUINE VOICE
     - End Call -> Post-Call Security Summary rendered & History saved on both peers
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf
import soxr
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "demo_output" / "eval" / "manifest.json"
TMP_DIR = ROOT / "demo_output" / "eval" / "nonreg_wavs"
OUT_PATH = ROOT / "demo_output" / "eval" / "phase5_fullstack_nonreg.json"
CHROME_EXE = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")


def build_test_audio_fixtures() -> dict[str, Path]:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    m = json.loads(MANIFEST_PATH.read_text())
    la_val = m["splits"]["la_val"]
    h_clip = next(c for c in la_val if c["label"] == "human")
    a_clip = next(c for c in la_val if c["label"] == "ai")

    h16, _ = sf.read(h_clip["path"], dtype="float32")
    a16, _ = sf.read(a_clip["path"], dtype="float32")
    h48 = soxr.resample(h16, 16000, 48000, quality="VHQ").astype(np.float32)
    a48 = soxr.resample(a16, 16000, 48000, quality="VHQ").astype(np.float32)
    h8 = soxr.resample(h16, 16000, 8000, quality="VHQ").astype(np.float32)

    paths: dict[str, Path] = {}
    paths["human_16k"] = TMP_DIR / "human_16k.wav"
    sf.write(str(paths["human_16k"]), h16, 16000, subtype="PCM_16")

    paths["ai_16k"] = TMP_DIR / "ai_16k.wav"
    sf.write(str(paths["ai_16k"]), a16, 16000, subtype="PCM_16")

    # Anti-phase stereo 48 kHz (L = +x, R = -x)
    paths["stereo_antiphase"] = TMP_DIR / "stereo_antiphase_48k.wav"
    sf.write(str(paths["stereo_antiphase"]), np.stack([h48, -h48], axis=1), 48000, subtype="PCM_16")

    paths["8khz"] = TMP_DIR / "human_8khz.wav"
    sf.write(str(paths["8khz"]), h8, 8000, subtype="PCM_16")

    paths["silence"] = TMP_DIR / "silence_10s.wav"
    sf.write(str(paths["silence"]), np.zeros(48000 * 10, dtype=np.float32), 48000, subtype="PCM_16")

    paths["short"] = TMP_DIR / "short_0.5s.wav"
    sf.write(str(paths["short"]), h16[:8000], 16000, subtype="PCM_16")

    paths["corrupt"] = TMP_DIR / "corrupt.wav"
    paths["corrupt"].write_bytes(b"RIFF\x00\x00\x00\x00NOT_A_VALID_AUDIO_FILE_GARBAGE")

    paths["large_22mb"] = TMP_DIR / "large_22mb.wav"
    if not paths["large_22mb"].exists() or paths["large_22mb"].stat().st_size < 21 * 1024 * 1024:
        paths["large_22mb"].write_bytes(b"\x00" * (22 * 1024 * 1024))

    # 24 s looped 48k WAVs for fake Chrome mic in VoIP test
    for key, src_48 in [("human_48k_24s", h48), ("ai_48k_24s", a48)]:
        p = TMP_DIR / f"{key}.wav"
        n = 48000 * 24
        tiled = np.tile(src_48, (n // len(src_48)) + 1)[:n]
        sf.write(str(p), np.clip(tiled, -0.98, 0.98), 48000, subtype="PCM_16")
        paths[key] = p

    return paths


def run_f1_api_tests(base_url: str, paths: dict[str, Path]) -> dict:
    print("=== 1. F1 Upload API Non-Regression Tests (via Vite proxy) ===")
    res = {}
    with httpx.Client(timeout=60.0) as client:
        for key, expect_verdict in [("human_16k", "GENUINE"), ("ai_16k", "AI"), ("stereo_antiphase", "GENUINE"), ("8khz", None)]:
            p = paths[key]
            t0 = time.perf_counter()
            r = client.post(f"{base_url}/api/detect", files={"file": (p.name, p.read_bytes(), "audio/wav")})
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            assert r.status_code == 200, f"{key}: HTTP {r.status_code} {r.text}"
            d = r.json()
            assert d["success"] is True and d["speech_detected"] is True, f"{key}: {d}"
            det = d["detection"]
            if expect_verdict:
                assert det["verdict"] == expect_verdict, f"{key}: expected {expect_verdict}, got {det}"
            res[key] = {"http": 200, "ms": ms, "verdict": det["verdict"], "ai_pct": det["ai_probability"], "ui_state": d.get("ui_state")}
            print(f"  PASS {key}: {res[key]}")

        # Silence
        r = client.post(f"{base_url}/api/detect", files={"file": ("silence.wav", paths["silence"].read_bytes(), "audio/wav")})
        assert r.status_code == 200 and r.json()["speech_detected"] is False
        assert r.json().get("ui_state") == "NO SPEECH DETECTED"
        res["silence"] = {"http": 200, "ui_state": r.json().get("ui_state")}
        print(f"  PASS silence: {res['silence']}")

        # Short 0.5s
        r = client.post(f"{base_url}/api/detect", files={"file": ("short.wav", paths["short"].read_bytes(), "audio/wav")})
        assert r.status_code == 200 and r.json()["speech_detected"] is False
        assert "traceback" not in r.json().get("message", "").lower()
        res["short_0.5s"] = {"http": 200, "message": r.json().get("message")}
        print(f"  PASS short_0.5s: {res['short_0.5s']}")

        # Corrupt -> 400 clean error
        r = client.post(f"{base_url}/api/detect", files={"file": ("corrupt.wav", paths["corrupt"].read_bytes(), "audio/wav")})
        assert r.status_code == 400
        detail = str(r.json().get("detail", ""))
        for bad in ("traceback", "/tmp/", "ffmpeg version"):
            assert bad not in detail.lower()
        res["corrupt"] = {"http": 400, "detail": detail}
        print(f"  PASS corrupt: {res['corrupt']}")

        # >20 MB -> 413
        r = client.post(f"{base_url}/api/detect", files={"file": ("large_22mb.wav", paths["large_22mb"].read_bytes(), "audio/wav")})
        assert r.status_code == 413 and "20 mb" in str(r.json().get("detail", "")).lower()
        res["large_22mb"] = {"http": 413}
        print(f"  PASS large_22mb: {res['large_22mb']}")
    return res


async def signup_and_login(page, base_url: str, name: str, email: str):
    await page.goto(base_url, wait_until="networkidle")
    await page.get_by_role("button", name="Create account").click()
    await page.fill("#securevoicebank-name", name)
    await page.fill("#securevoicebank-signup-email", email)
    await page.fill("#securevoicebank-signup-password", "password123")
    await page.fill("#securevoicebank-confirm-password", "password123")
    await page.locator("label.signup-terms").click()
    await page.get_by_role("button", name="CREATE ACCOUNT").click()
    await page.wait_for_selector("#securevoicebank-email", timeout=8000)
    await page.fill("#securevoicebank-email", email)
    await page.fill("#securevoicebank-password", "password123")
    await page.get_by_role("button", name="SIGN IN").click()
    await page.wait_for_selector("text=Security Dashboard", timeout=8000)
    await page.wait_for_selector("text=SYSTEM ONLINE", timeout=8000)


async def run_ui_and_callshield_e2e(base_url: str, paths: dict[str, Path], only_f3: bool = False) -> dict:
    out = {}
    launch_common = {
        "headless": True,
        "executable_path": str(CHROME_EXE) if CHROME_EXE.exists() else None,
    }

    if not only_f3:
        async with async_playwright() as p:
            # 2. F1 Upload UI + Signup/Login + Dashboard SYSTEM ONLINE + History
            print("\n=== 2. F1 Upload UI + Auth + History Non-Regression ===", flush=True)
            br = await p.chromium.launch(**launch_common)
            try:
                ctx = await br.new_context()
                page = await ctx.new_page()
                errs = []
                page.on("pageerror", lambda e: errs.append(str(e)))
                await signup_and_login(page, base_url, "NonReg User", "nonreg@test.local")
                await page.get_by_role("button", name="Analyze Audio").click()
                await page.locator(".audio-analyzer input[type='file']").set_input_files(str(paths["human_16k"]))
                await page.locator("button.analyze-button").click()
                await page.wait_for_selector(".analysis-result", timeout=30000)
                res_text = await page.locator(".analysis-result").inner_text()
                assert "GENUINE" in res_text.upper(), f"Unexpected upload result text: {res_text[:200]}"
                hist_len = await page.evaluate("() => JSON.parse(localStorage.getItem('securevoicebank_detection_history') || '[]').length")
                assert hist_len == 1, f"Expected 1 history entry, got {hist_len}"

                # Silence upload -> neutral notice (not red error)
                await page.locator("button[title='Remove audio']").click()
                await page.locator(".audio-analyzer input[type='file']").set_input_files(str(paths["silence"]))
                await page.locator("button.analyze-button").click()
                await page.wait_for_selector(".analysis-notice", timeout=30000)
                assert await page.locator(".analysis-error").count() == 0
                assert not errs, f"Page errors in F1 UI: {errs}"
                out["f1_ui"] = {"passed": True, "history_saved": hist_len, "page_errors": errs}
                print("  PASS F1 Upload UI (Auth + Dashboard SYSTEM ONLINE + Human + Silence + History)", flush=True)
            finally:
                await br.close()

        async with async_playwright() as p:
            # 3. F2 Live Mic Silence UI Test
            print("\n=== 3. F2 Live Mic Silence UI Test ===", flush=True)
            br = await p.chromium.launch(
                **launch_common,
                args=[
                    "--use-fake-device-for-media-stream",
                    "--use-fake-ui-for-media-stream",
                    f"--use-file-for-fake-audio-capture={paths['silence']}",
                    "--autoplay-policy=no-user-gesture-required",
                ],
            )
            try:
                ctx = await br.new_context(permissions=["microphone"])
                await ctx.add_init_script("window.localStorage.setItem('securevoicebank_auth', 'true');")
                page = await ctx.new_page()
                errs = []
                page.on("pageerror", lambda e: errs.append(str(e)))
                await page.goto(base_url, wait_until="networkidle")
                await page.get_by_role("button", name="Live Voice").click()
                await page.locator('[data-testid="live-start-btn"]').click()
                await page.wait_for_selector("text=NO SPEECH DETECTED", timeout=12000)
                await page.locator('[data-testid="live-stop-btn"]').click()
                await asyncio.sleep(1.0)
                hist_len = await page.evaluate("() => JSON.parse(localStorage.getItem('securevoicebank_detection_history') || '[]').length")
                assert hist_len == 0, f"Silence-only live session should save 0 entries, got {hist_len}"
                assert not errs, f"Page errors in F2 silence: {errs}"
                out["f2_silence_ui"] = {"passed": True, "ui_state": "NO SPEECH DETECTED", "history_saved": hist_len, "page_errors": errs}
                print("  PASS F2 Live Mic Silence (NO SPEECH DETECTED, 0 fake history entries)", flush=True)
            finally:
                await br.close()

    async with async_playwright() as p:
        # 4. F3 VoIP + CallShield Simultaneous Two-Browser WebRTC E2E
        print("\n=== 4. F3 VoIP + CallShield Simultaneous Two-Browser E2E ===", flush=True)
        ba = await p.chromium.launch(
            **launch_common,
            args=[
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
                f"--use-file-for-fake-audio-capture={paths['human_48k_24s']}",
                "--autoplay-policy=no-user-gesture-required",
            ],
        )
        bb = await p.chromium.launch(
            **launch_common,
            args=[
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
                f"--use-file-for-fake-audio-capture={paths['ai_48k_24s']}",
                "--autoplay-policy=no-user-gesture-required",
            ],
        )
        try:
            ca = await ba.new_context(permissions=["microphone"])
            cb = await bb.new_context(permissions=["microphone"])
            await ca.add_init_script("window.localStorage.setItem('securevoicebank_auth', 'true');")
            await cb.add_init_script("window.localStorage.setItem('securevoicebank_auth', 'true');")
            pa = await ca.new_page()
            pb = await cb.new_page()
            ea, eb = [], []
            pa.on("pageerror", lambda e: ea.append(str(e)))
            pb.on("pageerror", lambda e: eb.append(str(e)))

            await pa.goto(f"{base_url}/?room=init", wait_until="networkidle", timeout=60000)
            await pb.goto(f"{base_url}/?room=init", wait_until="networkidle", timeout=60000)
            await pa.locator('[data-testid="privacy-consent-checkbox"]').wait_for(state="visible", timeout=30000)
            await pb.locator('[data-testid="privacy-consent-checkbox"]').wait_for(state="visible", timeout=30000)

            # Accept CallShield privacy consent on BOTH peers so /ws/callshield runs concurrently with /ws/detect!
            await pa.locator('[data-testid="privacy-consent-checkbox"]').check()
            await pb.locator('[data-testid="privacy-consent-checkbox"]').check()

            await pa.locator('[data-testid="create-call-btn"]').click()
            await pa.locator('[data-testid="active-room-code"]').wait_for(state="visible", timeout=15000)
            room = (await pa.locator('[data-testid="active-room-code"]').text_content() or "").strip()

            await pb.locator('[data-testid="join-room-input"]').fill(room)
            await pb.locator('[data-testid="join-call-btn"]').click()
            await pa.locator('[data-testid="call-duration"]').wait_for(state="visible", timeout=15000)
            await pb.locator('[data-testid="call-duration"]').wait_for(state="visible", timeout=15000)

            st_a = st_b = None
            t0 = time.monotonic()
            while (time.monotonic() - t0) < 25.0:
                st_a = await pa.evaluate("() => window.__svbVoipDebug ? window.__svbVoipDebug.getState() : null")
                st_b = await pb.evaluate("() => window.__svbVoipDebug ? window.__svbVoipDebug.getState() : null")
                if (
                    st_a and st_b
                    and len(st_a.get("voipSessionResults") or []) >= 3
                    and len(st_b.get("voipSessionResults") or []) >= 3
                    and st_a.get("csWsState") == 1
                    and st_b.get("csWsState") == 1
                ):
                    break
                await asyncio.sleep(1.0)

            ui_a = (await pa.locator('[data-testid="voip-ui-state"]').text_content() or "").strip()
            ui_b = (await pb.locator('[data-testid="voip-ui-state"]').text_content() or "").strip()
            cs_panel_a = await pa.locator('[data-testid="callshield-panel"]').is_visible()
            cs_panel_b = await pb.locator('[data-testid="callshield-panel"]').is_visible()

            assert ui_a == "AI / SYNTHETIC VOICE DETECTED", f"Peer A wrong UI state: {ui_a}"
            assert ui_b == "GENUINE VOICE", f"Peer B wrong UI state: {ui_b}"
            assert st_a["detectWsState"] == 1 and st_b["detectWsState"] == 1
            assert st_a["csWsState"] == 1 and st_b["csWsState"] == 1
            assert cs_panel_a and cs_panel_b

            # End call and verify Call Security Summary & History saved
            await pa.locator('[data-testid="end-call-btn"]').click()
            await pa.locator('[data-testid="call-summary-panel"]').wait_for(state="visible", timeout=12000)
            await pb.locator('[data-testid="call-summary-panel"]').wait_for(state="visible", timeout=12000)
            summ_a = (await pa.locator('[data-testid="call-summary-verdict"]').text_content() or "").strip()
            summ_b = (await pb.locator('[data-testid="call-summary-verdict"]').text_content() or "").strip()
            hist_a = await pa.evaluate("() => JSON.parse(localStorage.getItem('securevoicebank_detection_history') || '[]').length")
            hist_b = await pb.evaluate("() => JSON.parse(localStorage.getItem('securevoicebank_detection_history') || '[]').length")

            assert "AI" in summ_a.upper(), f"Peer A summary mismatch: {summ_a}"
            assert "GENUINE" in summ_b.upper(), f"Peer B summary mismatch: {summ_b}"
            assert hist_a >= 1 and hist_b >= 1
            assert not ea and not eb

            out["f3_voip_callshield_e2e"] = {
                "passed": True,
                "room": room,
                "peer_a_ui": ui_a,
                "peer_b_ui": ui_b,
                "peer_a_summary": summ_a,
                "peer_b_summary": summ_b,
                "detect_ws_open": [st_a["detectWsState"] == 1, st_b["detectWsState"] == 1],
                "callshield_ws_open": [st_a["csWsState"] == 1, st_b["csWsState"] == 1],
                "stt_engines": [st_a["diagnostics"]["sttEngine"], st_b["diagnostics"]["sttEngine"]],
                "history_saved": [hist_a, hist_b],
                "page_errors": [ea, eb],
            }
            print(f"  PASS F3 VoIP + CallShield Simultaneous E2E: {out['f3_voip_callshield_e2e']}", flush=True)
        finally:
            await ba.close()
            await bb.close()
    return out


async def main():
    only_f3 = "--only-f3" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    base_url = args[0] if args else "http://127.0.0.1:5186"
    paths = build_test_audio_fixtures()
    f1_api = {} if only_f3 else run_f1_api_tests(base_url, paths)
    ui_res = await run_ui_and_callshield_e2e(base_url, paths, only_f3=only_f3)
    report = {"base_url": base_url, "f1_api": f1_api, **ui_res}
    OUT_PATH.write_text(json.dumps(report, indent=2))
    print(f"\nALL FULL-STACK NON-REGRESSION TESTS PASSED! Saved to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
