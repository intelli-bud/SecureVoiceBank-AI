/**
 * Shared lossless PCM / WebRTC Opus audio helpers for LiveDetector & VoIPDetector.
 */

/**
 * Pack a mono Float32Array into a binary WS /ws/detect frame:
 *   Bytes 0..3  : uint32 little-endian monotonic sequence number
 *   Bytes 4..7  : uint32 little-endian native sample rate (Hz)
 *   Bytes 8..11 : uint32 little-endian flags (reserved = 0)
 *   Bytes 12..  : IEEE-754 little-endian Float32 mono PCM samples
 */
export function packPcmWsFrame(seq, sampleRate, samples, flags = 0) {
    const numSamples = samples.length;
    const buffer = new ArrayBuffer(12 + numSamples * 4);
    const view = new DataView(buffer);
    view.setUint32(0, seq >>> 0, true);
    view.setUint32(4, Math.round(sampleRate) >>> 0, true);
    view.setUint32(8, flags >>> 0, true);

    let offset = 12;
    for (let i = 0; i < numSamples; i++) {
        const s = Number.isFinite(samples[i]) ? samples[i] : 0;
        view.setFloat32(offset, s, true);
        offset += 4;
    }
    return buffer;
}

/**
 * Create an AudioContext matched to the MediaStreamTrack's actual applied sample
 * rate when available, preventing hidden browser-level resampling (e.g. 44.1 -> 48 kHz).
 */
export function createMatchedAudioContext(track) {
    const settings = track?.getSettings?.() || {};
    const trackRate = Number(settings.sampleRate || 0);
    if (trackRate >= 8000 && trackRate <= 192000) {
        try {
            return new AudioContext({ sampleRate: trackRate });
        } catch {
            // Fall back to default device sample rate if browser rejects custom rate
        }
    }
    return new AudioContext();
}

/**
 * Encode a mono Float32Array into an IEEE 754 32-bit float WAV Blob (format tag 3).
 * Preserves exact Float32 AudioWorklet samples bit-for-bit with zero PCM16
 * quantization loss before backend continuous resampling and DF-Arena 1B scoring.
 */
export function float32ToFloatWavBlob(samples, sampleRate) {
    const numSamples = samples.length;
    const dataBytes = numSamples * 4;
    const buffer = new ArrayBuffer(44 + dataBytes);
    const view = new DataView(buffer);

    const writeString = (offset, str) => {
        for (let i = 0; i < str.length; i++) {
            view.setUint8(offset + i, str.charCodeAt(i));
        }
    };

    writeString(0, "RIFF");
    view.setUint32(4, 36 + dataBytes, true);
    writeString(8, "WAVE");
    writeString(12, "fmt ");
    view.setUint32(16, 16, true); // PCM/IEEE fmt chunk size
    view.setUint16(20, 3, true); // Format 3 = IEEE 754 float
    view.setUint16(22, 1, true); // Mono (1 channel)
    view.setUint32(24, Math.round(sampleRate), true);
    view.setUint32(28, Math.round(sampleRate) * 4, true); // Byte rate
    view.setUint16(32, 4, true); // Block align (1 ch * 4 bytes)
    view.setUint16(34, 32, true); // 32 bits per sample
    writeString(36, "data");
    view.setUint32(40, dataBytes, true);

    let offset = 44;
    for (let i = 0; i < numSamples; i++) {
        const s = Number.isFinite(samples[i]) ? samples[i] : 0;
        view.setFloat32(offset, s, true);
        offset += 4;
    }

    return new Blob([buffer], { type: "audio/wav" });
}

/**
 * Convert mono Float32Array to explicit little-endian signed 16-bit PCM ArrayBuffer
 * for CallShield STT WebSocket streaming.
 */
export function float32ToInt16Buffer(samples) {
    const buffer = new ArrayBuffer(samples.length * 2);
    const view = new DataView(buffer);
    for (let i = 0; i < samples.length; i++) {
        const raw = Number.isFinite(samples[i]) ? samples[i] : 0;
        const clamped = Math.max(-1, Math.min(1, raw));
        const val = clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
        view.setInt16(i * 2, val, true);
    }
    return buffer;
}

/**
 * Negotiate high-bitrate, non-DTX fullband Opus in WebRTC SDP offer/answer.
 * Measured in Chrome: default WebRTC Opus runs at ~29 kbps (shifting real human
 * voices strongly toward spoof); 128 kbps non-DTX Opus reduces human false-AI
 * drift by >10x while keeping synthetic/cloned recall >99%.
 */
export function mungeOpusSdp(sdp, { maxAverageBitrate = 128000 } = {}) {
    if (!sdp || typeof sdp !== "string") {
        return sdp;
    }
    const lines = sdp.split("\r\n");
    let opusPt = null;
    for (const line of lines) {
        const m = line.match(/^a=rtpmap:(\d+)\s+opus\/48000/i);
        if (m) {
            opusPt = m[1];
            break;
        }
    }
    if (!opusPt) {
        return sdp;
    }

    const fmtpPrefix = `a=fmtp:${opusPt} `;
    const desiredParams = [
        ["minptime", "10"],
        ["useinbandfec", "1"],
        ["usedtx", "0"],
        ["maxaveragebitrate", String(maxAverageBitrate)],
        ["maxplaybackrate", "48000"],
        ["sprop-maxcapturerate", "48000"],
        ["stereo", "0"],
    ];

    let foundFmtp = false;
    const updated = lines.map((line) => {
        if (!line.startsWith(fmtpPrefix)) {
            return line;
        }
        foundFmtp = true;
        const existingRaw = line.slice(fmtpPrefix.length).trim();
        const paramMap = new Map();
        if (existingRaw) {
            for (const part of existingRaw.split(";")) {
                const trimmed = part.trim();
                if (!trimmed) continue;
                const eqIdx = trimmed.indexOf("=");
                if (eqIdx > 0) {
                    paramMap.set(trimmed.slice(0, eqIdx).trim().toLowerCase(), trimmed.slice(eqIdx + 1).trim());
                }
            }
        }
        for (const [k, v] of desiredParams) {
            paramMap.set(k, v);
        }
        const serialized = [...paramMap.entries()].map(([k, v]) => `${k}=${v}`).join(";");
        return `${fmtpPrefix}${serialized}`;
    });

    if (!foundFmtp) {
        const rtpmapIdx = updated.findIndex((l) => l.startsWith(`a=rtpmap:${opusPt} `));
        if (rtpmapIdx >= 0) {
            const serialized = desiredParams.map(([k, v]) => `${k}=${v}`).join(";");
            updated.splice(rtpmapIdx + 1, 0, `${fmtpPrefix}${serialized}`);
        }
    }

    return updated.join("\r\n");
}
