import { useEffect, useRef, useState } from "react";
import {
    saveHistory,
    isHistoryAutoSaveEnabled,
    isConfidenceVisible,
} from "../utils/history";
import { getApiUrl, getWsUrl } from "../utils/api";
import {
    requestMicrophoneStream,
    formatMicrophoneError,
    getMicrophoneProcessingInfo,
} from "../utils/microphone";
import {
    createMatchedAudioContext,
    packPcmWsFrame,
} from "../utils/audioEncode";
import pcmWorkletUrl from "../pcm-recorder-worklet.js?url";
import {
    Mic,
    MicOff,
    Activity,
    ShieldCheck,
    ShieldAlert,
    LoaderCircle,
    AlertTriangle,
} from "lucide-react";

const UI_STATES = {
    STANDBY: "STANDBY",
    COLLECTING: "COLLECTING SPEECH",
    NO_SPEECH: "NO SPEECH DETECTED",
    LOW_QUALITY: "LOW AUDIO QUALITY",
    GENUINE: "GENUINE VOICE",
    AI: "AI / SYNTHETIC VOICE DETECTED",
    UNCERTAIN: "UNCERTAIN",
    UNAVAILABLE: "MODEL UNAVAILABLE",
};

function LiveDetector({ embedded = false } = {}) {
    const [isRecording, setIsRecording] = useState(false);
    const [isAnalyzing, setIsAnalyzing] = useState(false);
    const [error, setError] = useState(null);
    const [errorDetails, setErrorDetails] = useState(null);
    const [micProcessingNotice, setMicProcessingNotice] = useState(null);
    const [audioLevel, setAudioLevel] = useState(0);

    // Core detection states
    const [uiState, setUiState] = useState(UI_STATES.STANDBY);
    const [detectionResult, setDetectionResult] = useState(null);
    const [liveVerdict, setLiveVerdict] = useState(null);
    const [collectingInfo, setCollectingInfo] = useState(null);
    const [audioQuality, setAudioQuality] = useState(null);
    const [telemetry, setTelemetry] = useState({
        windowScore: null,
        smoothedScore: null,
        calibratedProbability: null,
        calibrationVerified: false,
        speechDurationS: 0,
        latencyMs: null,
        validWindowCount: 0,
        effectiveIndependentWindows: 0,
        modelStatus: "READY",
    });
    const [diagnostics, setDiagnostics] = useState({
        wsState: "closed",
        audioContextRate: 0,
        trackSettings: {},
        browserProcessing: false,
        lastSeq: -1,
        gapCount: 0,
        droppedChunks: 0,
        duplicateChunks: 0,
        modelDevice: "—",
        modelDtype: "—",
        queueDepth: 0,
        rejectedReason: null,
    });
    const [detectionHistory, setDetectionHistory] = useState([]);

    const streamRef = useRef(null);
    const mediaSourceRef = useRef(null);
    const pcmWorkletRef = useRef(null);
    const silentGainRef = useRef(null);
    const audioContextRef = useRef(null);
    const analyserRef = useRef(null);
    const animationRef = useRef(null);
    const timelineRef = useRef(null);

    const detectWsRef = useRef(null);
    const wsConfiguredRef = useRef(false);
    const pendingFramesRef = useRef([]);

    const sessionStartRef = useRef(null);
    const liveSessionIdRef = useRef(null);
    const sessionGenRef = useRef(0);
    const startingRef = useRef(false);
    const recordingActiveRef = useRef(false);
    const intentionalStopRef = useRef(false);
    const hasScoredWindowRef = useRef(false);

    const windowCounterRef = useRef(0);
    const collectingCountRef = useRef(0);
    const lowQualityCountRef = useRef(0);
    const localDroppedRef = useRef(0);
    const sessionResultsRef = useRef([]);
    const latestSummaryRef = useRef(null);
    const sessionSavedRef = useRef(false);
    const sessionFinalizeTimerRef = useRef(null);

    const generateLiveSessionId = () => {
        if (typeof crypto !== "undefined" && crypto.randomUUID) {
            return `live-${crypto.randomUUID()}`;
        }
        return `live-${Date.now()}-${Math.floor(Math.random() * 1e9)}`;
    };

    const flushServerLiveSessionHttp = (sid, useBeacon = false) => {
        if (!sid) return;
        const url = getApiUrl(`/api/live-detect/end?session_id=${encodeURIComponent(sid)}&source=live`);
        if (useBeacon && typeof navigator !== "undefined" && navigator.sendBeacon) {
            try {
                navigator.sendBeacon(url);
                return;
            } catch {
                // Fall back to fetch
            }
        }
        fetch(url, { method: "POST", keepalive: true }).catch(() => {});
    };

    const handleServerUpdate = (data, sessionGen) => {
        if (sessionGen !== sessionGenRef.current || !data) {
            return;
        }

        if (data.type === "ready") {
            setDiagnostics((prev) => ({
                ...prev,
                wsState: "open",
                modelDevice: data.model_health?.device || prev.modelDevice,
                modelDtype: data.model_health?.dtype || prev.modelDtype,
                queueDepth: data.model_health?.queue_depth ?? prev.queueDepth,
            }));
            setTelemetry((prev) => ({
                ...prev,
                modelStatus: data.model_status || prev.modelStatus,
                calibrationVerified: Boolean(data.calibration_verified),
            }));
            if (data.model_status === "UNAVAILABLE" || data.ui_state === UI_STATES.UNAVAILABLE) {
                setUiState(UI_STATES.UNAVAILABLE);
                setError("DF-Arena 1B voice detection model is currently unavailable.");
            }
            return;
        }

        if (data.type === "final") {
            if (data.session_summary) {
                latestSummaryRef.current = data.session_summary;
            }
            finalizeSessionHistory();
            return;
        }

        if (data.type === "error") {
            setUiState(UI_STATES.UNAVAILABLE);
            setError(data.message || "Voice detection stream error.");
            setIsAnalyzing(false);
            return;
        }

        if (data.type !== "update") {
            return;
        }

        setIsAnalyzing(false);

        if (data.session_summary) {
            latestSummaryRef.current = data.session_summary;
        }
        if (data.audio_quality) {
            setAudioQuality(data.audio_quality);
        }

        const srvDiag = data.diagnostics || {};
        setDiagnostics((prev) => ({
            ...prev,
            wsState: detectWsRef.current?.readyState === WebSocket.OPEN ? "open" : prev.wsState,
            lastSeq: srvDiag.last_seq ?? prev.lastSeq,
            gapCount: srvDiag.gap_count ?? data.gap_count ?? prev.gapCount,
            droppedChunks: (srvDiag.dropped_chunks ?? data.dropped_chunks ?? 0) + localDroppedRef.current,
            duplicateChunks: srvDiag.duplicate_chunks ?? data.duplicate_chunks ?? prev.duplicateChunks,
            modelDevice: srvDiag.model_device || prev.modelDevice,
            modelDtype: srvDiag.model_dtype || prev.modelDtype,
            queueDepth: srvDiag.queue_depth ?? prev.queueDepth,
            rejectedReason: data.rejected_reason || null,
        }));

        setTelemetry((prev) => ({
            ...prev,
            modelStatus: data.model_status || prev.modelStatus,
            speechDurationS:
                typeof data.speech_duration_s === "number"
                    ? data.speech_duration_s
                    : prev.speechDurationS,
            validWindowCount:
                typeof data.valid_window_count === "number"
                    ? data.valid_window_count
                    : prev.validWindowCount,
            effectiveIndependentWindows:
                typeof data.effective_independent_windows === "number"
                    ? data.effective_independent_windows
                    : prev.effectiveIndependentWindows,
            latencyMs:
                typeof data.latency_ms === "number" ? data.latency_ms : prev.latencyMs,
            calibrationVerified:
                typeof data.calibration_verified === "boolean"
                    ? data.calibration_verified
                    : prev.calibrationVerified,
        }));

        // Explicit MODEL UNAVAILABLE — NEVER display as genuine
        if (data.state === "model_unavailable" || data.ui_state === UI_STATES.UNAVAILABLE) {
            setUiState(UI_STATES.UNAVAILABLE);
            setDetectionResult(null);
            setLiveVerdict(null);
            setError(data.error || data.message || "Voice detection model unavailable.");
            return;
        }

        if (data.state === "duplicate" || data.state === "busy_buffered") {
            return;
        }

        const nowOffset = sessionStartRef.current
            ? (Date.now() - sessionStartRef.current) / 1000
            : 0;

        if (data.state === "collecting") {
            collectingCountRef.current += 1;
            setCollectingInfo({
                collected: Number(data.speech_seconds_collected || 0),
                required: Number(data.speech_seconds_required || 4.04),
            });
            if (!hasScoredWindowRef.current) {
                setUiState(UI_STATES.COLLECTING);
            }
            return;
        }

        if (data.state === "low_quality") {
            lowQualityCountRef.current += 1;
            setCollectingInfo(null);
            setUiState(UI_STATES.LOW_QUALITY);
            setDetectionHistory((previous) => [
                ...previous,
                {
                    window: previous.length + 1,
                    start: Math.max(0, nowOffset - 4.04),
                    end: nowOffset,
                    status: "LOW_QUALITY",
                    aiProbability: null,
                    reason: data.rejected_reason || "low audio quality",
                },
            ]);
            return;
        }

        if (data.state === "no_speech" || (!data.speech_detected && !data.detection)) {
            setCollectingInfo(null);
            if (!hasScoredWindowRef.current) {
                setDetectionResult(null);
                setLiveVerdict(null);
                setUiState(UI_STATES.NO_SPEECH);
            }
            setDetectionHistory((previous) => [
                ...previous,
                {
                    window: previous.length + 1,
                    start: Math.max(0, nowOffset - 1.0),
                    end: nowOffset,
                    status: "SILENCE",
                    aiProbability: null,
                },
            ]);
            return;
        }

        if (data.success && data.speech_detected && data.detection) {
            setCollectingInfo(null);
            setError(null);
            hasScoredWindowRef.current = true;

            const lv = data.live_verdict || null;
            setDetectionResult(data.detection);
            setLiveVerdict(lv);

            const nextUiState =
                data.ui_state ||
                lv?.ui_state ||
                (data.detection.verdict === "AI"
                    ? UI_STATES.AI
                    : data.detection.verdict === "GENUINE"
                        ? UI_STATES.GENUINE
                        : UI_STATES.UNCERTAIN);
            setUiState(nextUiState);

            setTelemetry((prev) => ({
                ...prev,
                windowScore:
                    typeof data.window_score === "number"
                        ? data.window_score
                        : Number(data.detection.window_ai_probability ?? data.detection.ai_probability),
                smoothedScore:
                    typeof data.smoothed_score === "number"
                        ? data.smoothed_score
                        : Number(lv?.smoothed_ai_probability ?? data.detection.ai_probability),
                calibratedProbability:
                    data.calibration_verified && typeof data.calibrated_probability === "number"
                        ? data.calibrated_probability
                        : null,
                calibrationVerified: Boolean(data.calibration_verified),
            }));

            const batchWindows =
                Array.isArray(data.detection.window_results) &&
                data.detection.window_results.length > 0
                    ? data.detection.window_results
                    : [
                        {
                            window: windowCounterRef.current + 1,
                            start: Math.max(0, nowOffset - 4.04),
                            end: nowOffset,
                            verdict: lv?.window_verdict || data.detection.verdict,
                            ai_probability: Number(data.window_score ?? data.detection.ai_probability) || 0,
                            smoothed_ai_probability: Number(data.smoothed_score ?? data.detection.ai_probability) || 0,
                        },
                    ];

            const newItems = batchWindows.map((w) => {
                const wAi = Number(w.ai_probability ?? data.detection.ai_probability) || 0;
                const wSmoothed = Number(w.smoothed_ai_probability ?? data.detection.ai_probability) || wAi;
                const item = {
                    window: Number(w.window) || windowCounterRef.current + 1,
                    start: Number(w.start ?? Math.max(0, nowOffset - 4.04)) || 0,
                    end: Number(w.end ?? nowOffset) || 0,
                    status: w.verdict || lv?.window_verdict || data.detection.verdict,
                    rawVerdict: data.detection.verdict,
                    aiProbability: wAi,
                    peakAiProbability: Number(data.detection.maximum_ai_probability) || wAi,
                };
                sessionResultsRef.current.push({
                    ...item,
                    confidence: Number(data.detection.confidence) || 0,
                    aiProbabilityAverage: wSmoothed,
                    genuineProbability: Number((100 - wSmoothed).toFixed(2)),
                    model: data.detection.model || "DF-Arena 1B",
                });
                return item;
            });

            setDetectionHistory((previous) => [...previous, ...newItems]);
        }
    };

    const openDetectionWebSocket = (sessionGen, sessionId, sampleRate, appliedSettings, processingActive) => {
        const ws = new WebSocket(
            getWsUrl(`/ws/detect?session_id=${encodeURIComponent(sessionId)}&source=mic`)
        );
        ws.binaryType = "arraybuffer";
        detectWsRef.current = ws;
        wsConfiguredRef.current = false;
        setDiagnostics((prev) => ({ ...prev, wsState: "connecting" }));

        ws.onopen = () => {
            if (sessionGen !== sessionGenRef.current) {
                ws.close();
                return;
            }
            ws.send(
                JSON.stringify({
                    type: "config",
                    session_id: sessionId,
                    source: "mic",
                    sample_rate: sampleRate,
                    track_settings: appliedSettings,
                    browser_processing: Boolean(processingActive),
                })
            );
            wsConfiguredRef.current = true;
            setDiagnostics((prev) => ({ ...prev, wsState: "open" }));

            // Flush any initial buffered chunks captured during WS handshake
            while (pendingFramesRef.current.length > 0 && ws.readyState === WebSocket.OPEN) {
                const frame = pendingFramesRef.current.shift();
                ws.send(frame);
            }
        };

        ws.onmessage = (event) => {
            if (sessionGen !== sessionGenRef.current) {
                return;
            }
            try {
                const parsed = JSON.parse(event.data);
                handleServerUpdate(parsed, sessionGen);
            } catch (err) {
                console.error("Failed to parse /ws/detect message:", err);
            }
        };

        ws.onerror = () => {
            if (sessionGen !== sessionGenRef.current || intentionalStopRef.current) {
                return;
            }
            setDiagnostics((prev) => ({ ...prev, wsState: "error" }));
            setUiState(UI_STATES.UNAVAILABLE);
            setError("Voice detection WebSocket connection failed. Model unavailable.");
            setIsAnalyzing(false);
        };

        ws.onclose = () => {
            wsConfiguredRef.current = false;
            if (detectWsRef.current === ws) {
                detectWsRef.current = null;
            }
            setDiagnostics((prev) => ({ ...prev, wsState: "closed" }));
            if (sessionGen === sessionGenRef.current && recordingActiveRef.current && !intentionalStopRef.current) {
                setUiState(UI_STATES.UNAVAILABLE);
                setError("Voice detection WebSocket disconnected unexpectedly.");
                setIsAnalyzing(false);
            }
        };

        return ws;
    };

    const startRecording = async () => {
        if (startingRef.current || recordingActiveRef.current) {
            return;
        }
        startingRef.current = true;
        intentionalStopRef.current = false;
        const myGen = sessionGenRef.current + 1;
        sessionGenRef.current = myGen;

        try {
            pendingFramesRef.current = [];
            if (detectWsRef.current) {
                try { detectWsRef.current.close(); } catch {}
                detectWsRef.current = null;
            }
            if (liveSessionIdRef.current) {
                flushServerLiveSessionHttp(liveSessionIdRef.current, false);
                liveSessionIdRef.current = null;
            }

            setError(null);
            setErrorDetails(null);
            setMicProcessingNotice(null);
            setDetectionResult(null);
            setLiveVerdict(null);
            setCollectingInfo(null);
            setAudioQuality(null);
            setDetectionHistory([]);
            setUiState(UI_STATES.COLLECTING);
            setTelemetry({
                windowScore: null,
                smoothedScore: null,
                calibratedProbability: null,
                calibrationVerified: false,
                speechDurationS: 0,
                latencyMs: null,
                validWindowCount: 0,
                effectiveIndependentWindows: 0,
                modelStatus: "READY",
            });

            sessionStartRef.current = Date.now();
            const newSessionId = generateLiveSessionId();
            liveSessionIdRef.current = newSessionId;
            hasScoredWindowRef.current = false;
            windowCounterRef.current = 0;
            collectingCountRef.current = 0;
            lowQualityCountRef.current = 0;
            localDroppedRef.current = 0;
            sessionResultsRef.current = [];
            latestSummaryRef.current = null;
            sessionSavedRef.current = false;

            if (sessionFinalizeTimerRef.current) {
                clearTimeout(sessionFinalizeTimerRef.current);
                sessionFinalizeTimerRef.current = null;
            }

            const stream = await requestMicrophoneStream();

            if (myGen !== sessionGenRef.current) {
                stream.getTracks().forEach((t) => t.stop());
                return;
            }

            const micInfo = getMicrophoneProcessingInfo(stream);
            if (micInfo.processingActive && micInfo.notice) {
                setMicProcessingNotice(micInfo.notice);
            }

            const audioTrack = stream.getAudioTracks()[0];
            const appliedSettings = audioTrack?.getSettings?.() || {};

            console.log("SecureVoiceBank MIC SETTINGS (applied):", appliedSettings);
            console.log("SecureVoiceBank MIC CAPABILITIES:", audioTrack?.getCapabilities?.());

            streamRef.current = stream;
            recordingActiveRef.current = true;

            // Match AudioContext rate to track.getSettings().sampleRate to avoid hidden resampling!
            const audioContext = createMatchedAudioContext(audioTrack);
            if (audioContext.state === "suspended") {
                await audioContext.resume();
            }

            if (myGen !== sessionGenRef.current) {
                audioContext.close().catch(() => {});
                stream.getTracks().forEach((t) => t.stop());
                streamRef.current = null;
                recordingActiveRef.current = false;
                return;
            }

            audioContextRef.current = audioContext;

            setDiagnostics({
                wsState: "connecting",
                audioContextRate: audioContext.sampleRate,
                trackSettings: appliedSettings,
                browserProcessing: Boolean(micInfo.processingActive),
                lastSeq: -1,
                gapCount: 0,
                droppedChunks: 0,
                duplicateChunks: 0,
                modelDevice: "—",
                modelDtype: "—",
                queueDepth: 0,
                rejectedReason: null,
            });

            // Open ONE dedicated /ws/detect WebSocket for this (session, mic)
            openDetectionWebSocket(
                myGen,
                newSessionId,
                audioContext.sampleRate,
                appliedSettings,
                micInfo.processingActive
            );

            const source = audioContext.createMediaStreamSource(stream);
            mediaSourceRef.current = source;

            const analyser = audioContext.createAnalyser();
            analyser.fftSize = 256;
            analyser.smoothingTimeConstant = 0.8;
            source.connect(analyser);
            analyserRef.current = analyser;

            await startPCMRecording(source, myGen);

            if (myGen !== sessionGenRef.current) {
                return;
            }

            updateAudioLevel();
            setIsRecording(true);
        } catch (err) {
            console.error("Microphone error:", err);
            recordingActiveRef.current = false;
            teardownAudioGraph();
            if (detectWsRef.current) {
                try { detectWsRef.current.close(); } catch {}
                detectWsRef.current = null;
            }
            setIsRecording(false);
            setUiState(UI_STATES.STANDBY);

            const formatted = formatMicrophoneError(err);
            setError(formatted.message);
            setErrorDetails(formatted.technicalDetails);
        } finally {
            startingRef.current = false;
        }
    };

    const startPCMRecording = async (source, sessionGen) => {
        const audioContext = audioContextRef.current;
        if (!audioContext) {
            throw new Error("AudioContext is not available.");
        }

        await audioContext.audioWorklet.addModule(pcmWorkletUrl);
        if (sessionGen !== sessionGenRef.current) {
            return;
        }

        const worklet = new AudioWorkletNode(audioContext, "pcm-recorder-processor");
        const silentGain = audioContext.createGain();
        silentGain.gain.value = 0;

        source.connect(worklet);
        worklet.connect(silentGain);
        silentGain.connect(audioContext.destination);

        pcmWorkletRef.current = worklet;
        silentGainRef.current = silentGain;

        worklet.port.onmessage = (event) => {
            if (
                sessionGen !== sessionGenRef.current ||
                !recordingActiveRef.current ||
                !event.data ||
                event.data.type !== "audio"
            ) {
                return;
            }

            const samples = new Float32Array(event.data.samples);
            const sampleRate = event.data.sampleRate;
            const seq = typeof event.data.seq === "number" ? event.data.seq : windowCounterRef.current;
            windowCounterRef.current += 1;

            const frameBuffer = packPcmWsFrame(seq, sampleRate, samples, 0);
            const ws = detectWsRef.current;

            if (ws && ws.readyState === WebSocket.OPEN && wsConfiguredRef.current) {
                if (ws.bufferedAmount > 1024 * 1024) {
                    // Backpressure protection: drop frame; backend seq-gap detector resets cleanly
                    localDroppedRef.current += 1;
                    return;
                }
                setIsAnalyzing(true);
                ws.send(frameBuffer);
            } else if (ws && ws.readyState === WebSocket.CONNECTING) {
                if (pendingFramesRef.current.length >= 4) {
                    pendingFramesRef.current.shift();
                    localDroppedRef.current += 1;
                }
                pendingFramesRef.current.push(frameBuffer);
            }
        };
    };

    const teardownAudioGraph = () => {
        if (animationRef.current) {
            cancelAnimationFrame(animationRef.current);
            animationRef.current = null;
        }
        if (pcmWorkletRef.current) {
            try {
                pcmWorkletRef.current.port.postMessage("reset");
                pcmWorkletRef.current.disconnect();
            } catch {}
            pcmWorkletRef.current = null;
        }
        if (mediaSourceRef.current) {
            try { mediaSourceRef.current.disconnect(); } catch {}
            mediaSourceRef.current = null;
        }
        if (silentGainRef.current) {
            try { silentGainRef.current.disconnect(); } catch {}
            silentGainRef.current = null;
        }
        if (streamRef.current) {
            streamRef.current.getTracks().forEach((track) => track.stop());
            streamRef.current = null;
        }
        if (audioContextRef.current) {
            const ac = audioContextRef.current;
            audioContextRef.current = null;
            ac.close().catch(() => {});
        }
        analyserRef.current = null;
    };

    const updateAudioLevel = () => {
        if (!analyserRef.current) return;
        const analyser = analyserRef.current;
        const data = new Uint8Array(analyser.frequencyBinCount);
        analyser.getByteFrequencyData(data);
        let sum = 0;
        for (let i = 0; i < data.length; i++) sum += data[i];
        setAudioLevel(sum / data.length);
        animationRef.current = requestAnimationFrame(updateAudioLevel);
    };

    const finalizeSessionHistory = () => {
        if (sessionSavedRef.current) return;
        const results = sessionResultsRef.current;
        if (!results || results.length === 0) return;

        const speechResults = results.filter(
            (r) => r.status === "AI" || r.status === "GENUINE" || r.status === "UNCERTAIN"
        );
        if (speechResults.length === 0) return;

        const backendSummary = latestSummaryRef.current;
        const totalWindows = windowCounterRef.current;
        const speechWindows = speechResults.length;
        const aiWindows = speechResults.filter((r) => r.status === "AI").length;
        const genuineWindows = speechResults.filter((r) => r.status === "GENUINE").length;
        const uncertainWindows = speechResults.filter((r) => r.status === "UNCERTAIN").length;

        const averageAiProbability =
            backendSummary?.smoothed_ai_probability ??
            speechResults.reduce((s, r) => s + Number(r.aiProbabilityAverage || 0), 0) / speechResults.length;
        const averageGenuineProbability = 100 - averageAiProbability;
        const peakAiProbability =
            backendSummary?.peak_ai_probability ??
            Math.max(...speechResults.map((r) => Number(r.aiProbability || 0)));

        const verdict =
            backendSummary?.verdict ||
            (averageAiProbability >= 60 ? "AI" : averageAiProbability <= 35 ? "GENUINE" : "UNCERTAIN");
        const AI_THRESHOLD = Number(backendSummary?.ai_threshold) || 60;
        const sessionConfidence =
            backendSummary?.confidence !== undefined
                ? Number(backendSummary.confidence)
                : verdict === "AI"
                    ? averageAiProbability
                    : verdict === "GENUINE"
                        ? averageGenuineProbability
                        : Math.min(65, Math.max(averageAiProbability, averageGenuineProbability));

        const duration = sessionStartRef.current
            ? (Date.now() - sessionStartRef.current) / 1000
            : 0;

        if (isHistoryAutoSaveEnabled()) {
            saveHistory({
                source: "Live Voice",
                verdict,
                confidence: Number(sessionConfidence.toFixed(2)),
                averageAi: Number(averageAiProbability.toFixed(2)),
                genuineProbability: Number(averageGenuineProbability.toFixed(2)),
                peakAi: Number(peakAiProbability.toFixed(2)),
                windowsAnalyzed: totalWindows,
                speechWindows,
                aiWindows,
                genuineWindows,
                uncertainWindows,
                collectingWindows: collectingCountRef.current,
                lowConfidenceWindows: lowQualityCountRef.current,
                silenceWindows: Math.max(0, totalWindows - speechWindows - collectingCountRef.current - lowQualityCountRef.current),
                threshold: AI_THRESHOLD,
                duration: Number(duration.toFixed(1)),
                model: speechResults[0]?.model || "DF-Arena 1B",
            });
        }
        sessionSavedRef.current = true;
    };

    const stopRecording = () => {
        intentionalStopRef.current = true;
        recordingActiveRef.current = false;
        pendingFramesRef.current = [];
        teardownAudioGraph();
        setAudioLevel(0);
        setIsRecording(false);
        setIsAnalyzing(false);

        const ws = detectWsRef.current;
        const sid = liveSessionIdRef.current;
        liveSessionIdRef.current = null;

        if (ws && ws.readyState === WebSocket.OPEN) {
            try {
                ws.send(JSON.stringify({ type: "end" }));
            } catch {}
            sessionFinalizeTimerRef.current = setTimeout(() => {
                finalizeSessionHistory();
                try { ws.close(); } catch {}
                if (detectWsRef.current === ws) detectWsRef.current = null;
            }, 600);
        } else {
            if (ws) {
                try { ws.close(); } catch {}
                detectWsRef.current = null;
            }
            finalizeSessionHistory();
            flushServerLiveSessionHttp(sid, false);
        }
    };

    useEffect(() => {
        const handleBeforeUnload = () => {
            if (liveSessionIdRef.current) {
                flushServerLiveSessionHttp(liveSessionIdRef.current, true);
            }
        };
        window.addEventListener("beforeunload", handleBeforeUnload);
        return () => {
            window.removeEventListener("beforeunload", handleBeforeUnload);
            intentionalStopRef.current = true;
            sessionGenRef.current += 1;
            recordingActiveRef.current = false;
            pendingFramesRef.current = [];
            if (sessionFinalizeTimerRef.current) {
                clearTimeout(sessionFinalizeTimerRef.current);
            }
            if (detectWsRef.current) {
                try {
                    if (detectWsRef.current.readyState === WebSocket.OPEN) {
                        detectWsRef.current.send(JSON.stringify({ type: "end" }));
                    }
                    detectWsRef.current.close();
                } catch {}
                detectWsRef.current = null;
            }
            if (liveSessionIdRef.current) {
                flushServerLiveSessionHttp(liveSessionIdRef.current, true);
                liveSessionIdRef.current = null;
            }
            teardownAudioGraph();
        };
    }, []);

    useEffect(() => {
        if (!timelineRef.current) return;
        timelineRef.current.scrollTo({
            left: timelineRef.current.scrollWidth,
            behavior: "smooth",
        });
    }, [detectionHistory]);

    const activityPercent = Math.min(100, Math.round((audioLevel / 128) * 100));
    const isUnavailable = uiState === UI_STATES.UNAVAILABLE;
    const isCollecting = uiState === UI_STATES.COLLECTING;
    const isLowQuality = uiState === UI_STATES.LOW_QUALITY;
    const isSilence = uiState === UI_STATES.NO_SPEECH;
    const isUncertain = uiState === UI_STATES.UNCERTAIN;
    const isAI = uiState === UI_STATES.AI;
    const isGenuine = uiState === UI_STATES.GENUINE;

    const displayedScore = telemetry.smoothedScore;
    const totalWindows = detectionHistory.length;
    const aiWindows = detectionHistory.filter((item) => item.status === "AI").length;
    const genuineWindows = detectionHistory.filter((item) => item.status === "GENUINE").length;
    const uncertainWindows = detectionHistory.filter((item) => item.status === "UNCERTAIN").length;
    const silenceWindows = detectionHistory.filter((item) => item.status === "SILENCE").length;

    const resultCardModifier = isUnavailable || isAI
        ? "result-ai"
        : isLowQuality || isUncertain
            ? "result-uncertain"
            : isCollecting
                ? "result-collecting"
                : isSilence
                    ? "result-silence"
                    : isGenuine
                        ? "result-genuine"
                        : "";

    return (
        <div className="live-detector">
            {/* HEADER */}
            <div className="live-header">
                <div>
                    <div className="section-eyebrow">
                        <Activity size={14} />
                        LIVE AUDIO ANALYSIS
                    </div>

                    {embedded ? <h2>Direct Voice Detection</h2> : <h1>Direct Voice Detection</h1>}

                    <p>
                        Speak naturally into your microphone. SecureVoiceBank streams raw Float32
                        audio over WebSocket and scores contiguous 4.04-second speech windows with
                        calibrated DF-Arena 1B inference.
                    </p>
                </div>

                <div className={`live-status ${isRecording ? "active" : "inactive"}`}>
                    <span className="status-dot" />
                    {isRecording ? "MICROPHONE ACTIVE" : "STANDBY"}
                </div>
            </div>

            {/* MAIN CARD */}
            <div className="live-main-card">
                <div className="mic-visual">
                    <div className={`mic-ring ${isRecording ? "recording" : ""}`}>
                        <div className="mic-icon">
                            {isRecording ? <Mic size={42} /> : <MicOff size={42} />}
                        </div>
                    </div>
                </div>

                <div className="live-info">
                    <span className="small-label">INPUT SOURCE</span>
                    <h2>{isRecording ? "Listening to microphone" : "Microphone ready"}</h2>
                    <p>
                        {isRecording
                            ? "Streaming lossless Float32 PCM (~1 s updates, native 4.04 s speech window)."
                            : "Start the microphone to begin live voice analysis."}
                    </p>

                    <div className="activity-section">
                        <div className="activity-header">
                            <span>MICROPHONE ACTIVITY</span>
                            <span>{activityPercent}%</span>
                        </div>
                        <div className="activity-bar">
                            <div className="activity-fill" style={{ width: `${activityPercent}%` }} />
                        </div>
                    </div>

                    {!isRecording ? (
                        <button className="live-start-button" onClick={startRecording} data-testid="live-start-btn">
                            <Mic size={19} />
                            Start Live Detection
                        </button>
                    ) : (
                        <button className="live-stop-button" onClick={stopRecording} data-testid="live-stop-btn">
                            <MicOff size={19} />
                            Stop Detection
                        </button>
                    )}

                    {micProcessingNotice && (
                        <div className="analysis-notice" role="status" data-testid="mic-processing-notice">
                            <Activity size={18} />
                            <span>{micProcessingNotice}</span>
                        </div>
                    )}

                    {telemetry.modelStatus === "DEGRADED" && (
                        <div className="analysis-notice" role="status" data-testid="model-degraded-notice">
                            <AlertTriangle size={18} />
                            <span>Model running in DEGRADED CPU fallback mode (higher latency expected).</span>
                        </div>
                    )}

                    {error && (
                        <div className="live-error" role="alert" data-testid="live-error">
                            <ShieldAlert size={18} />
                            <div className="error-message-body">
                                <span>{error}</span>
                                {errorDetails && (
                                    <details className="error-technical-details" data-testid="live-error-details">
                                        <summary>Technical details</summary>
                                        <code>{errorDetails}</code>
                                    </details>
                                )}
                            </div>
                        </div>
                    )}
                </div>
            </div>

            {/* DETECTION RESULT CARD (ALL 7 TARGET UI STATES) */}
            <div className={`live-result-card ${resultCardModifier}`} data-testid="live-result-card">
                <div className="result-icon">
                    {isAnalyzing && !hasScoredWindowRef.current ? (
                        <LoaderCircle size={24} className="spin" />
                    ) : isUnavailable || isAI ? (
                        <ShieldAlert size={24} />
                    ) : isLowQuality ? (
                        <AlertTriangle size={24} />
                    ) : isCollecting || isSilence || isUncertain ? (
                        <Activity size={24} />
                    ) : (
                        <ShieldCheck size={24} />
                    )}
                </div>

                <div className="result-content">
                    <span className="small-label">SecureVoiceBank DETECTION STATUS</span>
                    <h3 data-testid="live-ui-state">
                        {uiState === UI_STATES.STANDBY
                            ? "Awaiting audio input"
                            : isCollecting
                                ? `${UI_STATES.COLLECTING} (${(collectingInfo?.collected || 0).toFixed(1)} / 4.0 s)`
                                : uiState}
                    </h3>

                    <p>
                        {isUnavailable
                            ? error || "DF-Arena 1B inference is unavailable. Audio cannot be verified as genuine."
                            : isCollecting
                                ? "Gathering a full 4.04 s contiguous speech window before scoring (never padded or looped)."
                                : isLowQuality
                                    ? `Audio quality gate paused scoring (${diagnostics.rejectedReason || "noise / clipping / insufficient speech"}).`
                                    : isSilence
                                        ? "No speech detected in the latest window. Continuing to listen."
                                        : isUncertain
                                            ? isConfidenceVisible() && displayedScore != null
                                                ? `Smoothed AI: ${displayedScore}% (window: ${telemetry.windowScore ?? "—"}%, borderline band ${liveVerdict?.uncertain_low ?? 35}%–${liveVerdict?.uncertain_high ?? 60}%).`
                                                : "Borderline score; awaiting additional clean speech windows."
                                            : isAI
                                                ? isConfidenceVisible() && displayedScore != null
                                                    ? `Smoothed AI: ${displayedScore}% (latest window: ${telemetry.windowScore ?? "—"}%${telemetry.calibrationVerified && telemetry.calibratedProbability != null ? `, calibrated P(spoof): ${telemetry.calibratedProbability}%` : ""}).`
                                                    : "Synthetic / cloned voice characteristics detected."
                                                : isGenuine
                                                    ? isConfidenceVisible() && displayedScore != null
                                                        ? `Smoothed AI: ${displayedScore}% (latest window: ${telemetry.windowScore ?? "—"}%, genuine confidence: ${(100 - displayedScore).toFixed(1)}%).`
                                                        : "Voice appears genuine based on analyzed speech windows."
                                                    : "Start live detection and speak normally."}
                    </p>

                    {/* TELEMETRY METRICS ROW */}
                    {(hasScoredWindowRef.current || audioQuality || telemetry.speechDurationS > 0) && (
                        <div className="live-telemetry-strip" style={{ display: "flex", flexWrap: "wrap", gap: "12px", marginTop: "8px", fontSize: "12px", opacity: 0.9 }}>
                            {isConfidenceVisible() && telemetry.windowScore != null && (
                                <span>Window: <strong>{telemetry.windowScore.toFixed(1)}%</strong></span>
                            )}
                            {isConfidenceVisible() && telemetry.smoothedScore != null && (
                                <span>Smoothed: <strong>{telemetry.smoothedScore.toFixed(1)}%</strong></span>
                            )}
                            {isConfidenceVisible() && telemetry.calibrationVerified && telemetry.calibratedProbability != null && (
                                <span>Calibrated P(AI): <strong>{telemetry.calibratedProbability.toFixed(1)}%</strong></span>
                            )}
                            <span>Speech: <strong>{telemetry.speechDurationS.toFixed(1)} s</strong></span>
                            <span>Valid windows: <strong>{telemetry.validWindowCount}</strong> (N_eff {telemetry.effectiveIndependentWindows.toFixed(1)})</span>
                            {telemetry.latencyMs != null && (
                                <span>Latency: <strong>{telemetry.latencyMs.toFixed(0)} ms</strong></span>
                            )}
                            {audioQuality && (
                                <span>
                                    Quality: <strong>{audioQuality.status}</strong> ({audioQuality.rms_dbfs} dBFS, SNR {audioQuality.estimated_snr_db} dB, VAD {Math.round((audioQuality.speech_ratio || 0) * 100)}%)
                                </span>
                            )}
                        </div>
                    )}
                </div>

                {!isCollecting && !isUnavailable && !isLowQuality && !isSilence && displayedScore != null && isConfidenceVisible() && (
                    <div className="live-score">
                        <strong>{displayedScore}%</strong>
                        <span>{telemetry.calibrationVerified ? "CALIBRATED AI" : "SMOOTHED AI"}</span>
                    </div>
                )}
            </div>

            {/* COLLAPSIBLE DIAGNOSTICS PANEL */}
            <details className="voip-diagnostics" data-testid="live-diagnostics" style={{ marginTop: "14px" }}>
                <summary>
                    <Activity size={14} />
                    <span>AUDIO & STREAM DIAGNOSTICS</span>
                </summary>
                <div className="voip-diag-grid">
                    <div>
                        <span>WebSocket (/ws/detect)</span>
                        <strong>{diagnostics.wsState}</strong>
                    </div>
                    <div>
                        <span>Model Status</span>
                        <strong>{telemetry.modelStatus} ({diagnostics.modelDevice} / {diagnostics.modelDtype})</strong>
                    </div>
                    <div>
                        <span>AudioContext Rate</span>
                        <strong>{diagnostics.audioContextRate ? `${diagnostics.audioContextRate} Hz` : "—"}</strong>
                    </div>
                    <div>
                        <span>Track Applied SR / Ch</span>
                        <strong>
                            {diagnostics.trackSettings?.sampleRate || "—"} Hz / {diagnostics.trackSettings?.channelCount || "—"} ch
                        </strong>
                    </div>
                    <div>
                        <span>AEC / NS / AGC</span>
                        <strong>
                            {String(Boolean(diagnostics.trackSettings?.echoCancellation))} /{" "}
                            {String(Boolean(diagnostics.trackSettings?.noiseSuppression))} /{" "}
                            {String(Boolean(diagnostics.trackSettings?.autoGainControl))}
                        </strong>
                    </div>
                    <div>
                        <span>Seq / Gaps / Drops</span>
                        <strong>
                            seq:{diagnostics.lastSeq} gaps:{diagnostics.gapCount} drop:{diagnostics.droppedChunks} dup:{diagnostics.duplicateChunks}
                        </strong>
                    </div>
                    <div>
                        <span>Queue Depth / Latency</span>
                        <strong>
                            q:{diagnostics.queueDepth} / {telemetry.latencyMs != null ? `${telemetry.latencyMs} ms` : "—"}
                        </strong>
                    </div>
                    <div>
                        <span>Quality Flags</span>
                        <strong>
                            {audioQuality?.quality_flags?.length ? audioQuality.quality_flags.join(", ") : "clean"}
                        </strong>
                    </div>
                </div>
            </details>

            {/* FORENSIC TIMELINE */}
            {detectionHistory.length > 0 && (
                <div className="live-timeline-card">
                    <div className="timeline-header">
                        <div>
                            <span className="small-label">LIVE FORENSIC ANALYSIS</span>
                            <h3>Detection Timeline</h3>
                        </div>
                        <span className="timeline-count">{detectionHistory.length} EVENTS</span>
                    </div>

                    <div className="timeline-stats">
                        <div className="timeline-stat">
                            <span>EVENTS</span>
                            <strong>{totalWindows}</strong>
                        </div>
                        <div className="timeline-stat">
                            <span>AI / SPOOF</span>
                            <strong>{aiWindows}</strong>
                        </div>
                        <div className="timeline-stat">
                            <span>GENUINE</span>
                            <strong>{genuineWindows}</strong>
                        </div>
                        <div className="timeline-stat">
                            <span>UNCERTAIN</span>
                            <strong>{uncertainWindows}</strong>
                        </div>
                        <div className="timeline-stat">
                            <span>SILENCE</span>
                            <strong>{silenceWindows}</strong>
                        </div>
                    </div>

                    <div className="timeline-track" ref={timelineRef}>
                        {detectionHistory.map((item, idx) => (
                            <div
                                key={`${item.window}-${idx}`}
                                className={`timeline-window ${
                                    item.status === "AI"
                                        ? "timeline-ai"
                                        : item.status === "GENUINE"
                                            ? "timeline-genuine"
                                            : item.status === "UNCERTAIN" || item.status === "LOW_QUALITY"
                                                ? "timeline-uncertain"
                                                : "timeline-silence"
                                }`}
                                title={
                                    item.aiProbability == null
                                        ? `${item.start.toFixed(1)}s – ${item.end.toFixed(1)}s: ${item.status}`
                                        : isConfidenceVisible()
                                            ? `${item.start.toFixed(1)}s – ${item.end.toFixed(1)}s: ${item.status} (${item.aiProbability}%)`
                                            : `${item.start.toFixed(1)}s – ${item.end.toFixed(1)}s: ${item.status}`
                                }
                            >
                                <div className="timeline-window-top">
                                    <span>{item.window}</span>
                                    {isConfidenceVisible() && (
                                        item.aiProbability == null ? (
                                            <span>—</span>
                                        ) : (
                                            <span>{item.aiProbability}%</span>
                                        )
                                    )}
                                </div>
                                <div
                                    className="timeline-window-bar"
                                    style={{
                                        opacity:
                                            item.aiProbability == null
                                                ? 0.35
                                                : Math.max(0.35, item.aiProbability / 100),
                                    }}
                                />
                                <div className="timeline-window-time">{item.start.toFixed(1)}s</div>
                            </div>
                        ))}
                    </div>

                    <div className="timeline-legend">
                        <span><i className="legend-dot legend-human" />Genuine</span>
                        <span><i className="legend-dot legend-ai" />AI / Spoof</span>
                        <span><i className="legend-dot legend-silence" />Silence / Low Quality</span>
                    </div>
                </div>
            )}
        </div>
    );
}

export default LiveDetector;
