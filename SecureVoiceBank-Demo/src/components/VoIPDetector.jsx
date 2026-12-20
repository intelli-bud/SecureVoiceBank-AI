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
    float32ToInt16Buffer,
    mungeOpusSdp,
    packPcmWsFrame,
} from "../utils/audioEncode";
import pcmWorkletUrl from "../pcm-recorder-worklet.js?url";
import {
    Phone,
    PhoneOff,
    Mic,
    MicOff,
    Wifi,
    Volume2,
    VolumeX,
    ShieldCheck,
    ShieldOff,
    ShieldAlert,
    Copy,
    Check,
    AlertTriangle,
    Lock,
    Activity,
} from "lucide-react";

const IS_DEV = Boolean(import.meta.env.DEV);

function generateRoomCode() {
    const chars = "abcdefghjkmnpqrstuvwxyz23456789";
    const randomBytes = new Uint8Array(12);
    window.crypto.getRandomValues(randomBytes);
    let code = "";
    for (let i = 0; i < randomBytes.length; i++) {
        code += chars[randomBytes[i] % chars.length];
    }
    return `svb-${code.slice(0, 4)}-${code.slice(4, 8)}-${code.slice(8, 12)}`;
}

function parseRoomInput(raw) {
    const trimmed = (raw || "").trim();
    if (!trimmed) {
        return "";
    }
    try {
        if (trimmed.includes("://") || trimmed.includes("?room=")) {
            const url = new URL(trimmed, window.location.origin);
            const param = url.searchParams.get("room");
            if (param) {
                return param.trim().replace(/[^a-zA-Z0-9_-]/g, "");
            }
        }
    } catch {
        // Treat as raw room ID
    }
    return trimmed.replace(/[^a-zA-Z0-9_-]/g, "");
}

function VoIPDetector() {
    const initialRoomFromUrl = (() => {
        try {
            const params = new URLSearchParams(window.location.search);
            return parseRoomInput(params.get("room") || "");
        } catch {
            return "";
        }
    })();

    const [roomInput, setRoomInput] = useState(initialRoomFromUrl);
    const [activeRoomId, setActiveRoomId] = useState(initialRoomFromUrl);
    const [copiedInvite, setCopiedInvite] = useState(false);

    // Privacy & consent gate before streaming audio/transcripts off-device
    const [hasPrivacyConsent, setHasPrivacyConsent] = useState(false);
    const hasPrivacyConsentRef = useRef(false);

    const [isConnected, setIsConnected] = useState(false);
    const [isConnecting, setIsConnecting] = useState(false);
    const [isMuted, setIsMuted] = useState(false);

    const [isIncomingMuted, setIsIncomingMuted] = useState(false);
    const incomingMutedRef = useRef(false);
    const [isDetectorEnabled, setIsDetectorEnabled] = useState(true);
    const [isCallShieldEnabled, setIsCallShieldEnabled] = useState(true);
    const callShieldEnabledRef = useRef(true);

    const [error, setError] = useState(null);
    const [errorDetails, setErrorDetails] = useState(null);

    const [connectionState, setConnectionState] = useState("offline");
    const [callRole, setCallRole] = useState("unknown");
    const [callDurationSeconds, setCallDurationSeconds] = useState(0);

    const [detectionResult, setDetectionResult] = useState(null);
    const [voiceStatus, setVoiceStatus] = useState("standby");
    const [uiState, setUiState] = useState("STANDBY");
    const [audioQuality, setAudioQuality] = useState(null);
    const [voiceTelemetry, setVoiceTelemetry] = useState({
        windowScore: null,
        smoothedScore: null,
        calibratedProbability: null,
        calibrationVerified: false,
        speechDurationS: 0,
        latencyMs: null,
        validWindowCount: 0,
        effectiveIndependentWindows: 0,
        modelStatus: "READY",
        rejectedReason: null,
    });
    const [analysisCount, setAnalysisCount] = useState(0);

    // CallShield conversation analysis
    const [callShieldTranscript, setCallShieldTranscript] = useState("");
    const [callShieldInterim, setCallShieldInterim] = useState("");
    const [callShieldAnalysis, setCallShieldAnalysis] = useState(null);
    const [callShieldStatus, setCallShieldStatus] = useState("standby");
    const [sttDegradedNotice, setSttDegradedNotice] = useState(null);
    const [providerWarning, setProviderWarning] = useState(null);
    const [micProcessingNotice, setMicProcessingNotice] = useState(null);
    const [liveVerdict, setLiveVerdict] = useState(null);
    const [collectingInfo, setCollectingInfo] = useState(null);
    const [showCallShieldPanel, setShowCallShieldPanel] = useState(false);
    const [showThreatAlert, setShowThreatAlert] = useState(false);
    const [threatTimeline, setThreatTimeline] = useState([]);
    const [callSummary, setCallSummary] = useState(null);

    // Diagnostics state (WebRTC getStats + AudioWorklet + DF-Arena WS + CallShield)
    const [diagnostics, setDiagnostics] = useState({
        iceState: "new",
        signalingState: "closed",
        remoteTrackCount: 0,
        audioContextState: "closed",
        audioContextSampleRate: 0,
        remoteAudioPlaying: false,
        lastWorkletRms: 0,
        nonSilentFrames: 0,
        windowsProduced: 0,
        windowsSent: 0,
        windowsAnswered: 0,
        windowsSkipped: 0,
        detectWsState: "closed",
        gapCount: 0,
        droppedChunks: 0,
        modelStatus: "READY",
        modelDevice: "—",
        modelDtype: "—",
        webrtcCodec: "—",
        webrtcBitrateKbps: null,
        webrtcJitterMs: null,
        webrtcPacketsLost: 0,
        webrtcConcealedSamples: 0,
        webrtcConcealedRatioPct: 0,
        webrtcAudioLevel: null,
        sttEngine: "standby",
        sttStatus: "standby",
        sttReconnects: 0,
        lastTranscriptTime: "—",
        aiProvider: "—",
        lastProviderLatencyMs: null,
        lastProviderError: "none",
        browserAudioProcessing: false,
        micFallbackUsed: false,
        liveWindowMode: "accumulate",
    });

    const diagRef = useRef({
        windowsProduced: 0,
        windowsSent: 0,
        windowsAnswered: 0,
        windowsSkipped: 0,
        lastWorkletRms: 0,
        nonSilentFrames: 0,
        detectWsState: "closed",
        gapCount: 0,
        droppedChunks: 0,
        modelStatus: "READY",
        modelDevice: "—",
        modelDtype: "—",
        webrtcCodec: "—",
        webrtcBitrateKbps: null,
        webrtcJitterMs: null,
        webrtcPacketsLost: 0,
        webrtcConcealedSamples: 0,
        webrtcConcealedRatioPct: 0,
        webrtcAudioLevel: null,
        sttEngine: "standby",
        sttStatus: "standby",
        sttReconnects: 0,
        lastTranscriptTime: "—",
        aiProvider: "—",
        lastProviderLatencyMs: null,
        lastProviderError: "none",
        browserAudioProcessing: false,
        micFallbackUsed: false,
        liveWindowMode: "accumulate",
    });

    const localStreamRef = useRef(null);
    const peerConnectionRef = useRef(null);
    const websocketRef = useRef(null);
    const remoteAudioRef = useRef(null);

    const detectWebSocketRef = useRef(null);
    const detectWsConfiguredRef = useRef(false);
    const pendingDetectFramesRef = useRef([]);
    const remoteTrackIdRef = useRef(null);
    const statsTimerRef = useRef(null);
    const prevInboundStatsRef = useRef({
        bytesReceived: null,
        timestamp: null,
        concealedSamples: null,
        totalSamplesReceived: null,
    });

    const callShieldWebSocketRef = useRef(null);
    const callShieldConfiguredRef = useRef(false);
    const callShieldAnalysisRef = useRef(null);
    const callShieldTranscriptRef = useRef("");
    const threatTimelineRef = useRef([]);

    const remoteStreamRef = useRef(null);
    const detectorEnabledRef = useRef(true);
    const remoteWindowNumberRef = useRef(0);

    // PCM remote-audio pipeline
    const remoteAudioContextRef = useRef(null);
    const remoteAudioSourceRef = useRef(null);
    const remotePcmWorkletRef = useRef(null);
    const remoteSilentGainRef = useRef(null);

    // Detection queue
    const remoteAnalysisQueueRef = useRef([]);
    const remoteProcessingRef = useRef(false);

    const pendingCandidatesRef = useRef([]);
    const callSessionRef = useRef(0);
    const endingCallRef = useRef(false);
    const remotePipelineStartedRef = useRef(false);

    const voipSessionResultsRef = useRef([]);
    const voipSessionStartRef = useRef(null);
    const voipHistorySavedRef = useRef(false);
    const voipLiveSessionIdRef = useRef(null);
    const voipCollectingCountRef = useRef(0);
    const voipLowConfidenceCountRef = useRef(0);
    const voipLatestSummaryRef = useRef(null);
    const voipHasScoredWindowRef = useRef(false);

    const voipProcessingRef = useRef(false);
    const voipFinalizeTimerRef = useRef(null);
    const durationTimerRef = useRef(null);
    const diagTimerRef = useRef(null);

    const syncDiagnosticsSnapshot = () => {
        const pc = peerConnectionRef.current;
        const ac = remoteAudioContextRef.current;
        const audioEl = remoteAudioRef.current;
        const remoteStream = remoteStreamRef.current;
        const dWs = detectWebSocketRef.current;

        const remoteTrackCount = remoteStream
            ? remoteStream.getAudioTracks().filter((t) => t.readyState === "live").length
            : 0;
        const remoteAudioPlaying = Boolean(
            audioEl &&
            audioEl.srcObject &&
            !audioEl.paused &&
            !audioEl.muted &&
            audioEl.readyState >= 2
        );
        const wsStateMap = { 0: "connecting", 1: "open", 2: "closing", 3: "closed" };
        const dWsState = dWs ? (wsStateMap[dWs.readyState] || "closed") : "closed";
        diagRef.current.detectWsState = dWsState;

        setDiagnostics({
            iceState: pc ? pc.iceConnectionState : "closed",
            signalingState: pc ? pc.signalingState : "closed",
            remoteTrackCount,
            audioContextState: ac ? ac.state : "closed",
            audioContextSampleRate: ac ? ac.sampleRate : 0,
            remoteAudioPlaying,
            lastWorkletRms: Number(diagRef.current.lastWorkletRms.toFixed(4)),
            nonSilentFrames: diagRef.current.nonSilentFrames,
            windowsProduced: diagRef.current.windowsProduced,
            windowsSent: diagRef.current.windowsSent,
            windowsAnswered: diagRef.current.windowsAnswered,
            windowsSkipped: diagRef.current.windowsSkipped,
            detectWsState: dWsState,
            gapCount: diagRef.current.gapCount,
            droppedChunks: diagRef.current.droppedChunks,
            modelStatus: diagRef.current.modelStatus,
            modelDevice: diagRef.current.modelDevice,
            modelDtype: diagRef.current.modelDtype,
            webrtcCodec: diagRef.current.webrtcCodec,
            webrtcBitrateKbps: diagRef.current.webrtcBitrateKbps,
            webrtcJitterMs: diagRef.current.webrtcJitterMs,
            webrtcPacketsLost: diagRef.current.webrtcPacketsLost,
            webrtcConcealedSamples: diagRef.current.webrtcConcealedSamples,
            webrtcConcealedRatioPct: diagRef.current.webrtcConcealedRatioPct,
            webrtcAudioLevel: diagRef.current.webrtcAudioLevel,
            sttEngine: diagRef.current.sttEngine,
            sttStatus: diagRef.current.sttStatus,
            sttReconnects: diagRef.current.sttReconnects,
            lastTranscriptTime: diagRef.current.lastTranscriptTime,
            aiProvider: diagRef.current.aiProvider,
            lastProviderLatencyMs: diagRef.current.lastProviderLatencyMs,
            lastProviderError: diagRef.current.lastProviderError,
            browserAudioProcessing: diagRef.current.browserAudioProcessing,
            micFallbackUsed: diagRef.current.micFallbackUsed,
            liveWindowMode: diagRef.current.liveWindowMode,
        });
    };

    const generateVoipLiveSessionId = () => {
        if (typeof crypto !== "undefined" && crypto.randomUUID) {
            return `voip-${crypto.randomUUID()}`;
        }
        return `voip-${Date.now()}-${Math.floor(Math.random() * 1e9)}`;
    };

    const flushVoipServerSession = (useBeacon = false) => {
        const sid = voipLiveSessionIdRef.current;
        if (!sid) {
            return;
        }
        voipLiveSessionIdRef.current = null;
        const url = getApiUrl(`/api/live-detect/end?session_id=${encodeURIComponent(sid)}`);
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

    const cleanup = ({ preserveError = false, useBeacon = false } = {}) => {
        endingCallRef.current = true;
        flushVoipServerSession(useBeacon);

        if (voipFinalizeTimerRef.current) {
            clearTimeout(voipFinalizeTimerRef.current);
            voipFinalizeTimerRef.current = null;
        }

        if (durationTimerRef.current) {
            clearInterval(durationTimerRef.current);
            durationTimerRef.current = null;
        }

        if (diagTimerRef.current) {
            clearInterval(diagTimerRef.current);
            diagTimerRef.current = null;
        }

        if (statsTimerRef.current) {
            clearInterval(statsTimerRef.current);
            statsTimerRef.current = null;
        }

        // Invalidate all pending detection requests
        callSessionRef.current += 1;
        remotePipelineStartedRef.current = false;
        remoteTrackIdRef.current = null;
        prevInboundStatsRef.current = {
            bytesReceived: null,
            timestamp: null,
            concealedSamples: null,
            totalSamplesReceived: null,
        };

        if (detectWebSocketRef.current) {
            const dWs = detectWebSocketRef.current;
            detectWebSocketRef.current = null;
            try {
                dWs.onclose = null;
                dWs.onerror = null;
                dWs.onmessage = null;
                if (dWs.readyState === WebSocket.OPEN) {
                    dWs.send(JSON.stringify({ type: "end" }));
                }
                dWs.close();
            } catch {
                // Ignore
            }
        }
        detectWsConfiguredRef.current = false;
        pendingDetectFramesRef.current = [];

        if (remotePcmWorkletRef.current) {
            try {
                remotePcmWorkletRef.current.port.postMessage("reset");
                remotePcmWorkletRef.current.disconnect();
            } catch {
                // Ignore disconnect errors during teardown
            }
            remotePcmWorkletRef.current = null;
        }

        if (remoteAudioSourceRef.current) {
            try {
                remoteAudioSourceRef.current.disconnect();
            } catch {
                // Ignore
            }
            remoteAudioSourceRef.current = null;
        }

        if (remoteSilentGainRef.current) {
            try {
                remoteSilentGainRef.current.disconnect();
            } catch {
                // Ignore
            }
            remoteSilentGainRef.current = null;
        }

        if (remoteAudioContextRef.current) {
            const ac = remoteAudioContextRef.current;
            remoteAudioContextRef.current = null;
            ac.close().catch(() => {});
        }

        if (remoteStreamRef.current) {
            try {
                remoteStreamRef.current.getTracks().forEach((track) => track.stop());
            } catch {
                // Ignore
            }
            remoteStreamRef.current = null;
        }

        if (remoteAudioRef.current) {
            try {
                remoteAudioRef.current.pause();
                remoteAudioRef.current.srcObject = null;
            } catch {
                // Ignore
            }
        }

        remoteAnalysisQueueRef.current = [];
        remoteProcessingRef.current = false;
        voipProcessingRef.current = false;
        remoteWindowNumberRef.current = 0;

        if (peerConnectionRef.current) {
            try {
                peerConnectionRef.current.onicecandidate = null;
                peerConnectionRef.current.ontrack = null;
                peerConnectionRef.current.onconnectionstatechange = null;
                peerConnectionRef.current.oniceconnectionstatechange = null;
                peerConnectionRef.current.onsignalingstatechange = null;
                peerConnectionRef.current.close();
            } catch {
                // Ignore
            }
            peerConnectionRef.current = null;
        }

        if (websocketRef.current) {
            const ws = websocketRef.current;
            websocketRef.current = null;
            try {
                ws.onclose = null;
                ws.onerror = null;
                ws.onmessage = null;
                if (ws.readyState === WebSocket.OPEN) {
                    ws.send(JSON.stringify({ type: "leave" }));
                }
                ws.close();
            } catch {
                // Ignore
            }
        }

        if (callShieldWebSocketRef.current) {
            const csWs = callShieldWebSocketRef.current;
            callShieldWebSocketRef.current = null;
            try {
                csWs.onclose = null;
                csWs.onerror = null;
                csWs.onmessage = null;
                csWs.close();
            } catch {
                // Ignore
            }
        }
        callShieldConfiguredRef.current = false;

        if (localStreamRef.current) {
            localStreamRef.current.getTracks().forEach((track) => track.stop());
            localStreamRef.current = null;
        }

        pendingCandidatesRef.current = [];

        setIsConnected(false);
        setIsConnecting(false);
        setIsMuted(false);
        setIsIncomingMuted(false);
        incomingMutedRef.current = false;
        setCallDurationSeconds(0);
        setVoiceStatus("standby");
        setUiState("STANDBY");
        setAudioQuality(null);
        setLiveVerdict(null);
        setCollectingInfo(null);
        setMicProcessingNotice(null);
        diagRef.current.browserAudioProcessing = false;
        diagRef.current.micFallbackUsed = false;
        voipCollectingCountRef.current = 0;
        voipLowConfidenceCountRef.current = 0;
        voipLatestSummaryRef.current = null;
        voipHasScoredWindowRef.current = false;

        setIsDetectorEnabled(true);
        detectorEnabledRef.current = true;

        setIsCallShieldEnabled(true);
        callShieldEnabledRef.current = true;

        setCallShieldStatus("standby");
        setCallShieldInterim("");
        setConnectionState("offline");
        setCallRole("unknown");

        if (!preserveError) {
            setError(null);
            setErrorDetails(null);
        }

        syncDiagnosticsSnapshot();
    };

    const startLocalMicrophone = async (peerConnection) => {
        if (localStreamRef.current) {
            const existingTrackIds = new Set(
                peerConnection
                    .getSenders()
                    .map((s) => s.track?.id)
                    .filter(Boolean)
            );
            localStreamRef.current.getTracks().forEach((track) => {
                if (!existingTrackIds.has(track.id)) {
                    peerConnection.addTrack(track, localStreamRef.current);
                }
            });
            return localStreamRef.current;
        }

        const stream = await requestMicrophoneStream();
        const micInfo = getMicrophoneProcessingInfo(stream);
        diagRef.current.browserAudioProcessing = Boolean(micInfo.processingActive);
        diagRef.current.micFallbackUsed = Boolean(micInfo.fallbackUsed);
        if (micInfo.processingActive && micInfo.notice) {
            setMicProcessingNotice(micInfo.notice);
        } else {
            setMicProcessingNotice(null);
        }
        syncDiagnosticsSnapshot();

        const audioTrack = stream.getAudioTracks()[0];
        console.log("SecureVoiceBank VOIP MIC SETTINGS:", audioTrack?.getSettings?.());
        console.log("SecureVoiceBank VOIP MIC CAPABILITIES:", audioTrack?.getCapabilities?.());

        localStreamRef.current = stream;

        stream.getTracks().forEach((track) => {
            const sender = peerConnection.addTrack(track, stream);
            // Request high-bitrate Opus (128 kbps) on the RTCRtpSender so WebRTC
            // preserves voice fidelity instead of dropping to ~24-29 kbps low-bitrate mode.
            if (track.kind === "audio" && sender?.getParameters && sender?.setParameters) {
                try {
                    const params = sender.getParameters();
                    if (!params.encodings || params.encodings.length === 0) {
                        params.encodings = [{}];
                    }
                    params.encodings[0].maxBitrate = 128000;
                    sender.setParameters(params).catch(() => {});
                } catch {
                    // Some browsers ignore maxBitrate before SDP negotiation; mungeOpusSdp also enforces it
                }
            }
        });

        return stream;
    };

    const connectCallShield = (sessionId) => {
        if (!hasPrivacyConsentRef.current || !callShieldEnabledRef.current) {
            return;
        }

        if (
            callShieldWebSocketRef.current &&
            (callShieldWebSocketRef.current.readyState === WebSocket.OPEN ||
                callShieldWebSocketRef.current.readyState === WebSocket.CONNECTING)
        ) {
            return;
        }

        const websocket = new WebSocket(getWsUrl("/ws/callshield"));
        callShieldWebSocketRef.current = websocket;
        callShieldConfiguredRef.current = false;

        websocket.onopen = () => {
            if (sessionId !== callSessionRef.current) {
                websocket.close();
                return;
            }
            console.log("CALLSHIELD WebSocket connected.");
            callShieldConfiguredRef.current = false;

            // Send config immediately if AudioContext is already live
            const ac = remoteAudioContextRef.current;
            if (ac && ac.sampleRate) {
                websocket.send(
                    JSON.stringify({
                        type: "config",
                        sample_rate: ac.sampleRate,
                    })
                );
                callShieldConfiguredRef.current = true;
            }
        };

        websocket.onmessage = (event) => {
            if (sessionId !== callSessionRef.current) {
                return;
            }
            try {
                const message = JSON.parse(event.data);

                if (message.type === "status") {
                    const nextStatus = message.status || "connected";
                    setCallShieldStatus(nextStatus);
                    if (message.stt_engine) {
                        diagRef.current.sttEngine = message.stt_engine;
                    }
                    diagRef.current.sttStatus = nextStatus;
                    if (typeof message.reconnect_count === "number") {
                        diagRef.current.sttReconnects = message.reconnect_count;
                    }

                    if (message.degraded || nextStatus === "degraded" || nextStatus === "reconnecting") {
                        setSttDegradedNotice(
                            message.notice ||
                                (message.stt_engine === "vosk"
                                    ? "Degraded mode: using local Vosk speech-to-text."
                                    : "Speech-to-text reconnecting...")
                        );
                    } else if (nextStatus === "connected") {
                        setSttDegradedNotice(null);
                    }
                    syncDiagnosticsSnapshot();
                    return;
                }

                if (message.type === "provider-warning") {
                    setProviderWarning(message.message || "AI provider degraded; using local security rules.");
                    diagRef.current.aiProvider = message.provider || "local-rules";
                    diagRef.current.lastProviderError = message.message || "provider unavailable";
                    syncDiagnosticsSnapshot();
                    return;
                }

                if (message.type === "transcript") {
                    if (message.stt_engine) {
                        diagRef.current.sttEngine = message.stt_engine;
                    }
                    diagRef.current.lastTranscriptTime = new Date().toLocaleTimeString([], {
                        hour: "2-digit",
                        minute: "2-digit",
                        second: "2-digit",
                    });

                    if (message.is_final && message.text) {
                        const updatedTranscript = callShieldTranscriptRef.current
                            ? `${callShieldTranscriptRef.current} ${message.text}`
                            : message.text;
                        callShieldTranscriptRef.current = updatedTranscript;
                        setCallShieldTranscript(updatedTranscript);
                        setCallShieldInterim("");
                    } else if (!message.is_final && message.text) {
                        // Interim replaces interim
                        setCallShieldInterim(message.text);
                    }
                    syncDiagnosticsSnapshot();
                    return;
                }

                if (message.type === "scam-analysis") {
                    const analysis = message.analysis || null;
                    callShieldAnalysisRef.current = analysis;

                    setCallShieldAnalysis(analysis);
                    setCallShieldStatus("analyzed");

                    if (message.provider) {
                        diagRef.current.aiProvider = message.provider;
                    }
                    if (typeof message.latency_ms === "number") {
                        diagRef.current.lastProviderLatencyMs = message.latency_ms;
                    }
                    if (message.fallback_used || message.provider_warning) {
                        setProviderWarning(
                            message.provider_warning ||
                                "Cloud AI provider unavailable; showing local security rules assessment."
                        );
                        diagRef.current.lastProviderError =
                            message.provider_error || message.provider_warning || "fallback used";
                    } else {
                        setProviderWarning(null);
                        diagRef.current.lastProviderError = "none";
                    }

                    if (analysis) {
                        const riskLevel = String(analysis.risk_level || "LOW").toUpperCase();
                        const riskScore = Number(analysis.risk_score) || 0;

                        const timelineEntry = {
                            id: `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
                            time: new Date().toLocaleTimeString([], {
                                hour: "2-digit",
                                minute: "2-digit",
                                second: "2-digit",
                            }),
                            riskLevel,
                            riskScore,
                            reasons: Array.isArray(analysis.reasons) ? analysis.reasons : [],
                        };

                        threatTimelineRef.current = [
                            ...threatTimelineRef.current,
                            timelineEntry,
                        ];
                        setThreatTimeline(threatTimelineRef.current);

                        if (["HIGH", "CRITICAL"].includes(riskLevel)) {
                            setShowThreatAlert(true);
                        }
                    }

                    syncDiagnosticsSnapshot();
                    return;
                }

                if (message.type === "scam-analysis-error") {
                    console.error("CALLSHIELD AI ANALYSIS ERROR:", message.message);
                    setProviderWarning(message.message || "Conversation analysis provider error.");
                    diagRef.current.lastProviderError = message.message || "analysis error";
                    syncDiagnosticsSnapshot();
                    return;
                }
            } catch (err) {
                console.error("Invalid CallShield message:", err);
            }
        };

        websocket.onerror = (event) => {
            console.error("CALLSHIELD WebSocket error:", event);
            if (sessionId === callSessionRef.current) {
                setProviderWarning("CallShield connection interrupted.");
                diagRef.current.lastProviderError = "CallShield WebSocket error";
                syncDiagnosticsSnapshot();
            }
        };

        websocket.onclose = () => {
            callShieldConfiguredRef.current = false;
            if (callShieldWebSocketRef.current === websocket) {
                callShieldWebSocketRef.current = null;
            }
        };
    };

    const sendVoipDetectReset = (reason = "track_reset") => {
        const ws = detectWebSocketRef.current;
        if (ws && ws.readyState === WebSocket.OPEN) {
            try {
                ws.send(JSON.stringify({ type: "reset", reason }));
            } catch {
                // Ignore
            }
        }
    };

    const handleVoipDetectMessage = (data, sessionId) => {
        if (sessionId !== callSessionRef.current || !data) {
            return;
        }

        if (data.type === "ready") {
            diagRef.current.detectWsState = "open";
            diagRef.current.modelStatus = data.model_status || "READY";
            diagRef.current.modelDevice = data.model_health?.device || diagRef.current.modelDevice;
            diagRef.current.modelDtype = data.model_health?.dtype || diagRef.current.modelDtype;
            setVoiceTelemetry((prev) => ({
                ...prev,
                modelStatus: data.model_status || prev.modelStatus,
                calibrationVerified: Boolean(data.calibration_verified),
            }));
            if (data.model_status === "UNAVAILABLE" || data.ui_state === "MODEL UNAVAILABLE") {
                setUiState("MODEL UNAVAILABLE");
                setVoiceStatus("unavailable");
                setError("Voice authenticity model unavailable.");
            }
            syncDiagnosticsSnapshot();
            return;
        }

        if (data.type === "final") {
            if (data.session_summary) {
                voipLatestSummaryRef.current = data.session_summary;
            }
            return;
        }

        if (data.type === "stats_ack" || data.type === "reset_ack" || data.type === "pong") {
            return;
        }

        if (data.type === "error") {
            setUiState("MODEL UNAVAILABLE");
            setVoiceStatus("unavailable");
            setError(`Voice analysis unavailable: ${data.message || "stream error"}`);
            syncDiagnosticsSnapshot();
            return;
        }

        if (data.type !== "update") {
            return;
        }

        voipProcessingRef.current = false;
        if (data.mode) {
            diagRef.current.liveWindowMode = data.mode;
        }
        diagRef.current.windowsAnswered += 1;
        if (data.diagnostics) {
            diagRef.current.gapCount = data.diagnostics.gap_count ?? diagRef.current.gapCount;
            diagRef.current.droppedChunks = data.diagnostics.dropped_chunks ?? diagRef.current.droppedChunks;
            diagRef.current.modelStatus = data.diagnostics.model_status || diagRef.current.modelStatus;
            diagRef.current.modelDevice = data.diagnostics.model_device || diagRef.current.modelDevice;
            diagRef.current.modelDtype = data.diagnostics.model_dtype || diagRef.current.modelDtype;
        }
        if (data.audio_quality) {
            setAudioQuality(data.audio_quality);
        }
        if (data.session_summary) {
            voipLatestSummaryRef.current = data.session_summary;
        }

        setVoiceTelemetry((prev) => ({
            ...prev,
            modelStatus: data.model_status || prev.modelStatus,
            speechDurationS:
                typeof data.speech_duration_s === "number"
                    ? data.speech_duration_s
                    : prev.speechDurationS,
            latencyMs:
                typeof data.latency_ms === "number" ? data.latency_ms : prev.latencyMs,
            validWindowCount:
                typeof data.valid_window_count === "number"
                    ? data.valid_window_count
                    : prev.validWindowCount,
            effectiveIndependentWindows:
                typeof data.effective_independent_windows === "number"
                    ? data.effective_independent_windows
                    : prev.effectiveIndependentWindows,
            calibrationVerified:
                typeof data.calibration_verified === "boolean"
                    ? data.calibration_verified
                    : prev.calibrationVerified,
            rejectedReason: data.rejected_reason || null,
        }));

        // Explicit MODEL UNAVAILABLE — NEVER display as genuine
        if (data.state === "model_unavailable" || data.ui_state === "MODEL UNAVAILABLE") {
            setUiState("MODEL UNAVAILABLE");
            setVoiceStatus("unavailable");
            setDetectionResult(null);
            setLiveVerdict(null);
            setError(`Voice analysis unavailable: ${data.error || data.message || "model offline"}`);
            syncDiagnosticsSnapshot();
            return;
        }

        if (data.state === "duplicate" || data.state === "busy_buffered") {
            syncDiagnosticsSnapshot();
            return;
        }

        if (data.state === "collecting") {
            voipCollectingCountRef.current += 1;
            setCollectingInfo({
                collected: Number(data.speech_seconds_collected || 0),
                required: Number(data.speech_seconds_required || 4.04),
                provisional: null,
            });
            if (!voipHasScoredWindowRef.current) {
                setVoiceStatus("collecting");
                setUiState("COLLECTING SPEECH");
            }
            syncDiagnosticsSnapshot();
            return;
        }

        if (data.state === "low_quality") {
            voipLowConfidenceCountRef.current += 1;
            setCollectingInfo(null);
            setVoiceStatus("low_quality");
            setUiState("LOW AUDIO QUALITY");
            syncDiagnosticsSnapshot();
            return;
        }

        if (data.speech_detected === false || data.state === "no_speech") {
            setCollectingInfo(null);
            if (!voipHasScoredWindowRef.current) {
                setDetectionResult(null);
                setLiveVerdict(null);
                setVoiceStatus("silence");
                setUiState("NO SPEECH DETECTED");
            } else {
                setVoiceStatus("pause");
            }
            syncDiagnosticsSnapshot();
            return;
        }

        if (data.detection) {
            setCollectingInfo(null);
            const result = data.detection;
            const lv = data.live_verdict || null;

            const batchWindows =
                Array.isArray(result.window_results) && result.window_results.length > 0
                    ? result.window_results
                    : [
                        {
                            verdict: lv?.window_verdict || result.verdict,
                            ai_probability: Number(data.window_score ?? result.window_ai_probability ?? result.ai_probability) || 0,
                            genuine_probability: Number(result.window_genuine_probability ?? result.genuine_probability) || 0,
                            smoothed_ai_probability: Number(data.smoothed_score ?? lv?.smoothed_ai_probability ?? result.ai_probability) || 0,
                        },
                    ];

            for (const win of batchWindows) {
                const wVerdict = win.verdict || lv?.window_verdict || result.verdict;
                const wAi = Number(win.ai_probability) || 0;
                const wSmoothed = Number(win.smoothed_ai_probability ?? lv?.smoothed_ai_probability ?? wAi) || 0;
                voipSessionResultsRef.current.push({
                    verdict: wVerdict,
                    rawVerdict: result.verdict,
                    confidence: Number(lv?.confidence ?? result.confidence) || 0,
                    aiProbability: wAi,
                    aiProbabilityAverage: wSmoothed,
                    genuineProbability: Number((100 - wSmoothed).toFixed(2)),
                    model: result.model || "DF-Arena 1B",
                });
            }

            voipHasScoredWindowRef.current = true;
            setDetectionResult(result);
            setLiveVerdict(lv);
            setVoiceStatus("speech");
            const nextUi =
                data.ui_state ||
                lv?.ui_state ||
                (result.verdict === "AI"
                    ? "AI / SYNTHETIC VOICE DETECTED"
                    : result.verdict === "GENUINE"
                        ? "GENUINE VOICE"
                        : "UNCERTAIN");
            setUiState(nextUi);
            setVoiceTelemetry((prev) => ({
                ...prev,
                windowScore:
                    typeof data.window_score === "number"
                        ? data.window_score
                        : Number(result.window_ai_probability ?? result.ai_probability),
                smoothedScore:
                    typeof data.smoothed_score === "number"
                        ? data.smoothed_score
                        : Number(lv?.smoothed_ai_probability ?? result.ai_probability),
                calibratedProbability:
                    data.calibration_verified && typeof data.calibrated_probability === "number"
                        ? data.calibrated_probability
                        : null,
            }));
            setAnalysisCount(
                Number(data.valid_window_count ?? result.total_valid_windows) ||
                    voipSessionResultsRef.current.length
            );
            syncDiagnosticsSnapshot();
        }
    };

    const connectVoipDetectWebSocket = (sessionId, voipSid, sampleRate, remoteTrackSettings = {}) => {
        if (
            detectWebSocketRef.current &&
            (detectWebSocketRef.current.readyState === WebSocket.OPEN ||
                detectWebSocketRef.current.readyState === WebSocket.CONNECTING)
        ) {
            return detectWebSocketRef.current;
        }

        const ws = new WebSocket(
            getWsUrl(`/ws/detect?session_id=${encodeURIComponent(voipSid)}&source=voip`)
        );
        ws.binaryType = "arraybuffer";
        detectWebSocketRef.current = ws;
        detectWsConfiguredRef.current = false;
        diagRef.current.detectWsState = "connecting";
        syncDiagnosticsSnapshot();

        ws.onopen = () => {
            if (sessionId !== callSessionRef.current) {
                ws.close();
                return;
            }
            ws.send(
                JSON.stringify({
                    type: "config",
                    session_id: voipSid,
                    source: "voip",
                    sample_rate: sampleRate,
                    track_settings: remoteTrackSettings,
                    browser_processing: false,
                })
            );
            detectWsConfiguredRef.current = true;
            diagRef.current.detectWsState = "open";
            while (pendingDetectFramesRef.current.length > 0 && ws.readyState === WebSocket.OPEN) {
                const buf = pendingDetectFramesRef.current.shift();
                ws.send(buf);
                diagRef.current.windowsSent += 1;
            }
            syncDiagnosticsSnapshot();
        };

        ws.onmessage = (event) => {
            if (sessionId !== callSessionRef.current) {
                return;
            }
            try {
                const parsed = JSON.parse(event.data);
                handleVoipDetectMessage(parsed, sessionId);
            } catch (err) {
                console.error("Invalid /ws/detect message:", err);
            }
        };

        ws.onerror = () => {
            if (sessionId !== callSessionRef.current || endingCallRef.current) {
                return;
            }
            diagRef.current.detectWsState = "error";
            setUiState("MODEL UNAVAILABLE");
            setVoiceStatus("unavailable");
            setError("Voice detection WebSocket connection failed.");
            syncDiagnosticsSnapshot();
        };

        ws.onclose = () => {
            detectWsConfiguredRef.current = false;
            if (detectWebSocketRef.current === ws) {
                detectWebSocketRef.current = null;
            }
            diagRef.current.detectWsState = "closed";
            if (sessionId === callSessionRef.current && !endingCallRef.current && detectorEnabledRef.current) {
                setUiState("MODEL UNAVAILABLE");
                setVoiceStatus("unavailable");
            }
            syncDiagnosticsSnapshot();
        };

        return ws;
    };

    const startWebRtcStatsPolling = (peerConnection, sessionId) => {
        if (statsTimerRef.current) {
            clearInterval(statsTimerRef.current);
            statsTimerRef.current = null;
        }
        statsTimerRef.current = setInterval(async () => {
            if (sessionId !== callSessionRef.current || !peerConnection || peerConnection.connectionState === "closed") {
                return;
            }
            try {
                const report = await peerConnection.getStats();
                let inboundAudio = null;
                const codecsById = new Map();
                report.forEach((stat) => {
                    if (stat.type === "codec") {
                        codecsById.set(stat.id, stat);
                    } else if (stat.type === "inbound-rtp" && (stat.kind === "audio" || stat.mediaType === "audio")) {
                        inboundAudio = stat;
                    }
                });
                if (!inboundAudio) {
                    return;
                }

                const codecStat = inboundAudio.codecId ? codecsById.get(inboundAudio.codecId) : null;
                const codecName = codecStat?.mimeType || diagRef.current.webrtcCodec || "audio/opus";
                const prev = prevInboundStatsRef.current;

                let bitrateKbps = diagRef.current.webrtcBitrateKbps;
                if (
                    prev.bytesReceived != null &&
                    prev.timestamp != null &&
                    inboundAudio.timestamp > prev.timestamp &&
                    inboundAudio.bytesReceived >= prev.bytesReceived
                ) {
                    const dtSec = (inboundAudio.timestamp - prev.timestamp) / 1000.0;
                    if (dtSec > 0.05) {
                        bitrateKbps = Number(
                            (((inboundAudio.bytesReceived - prev.bytesReceived) * 8.0) / dtSec / 1000.0).toFixed(1)
                        );
                    }
                }

                let concealedRatio = 0;
                const curConcealed = Number(inboundAudio.concealedSamples || 0);
                const curTotalSamples = Number(inboundAudio.totalSamplesReceived || 0);
                if (
                    prev.concealedSamples != null &&
                    prev.totalSamplesReceived != null &&
                    curTotalSamples > prev.totalSamplesReceived
                ) {
                    const dC = Math.max(0, curConcealed - prev.concealedSamples);
                    const dT = curTotalSamples - prev.totalSamplesReceived;
                    concealedRatio = Math.min(1.0, dC / dT);
                }

                prevInboundStatsRef.current = {
                    bytesReceived: inboundAudio.bytesReceived,
                    timestamp: inboundAudio.timestamp,
                    concealedSamples: curConcealed,
                    totalSamplesReceived: curTotalSamples,
                };

                const jitterMs =
                    typeof inboundAudio.jitter === "number"
                        ? Number((inboundAudio.jitter * 1000.0).toFixed(2))
                        : null;
                const packetsLost = Number(inboundAudio.packetsLost || 0);
                const audioLevel =
                    typeof inboundAudio.audioLevel === "number"
                        ? Number(inboundAudio.audioLevel.toFixed(4))
                        : null;

                diagRef.current.webrtcCodec = codecName;
                diagRef.current.webrtcBitrateKbps = bitrateKbps;
                diagRef.current.webrtcJitterMs = jitterMs;
                diagRef.current.webrtcPacketsLost = packetsLost;
                diagRef.current.webrtcConcealedSamples = curConcealed;
                diagRef.current.webrtcConcealedRatioPct = Number((concealedRatio * 100.0).toFixed(2));
                diagRef.current.webrtcAudioLevel = audioLevel;

                const dWs = detectWebSocketRef.current;
                if (dWs && dWs.readyState === WebSocket.OPEN) {
                    dWs.send(
                        JSON.stringify({
                            type: "stats",
                            codec: codecName,
                            bitrate_kbps: bitrateKbps,
                            jitter_ms: jitterMs,
                            packets_lost: packetsLost,
                            concealed_samples: curConcealed,
                            total_samples_received: curTotalSamples,
                            concealed_ratio: Number(concealedRatio.toFixed(4)),
                            audio_level: audioLevel,
                        })
                    );
                }
                syncDiagnosticsSnapshot();
            } catch {
                // Ignore transient getStats errors during teardown
            }
        }, 1000);
    };

    const teardownRemoteAudioPipeline = () => {
        remotePipelineStartedRef.current = false;
        if (remotePcmWorkletRef.current) {
            try {
                remotePcmWorkletRef.current.port.postMessage("reset");
                remotePcmWorkletRef.current.disconnect();
            } catch {}
            remotePcmWorkletRef.current = null;
        }
        if (remoteAudioSourceRef.current) {
            try { remoteAudioSourceRef.current.disconnect(); } catch {}
            remoteAudioSourceRef.current = null;
        }
        if (remoteSilentGainRef.current) {
            try { remoteSilentGainRef.current.disconnect(); } catch {}
            remoteSilentGainRef.current = null;
        }
        if (remoteAudioContextRef.current) {
            const ac = remoteAudioContextRef.current;
            remoteAudioContextRef.current = null;
            ac.close().catch(() => {});
        }
    };

    const startRemotePCMRecording = async (stream, sessionId, remoteTrack = null) => {
        if (!stream) {
            return;
        }
        const tracks = stream.getAudioTracks();
        if (!tracks.length) {
            console.error("Remote stream has no audio tracks.");
            return;
        }
        const activeTrack = remoteTrack || tracks[0];

        // If a track replacement occurred, tear down the old remote audio graph cleanly!
        if (remotePipelineStartedRef.current) {
            if (remoteTrackIdRef.current === activeTrack.id) {
                return;
            }
            teardownRemoteAudioPipeline();
            sendVoipDetectReset("track_replaced");
        }

        remotePipelineStartedRef.current = true;
        remoteTrackIdRef.current = activeTrack.id;

        if (!voipLiveSessionIdRef.current) {
            voipLiveSessionIdRef.current = generateVoipLiveSessionId();
            voipCollectingCountRef.current = 0;
            voipLowConfidenceCountRef.current = 0;
            voipLatestSummaryRef.current = null;
            voipHasScoredWindowRef.current = false;
        }

        try {
            const audioContext = createMatchedAudioContext(activeTrack);
            remoteAudioContextRef.current = audioContext;

            if (audioContext.state === "suspended") {
                await audioContext.resume();
            }

            if (sessionId !== callSessionRef.current) {
                audioContext.close().catch(() => {});
                return;
            }

            const remoteTrackSettings = activeTrack?.getSettings?.() || {};
            console.log("SecureVoiceBank REMOTE TRACK SETTINGS:", remoteTrackSettings, "AudioContext:", audioContext.sampleRate);

            // Open ONE dedicated /ws/detect WebSocket for this (session, voip)
            connectVoipDetectWebSocket(
                sessionId,
                voipLiveSessionIdRef.current,
                audioContext.sampleRate,
                remoteTrackSettings
            );

            // Send CallShield config now that we know the true AudioContext sampleRate
            const csWs = callShieldWebSocketRef.current;
            if (
                csWs &&
                csWs.readyState === WebSocket.OPEN &&
                !callShieldConfiguredRef.current
            ) {
                csWs.send(
                    JSON.stringify({
                        type: "config",
                        sample_rate: audioContext.sampleRate,
                    })
                );
                callShieldConfiguredRef.current = true;
            }

            await audioContext.audioWorklet.addModule(pcmWorkletUrl);

            if (sessionId !== callSessionRef.current) {
                audioContext.close().catch(() => {});
                return;
            }

            // Strictly tap ONLY the isolated remote incoming MediaStreamTrack!
            const isolatedRemoteStream = new MediaStream([activeTrack]);
            const source = audioContext.createMediaStreamSource(isolatedRemoteStream);
            remoteAudioSourceRef.current = source;

            const worklet = new AudioWorkletNode(audioContext, "pcm-recorder-processor");
            remotePcmWorkletRef.current = worklet;

            const silentGain = audioContext.createGain();
            silentGain.gain.value = 0;
            remoteSilentGainRef.current = silentGain;

            source.connect(worklet);
            worklet.connect(silentGain);
            silentGain.connect(audioContext.destination);

            worklet.port.onmessage = (event) => {
                if (sessionId !== callSessionRef.current) {
                    return;
                }

                const msgType = event.data?.type;
                const samples = event.data?.samples;
                const sampleRate = event.data?.sampleRate;
                const rms = Number(event.data?.rms || 0);

                if (!samples || !samples.length) {
                    return;
                }

                diagRef.current.lastWorkletRms = rms;
                if (rms > 0.0005) {
                    diagRef.current.nonSilentFrames += 1;
                }

                // 1. Stream ~200ms Int16 PCM frames to CallShield STT (separate WS)
                if (msgType === "stream") {
                    if (hasPrivacyConsentRef.current && callShieldEnabledRef.current) {
                        const callShieldWebSocket = callShieldWebSocketRef.current;
                        if (
                            callShieldWebSocket &&
                            callShieldWebSocket.readyState === WebSocket.OPEN
                        ) {
                            if (!callShieldConfiguredRef.current) {
                                callShieldWebSocket.send(
                                    JSON.stringify({
                                        type: "config",
                                        sample_rate: sampleRate,
                                    })
                                );
                                callShieldConfiguredRef.current = true;
                            }
                            if (callShieldWebSocket.bufferedAmount < 262144) {
                                const pcmBuffer = float32ToInt16Buffer(samples);
                                callShieldWebSocket.send(pcmBuffer);
                            }
                        }
                    }
                    return;
                }

                // 2. Continuous 1.0-second Float32 PCM chunks with seq over /ws/detect
                if (msgType !== "audio") {
                    return;
                }

                diagRef.current.windowsProduced += 1;

                if (!detectorEnabledRef.current) {
                    syncDiagnosticsSnapshot();
                    return;
                }

                const seq = remoteWindowNumberRef.current;
                remoteWindowNumberRef.current += 1;
                const frameBuffer = packPcmWsFrame(seq, sampleRate, samples, 0);
                const dWs = detectWebSocketRef.current;

                if (dWs && dWs.readyState === WebSocket.OPEN && detectWsConfiguredRef.current) {
                    if (dWs.bufferedAmount > 1024 * 1024) {
                        diagRef.current.windowsSkipped += 1;
                        syncDiagnosticsSnapshot();
                        return;
                    }
                    voipProcessingRef.current = true;
                    if (!voipHasScoredWindowRef.current) {
                        setVoiceStatus("analyzing");
                    }
                    dWs.send(frameBuffer);
                    diagRef.current.windowsSent += 1;
                } else if (dWs && dWs.readyState === WebSocket.CONNECTING) {
                    if (pendingDetectFramesRef.current.length >= 4) {
                        pendingDetectFramesRef.current.shift();
                        diagRef.current.windowsSkipped += 1;
                    }
                    pendingDetectFramesRef.current.push(frameBuffer);
                }

                syncDiagnosticsSnapshot();
            };

            worklet.port.onmessageerror = (err) => {
                console.error("Remote PCM worklet message error:", err);
            };

            worklet.onprocessorerror = (err) => {
                console.error("Remote PCM processor error:", err);
            };

            syncDiagnosticsSnapshot();
        } catch (err) {
            remotePipelineStartedRef.current = false;
            console.error("Failed to start remote PCM analysis:", err);
            setUiState("MODEL UNAVAILABLE");
            setVoiceStatus("unavailable");
            setError(`Remote audio analysis failed: ${err.message}`);
        }
    };

    const createPeerConnection = (sessionId) => {
        const peerConnection = new RTCPeerConnection({
            iceServers: [
                {
                    urls: "stun:stun.l.google.com:19302",
                },
            ],
        });

        peerConnection.onicecandidate = (event) => {
            if (
                event.candidate &&
                websocketRef.current &&
                websocketRef.current.readyState === WebSocket.OPEN
            ) {
                websocketRef.current.send(
                    JSON.stringify({
                        type: "ice-candidate",
                        candidate: event.candidate,
                    })
                );
            }
        };

        peerConnection.oniceconnectionstatechange = () => {
            syncDiagnosticsSnapshot();
        };

        peerConnection.onsignalingstatechange = () => {
            syncDiagnosticsSnapshot();
        };

        peerConnection.ontrack = (event) => {
            if (sessionId !== callSessionRef.current) {
                return;
            }
            if (event.track?.kind !== "audio") {
                return;
            }
            // Strictly confirm we are analyzing the REMOTE participant's incoming receiver track
            const isRemoteReceiverTrack = peerConnection
                .getReceivers()
                .some((r) => r.track === event.track);
            const isLocalTrack = Boolean(
                localStreamRef.current
                    ?.getAudioTracks()
                    ?.some((lt) => lt === event.track)
            );
            if (!isRemoteReceiverTrack || isLocalTrack) {
                console.warn("Ignoring non-remote audio track in VoIPDetector.ontrack");
                return;
            }

            const remoteTrack = event.track;
            // Reset backend rolling audio buffers on remote track mute/unmute/ended so
            // pre-mute and post-unmute audio are never spliced across a discontinuity!
            remoteTrack.onmute = () => {
                if (sessionId === callSessionRef.current) {
                    sendVoipDetectReset("remote_track_muted");
                }
            };
            remoteTrack.onunmute = () => {
                if (sessionId === callSessionRef.current) {
                    sendVoipDetectReset("remote_track_unmuted");
                }
            };
            remoteTrack.onended = () => {
                if (sessionId === callSessionRef.current) {
                    sendVoipDetectReset("remote_track_ended");
                }
            };

            const remoteStream = event.streams[0] || new MediaStream([remoteTrack]);
            remoteStreamRef.current = remoteStream;

            // Attach remote audio to an active playing <audio> element (required by Chrome so WebRTC audio decodes non-silent PCM)
            if (remoteAudioRef.current) {
                remoteAudioRef.current.srcObject = remoteStream;
                remoteAudioRef.current.muted = incomingMutedRef.current;
                remoteAudioRef.current.play().catch((err) => {
                    console.log("Autoplay waiting for user interaction:", err);
                });
            }

            if (hasPrivacyConsentRef.current) {
                setShowCallShieldPanel(true);
                connectCallShield(sessionId);
            }

            startWebRtcStatsPolling(peerConnection, sessionId);
            startRemotePCMRecording(remoteStream, sessionId, remoteTrack);
            syncDiagnosticsSnapshot();
        };

        peerConnection.onconnectionstatechange = () => {
            if (sessionId !== callSessionRef.current) {
                return;
            }

            const state = peerConnection.connectionState;
            setConnectionState(state);

            if (state === "connected") {
                setIsConnected(true);
                setIsConnecting(false);
                if (!voipSessionStartRef.current) {
                    voipSessionStartRef.current = Date.now();
                }
                if (!durationTimerRef.current) {
                    durationTimerRef.current = setInterval(() => {
                        if (voipSessionStartRef.current) {
                            setCallDurationSeconds(
                                Math.floor((Date.now() - voipSessionStartRef.current) / 1000)
                            );
                        }
                    }, 1000);
                }
            }

            if (state === "failed" || state === "closed") {
                setIsConnected(false);
                setIsConnecting(false);
            }

            syncDiagnosticsSnapshot();
        };

        peerConnectionRef.current = peerConnection;
        return peerConnection;
    };

    const handleOffer = async (offer, sessionId) => {
        const peerConnection = peerConnectionRef.current;
        if (!peerConnection || sessionId !== callSessionRef.current) {
            return;
        }

        // Start local microphone BEFORE creating answer so call is bidirectional (two-way audio)
        await startLocalMicrophone(peerConnection);

        await peerConnection.setRemoteDescription(new RTCSessionDescription(offer));

        for (const candidate of pendingCandidatesRef.current) {
            try {
                await peerConnection.addIceCandidate(new RTCIceCandidate(candidate));
            } catch (err) {
                console.error("Failed to flush ICE candidate:", err);
            }
        }
        pendingCandidatesRef.current = [];

        const rawAnswer = await peerConnection.createAnswer();
        const answer = {
            type: rawAnswer.type,
            sdp: mungeOpusSdp(rawAnswer.sdp, { maxAverageBitrate: 128000 }),
        };
        await peerConnection.setLocalDescription(answer);

        if (
            websocketRef.current &&
            websocketRef.current.readyState === WebSocket.OPEN
        ) {
            websocketRef.current.send(
                JSON.stringify({
                    type: "answer",
                    answer,
                })
            );
        }
    };

    const handleAnswer = async (answer, sessionId) => {
        const peerConnection = peerConnectionRef.current;
        if (!peerConnection || sessionId !== callSessionRef.current) {
            return;
        }

        await peerConnection.setRemoteDescription(new RTCSessionDescription(answer));

        for (const candidate of pendingCandidatesRef.current) {
            try {
                await peerConnection.addIceCandidate(new RTCIceCandidate(candidate));
            } catch (err) {
                console.error("Failed to flush ICE candidate:", err);
            }
        }
        pendingCandidatesRef.current = [];
    };

    const handleIceCandidate = async (candidate, sessionId) => {
        const peerConnection = peerConnectionRef.current;
        if (!peerConnection || sessionId !== callSessionRef.current) {
            return;
        }

        if (peerConnection.remoteDescription) {
            try {
                await peerConnection.addIceCandidate(new RTCIceCandidate(candidate));
            } catch (err) {
                console.error("Failed to add ICE candidate:", err);
            }
        } else {
            pendingCandidatesRef.current.push(candidate);
        }
    };

    const startCall = async (targetRoomId) => {
        const normalizedRoom = parseRoomInput(targetRoomId) || generateRoomCode();

        // Clear any leftover resources before starting a fresh call
        cleanup();
        endingCallRef.current = false;

        setActiveRoomId(normalizedRoom);
        setRoomInput(normalizedRoom);

        // Clear results from the previous call.
        setDetectionResult(null);
        setVoiceStatus("standby");
        setUiState("STANDBY");
        setAudioQuality(null);
        setVoiceTelemetry({
            windowScore: null,
            smoothedScore: null,
            calibratedProbability: null,
            calibrationVerified: false,
            speechDurationS: 0,
            latencyMs: null,
            validWindowCount: 0,
            effectiveIndependentWindows: 0,
            modelStatus: "READY",
            rejectedReason: null,
        });
        setAnalysisCount(0);

        setCallShieldTranscript("");
        callShieldTranscriptRef.current = "";
        setCallShieldInterim("");
        setCallShieldAnalysis(null);
        setCallShieldStatus(hasPrivacyConsentRef.current ? "standby" : "disabled");
        setSttDegradedNotice(null);
        setProviderWarning(null);

        setIsCallShieldEnabled(hasPrivacyConsentRef.current);
        callShieldEnabledRef.current = hasPrivacyConsentRef.current;

        setShowCallShieldPanel(hasPrivacyConsentRef.current);
        setShowThreatAlert(false);
        setThreatTimeline([]);
        setCallSummary(null);
        callShieldAnalysisRef.current = null;
        threatTimelineRef.current = [];

        diagRef.current = {
            windowsProduced: 0,
            windowsSent: 0,
            windowsAnswered: 0,
            windowsSkipped: 0,
            lastWorkletRms: 0,
            nonSilentFrames: 0,
            detectWsState: "closed",
            gapCount: 0,
            droppedChunks: 0,
            modelStatus: "READY",
            modelDevice: "—",
            modelDtype: "—",
            webrtcCodec: "—",
            webrtcBitrateKbps: null,
            webrtcJitterMs: null,
            webrtcPacketsLost: 0,
            webrtcConcealedSamples: 0,
            webrtcConcealedRatioPct: 0,
            webrtcAudioLevel: null,
            sttEngine: hasPrivacyConsentRef.current ? "connecting" : "disabled",
            sttStatus: hasPrivacyConsentRef.current ? "connecting" : "disabled",
            sttReconnects: 0,
            lastTranscriptTime: "—",
            aiProvider: "—",
            lastProviderLatencyMs: null,
            lastProviderError: "none",
            browserAudioProcessing: false,
            micFallbackUsed: false,
            liveWindowMode: "accumulate",
        };

        const sessionId = callSessionRef.current + 1;
        callSessionRef.current = sessionId;

        try {
            setError(null);
            setErrorDetails(null);
            setIsConnecting(true);
            setConnectionState("connecting");
            setCallRole("unknown");

            voipSessionResultsRef.current = [];
            voipSessionStartRef.current = null;
            voipHistorySavedRef.current = false;

            const peerConnection = createPeerConnection(sessionId);

            if (IS_DEV && !diagTimerRef.current) {
                diagTimerRef.current = setInterval(syncDiagnosticsSnapshot, 500);
            }

            const websocket = new WebSocket(getWsUrl(`/ws/${normalizedRoom}`));
            websocketRef.current = websocket;

            websocket.onopen = () => {
                if (sessionId !== callSessionRef.current) {
                    websocket.close();
                    return;
                }
                websocket.send(JSON.stringify({ type: "join" }));
            };

            websocket.onmessage = async (event) => {
                if (sessionId !== callSessionRef.current) {
                    return;
                }

                const message = JSON.parse(event.data);

                if (message.type === "room-full" || message.type === "room-limit") {
                    setError(message.message || "This call room is currently unavailable.");
                    cleanup({ preserveError: true });
                    return;
                }

                if (message.type === "waiting") {
                    setCallRole("caller");
                    setConnectionState("waiting");
                    setIsConnecting(true);
                    return;
                }

                if (message.type === "peer-present") {
                    setCallRole("participant");
                    setConnectionState("connecting");
                    setIsConnecting(true);
                    return;
                }

                if (message.type === "peer-joined") {
                    setCallRole("caller");
                    setConnectionState("connecting");

                    try {
                        await startLocalMicrophone(peerConnection);
                        if (sessionId !== callSessionRef.current) {
                            return;
                        }
                        const rawOffer = await peerConnection.createOffer();
                        const offer = {
                            type: rawOffer.type,
                            sdp: mungeOpusSdp(rawOffer.sdp, { maxAverageBitrate: 128000 }),
                        };
                        await peerConnection.setLocalDescription(offer);

                        if (websocket.readyState === WebSocket.OPEN) {
                            websocket.send(
                                JSON.stringify({
                                    type: "offer",
                                    offer,
                                })
                            );
                        }
                    } catch (microphoneError) {
                        console.error("Could not start caller microphone:", microphoneError);
                        const formatted = formatMicrophoneError(microphoneError);
                        setError(formatted.message);
                        setErrorDetails(formatted.technicalDetails);
                        cleanup({ preserveError: true });
                    }
                    return;
                }

                if (message.type === "offer") {
                    setCallRole("participant");
                    if (hasPrivacyConsentRef.current) {
                        setShowCallShieldPanel(true);
                    }
                    try {
                        await handleOffer(message.offer, sessionId);
                    } catch (offerErr) {
                        console.error("Failed to handle incoming offer:", offerErr);
                        const formatted = formatMicrophoneError(offerErr);
                        setError(formatted.message);
                        setErrorDetails(formatted.technicalDetails);
                        cleanup({ preserveError: true });
                    }
                    return;
                }

                if (message.type === "answer") {
                    await handleAnswer(message.answer, sessionId);
                    return;
                }

                if (message.type === "ice-candidate") {
                    await handleIceCandidate(message.candidate, sessionId);
                    return;
                }

                if (message.type === "peer-left") {
                    setError("The other participant ended the call.");
                    finalizeVoipSession({ preserveError: true });
                    return;
                }
            };

            websocket.onerror = () => {
                if (sessionId !== callSessionRef.current || endingCallRef.current) {
                    return;
                }
                setError("Could not connect to the signaling server. Please verify the backend is running.");
                cleanup({ preserveError: true });
            };

            websocket.onclose = () => {
                if (sessionId !== callSessionRef.current || endingCallRef.current) {
                    return;
                }
                setError("Connection to the backend server was lost. Call ended.");
                finalizeVoipSession({ skipWait: true, preserveError: true });
            };
        } catch (err) {
            console.error("Could not start VoIP session:", err);
            setError(err.message || "Could not start the VoIP session.");
            cleanup({ preserveError: true });
        }
    };

    const handleCreateCall = () => {
        const newRoom = generateRoomCode();
        startCall(newRoom);
    };

    const handleJoinCall = () => {
        const parsed = parseRoomInput(roomInput);
        if (!parsed) {
            setError("Enter a room code or paste an invite link to join a call.");
            return;
        }
        startCall(parsed);
    };

    const handleCopyInvite = async () => {
        const room = activeRoomId || parseRoomInput(roomInput);
        if (!room) {
            return;
        }
        const inviteUrl = `${window.location.origin}/?room=${room}`;
        try {
            if (navigator.clipboard?.writeText) {
                await navigator.clipboard.writeText(inviteUrl);
            }
        } catch {
            // Clipboard may be restricted in headless mode; still show room code
        }
        setCopiedInvite(true);
        setTimeout(() => setCopiedInvite(false), 2000);
    };

    const computeAuthoritativeVoipSummary = () => {
        const backend = voipLatestSummaryRef.current;
        const results = voipSessionResultsRef.current || [];
        const speechResults = results.filter(
            (r) => r.verdict === "AI" || r.verdict === "GENUINE" || r.verdict === "UNCERTAIN"
        );

        if (backend && Number(backend.valid_speech_windows || 0) > 0) {
            const totalWindows = Number(backend.valid_speech_windows) || 0;
            const aiWindows = Number(backend.ai_windows) || 0;
            const genuineWindows = Number(backend.genuine_windows) || 0;
            const uncertainWindows = Number(backend.uncertain_windows) || 0;
            const rejectedWindows = Number(backend.rejected_windows) || 0;
            const collectingWindows =
                Number(backend.collecting_chunks ?? voipCollectingCountRef.current) || 0;
            const silenceWindows = Number(backend.silence_chunks) || 0;
            const verdict = backend.verdict || "UNCERTAIN";
            const classification =
                backend.classification ||
                (verdict === "AI"
                    ? "AI / SPOOF"
                    : verdict === "GENUINE"
                        ? "GENUINE HUMAN"
                        : "UNCERTAIN");
            return {
                hasVoiceData: true,
                verdict,
                classification,
                reason: backend.reason || "",
                confidence: Number(backend.confidence) || 0,
                averageConfidence: Number(backend.average_confidence ?? backend.confidence) || 0,
                smoothedAiProbability: Number(backend.smoothed_ai_probability) || 0,
                smoothedGenuineProbability: Number(backend.smoothed_genuine_probability) || 0,
                averageAiProbability: Number(backend.average_ai_probability) || 0,
                averageGenuineProbability: Number(backend.average_genuine_probability) || 0,
                peakAiProbability: Number(backend.peak_ai_probability) || 0,
                totalWindows,
                speechWindows: totalWindows,
                aiWindows,
                genuineWindows,
                uncertainWindows,
                rejectedWindows,
                collectingWindows,
                lowConfidenceWindows: rejectedWindows + voipLowConfidenceCountRef.current,
                silenceWindows,
                threshold: Number(backend.ai_threshold) || 85,
                model: speechResults[0]?.model || "DF-Arena 1B",
            };
        }

        // Fallback if backend summary is unavailable: mirror the exact VoIP 3-state
        // smoothed median + 85% / 60% / 3-consecutive rule (never 1-window peak flip).
        const speechWindows = speechResults.length;
        if (speechWindows === 0) {
            return {
                hasVoiceData: false,
                verdict: "UNCERTAIN",
                classification: "UNCERTAIN",
                reason: "No valid speech windows analyzed.",
                confidence: 0,
                averageConfidence: 0,
                smoothedAiProbability: 0,
                smoothedGenuineProbability: 0,
                averageAiProbability: 0,
                averageGenuineProbability: 0,
                peakAiProbability: 0,
                totalWindows: 0,
                speechWindows: 0,
                aiWindows: 0,
                genuineWindows: 0,
                uncertainWindows: 0,
                rejectedWindows: 0,
                collectingWindows: voipCollectingCountRef.current,
                lowConfidenceWindows: voipLowConfidenceCountRef.current,
                silenceWindows: 0,
                threshold: 85,
                model: "DF-Arena 1B",
            };
        }

        const aiWindows = speechResults.filter((r) => r.verdict === "AI").length;
        const genuineWindows = speechResults.filter((r) => r.verdict === "GENUINE").length;
        const uncertainWindows = speechResults.filter((r) => r.verdict === "UNCERTAIN").length;

        const smoothedVals = speechResults.map((r) => Number(r.aiProbabilityAverage || 0));
        const sortedSmoothed = [...smoothedVals].sort((a, b) => a - b);
        const mid = Math.floor(sortedSmoothed.length / 2);
        const medianAi =
            sortedSmoothed.length % 2 === 0
                ? (sortedSmoothed[mid - 1] + sortedSmoothed[mid]) / 2
                : sortedSmoothed[mid];
        const averageAiProbability =
            smoothedVals.reduce((s, v) => s + v, 0) / speechWindows;
        const averageGenuineProbability = 100 - averageAiProbability;
        const peakAiProbability = Math.max(
            ...speechResults.map((r) => Number(r.aiProbability || 0))
        );

        let maxConsecAi = 0;
        let curConsecAi = 0;
        for (const r of speechResults) {
            if (r.verdict === "AI") {
                curConsecAi += 1;
                if (curConsecAi > maxConsecAi) maxConsecAi = curConsecAi;
            } else {
                curConsecAi = 0;
            }
        }
        const recent = speechResults.slice(-5);
        const recentAiRatio =
            recent.filter((r) => r.verdict === "AI").length / Math.max(1, recent.length);

        let verdict = "UNCERTAIN";
        if (medianAi >= 85 && recentAiRatio >= 0.6 && maxConsecAi >= 3) {
            verdict = "AI";
        } else if (medianAi <= 50 && recentAiRatio < 0.6 && maxConsecAi < 2) {
            verdict = "GENUINE";
        }
        const classification =
            verdict === "AI"
                ? "AI / SPOOF"
                : verdict === "GENUINE"
                    ? "GENUINE HUMAN"
                    : "UNCERTAIN";
        const confidence =
            verdict === "AI"
                ? medianAi
                : verdict === "GENUINE"
                    ? 100 - medianAi
                    : Math.min(65, Math.max(medianAi, 100 - medianAi));

        return {
            hasVoiceData: true,
            verdict,
            classification,
            reason: "",
            confidence,
            averageConfidence: confidence,
            smoothedAiProbability: medianAi,
            smoothedGenuineProbability: 100 - medianAi,
            averageAiProbability,
            averageGenuineProbability,
            peakAiProbability,
            totalWindows: speechWindows,
            speechWindows,
            aiWindows,
            genuineWindows,
            uncertainWindows,
            rejectedWindows: 0,
            collectingWindows: voipCollectingCountRef.current,
            lowConfidenceWindows: voipLowConfidenceCountRef.current,
            silenceWindows: Math.max(
                0,
                remoteWindowNumberRef.current - speechWindows - voipCollectingCountRef.current
            ),
            threshold: 85,
            model: speechResults[0]?.model || "DF-Arena 1B",
        };
    };

    const saveVoipSessionToHistory = (precomputedSummary = null) => {
        if (voipHistorySavedRef.current) {
            return;
        }

        const summary = precomputedSummary || computeAuthoritativeVoipSummary();
        const latestCallShield = callShieldAnalysisRef.current;

        // Save if we completed at least one valid DF-Arena voice window OR a CallShield assessment
        if (!summary.hasVoiceData && !latestCallShield) {
            return;
        }

        const duration = voipSessionStartRef.current
            ? (Date.now() - voipSessionStartRef.current) / 1000
            : 0;

        if (isHistoryAutoSaveEnabled()) {
            saveHistory({
                source: "VoIP Monitor",
                verdict: summary.verdict,
                classification: summary.classification,
                confidence: Number(summary.confidence.toFixed(2)),
                averageAi: Number(summary.averageAiProbability.toFixed(2)),
                genuineProbability: Number(summary.averageGenuineProbability.toFixed(2)),
                peakAi: Number(summary.peakAiProbability.toFixed(2)),
                windowsAnalyzed: Math.max(remoteWindowNumberRef.current, summary.totalWindows),
                speechWindows: summary.speechWindows,
                aiWindows: summary.aiWindows,
                genuineWindows: summary.genuineWindows,
                uncertainWindows: summary.uncertainWindows,
                rejectedWindows: summary.rejectedWindows,
                collectingWindows: summary.collectingWindows,
                lowConfidenceWindows: summary.lowConfidenceWindows,
                silenceWindows: summary.silenceWindows,
                threshold: summary.threshold,
                duration: Number(duration.toFixed(1)),
                model: summary.model,

                ...(latestCallShield
                    ? {
                        callShieldRiskLevel: latestCallShield.risk_level || "LOW",
                        callShieldRiskScore: Number(latestCallShield.risk_score || 0),
                        callShieldReasons: Array.isArray(latestCallShield.reasons)
                            ? latestCallShield.reasons
                            : [],
                        callShieldRecommendation: latestCallShield.recommendation || "",
                        callShieldTranscript: callShieldTranscriptRef.current || "",
                    }
                    : {}),

                conversationRisk: latestCallShield?.risk_level || "UNKNOWN",
                conversationRiskScore: Number(latestCallShield?.risk_score) || 0,
                threatCount: threatTimelineRef.current.length,
                threatTimeline: threatTimelineRef.current.map((event) => ({
                    time: event.time,
                    riskLevel: event.riskLevel,
                    riskScore: event.riskScore,
                    reason: event.reasons?.[0] || "",
                })),
                threatReasons: Array.isArray(latestCallShield?.reasons)
                    ? latestCallShield.reasons.slice(0, 5)
                    : [],
                conversationRecommendation: latestCallShield?.recommendation || "",
            });
        }

        voipHistorySavedRef.current = true;
    };

    const finalizeVoipSession = ({ skipWait = false, preserveError = false } = {}) => {
        if (voipHistorySavedRef.current) {
            cleanup({ preserveError });
            return;
        }

        // Prevent duplicate calls while waiting
        endingCallRef.current = true;

        const analysisStillProcessing =
            !skipWait &&
            (voipProcessingRef.current ||
                remoteProcessingRef.current ||
                remoteAnalysisQueueRef.current.length > 0);

        if (analysisStillProcessing) {
            if (!voipFinalizeTimerRef.current) {
                voipFinalizeTimerRef.current = setTimeout(() => {
                    voipFinalizeTimerRef.current = null;
                    finalizeVoipSession({ skipWait: true, preserveError });
                }, 2000);
            }
            return;
        }

        const summary = computeAuthoritativeVoipSummary();
        const breakdownParts = [
            `${summary.aiWindows} AI`,
            `${summary.genuineWindows} genuine`,
            `${summary.uncertainWindows} uncertain`,
        ];
        const windowBreakdownText = `${breakdownParts.join(", ")} windows`;
        const duration = voipSessionStartRef.current
            ? (Date.now() - voipSessionStartRef.current) / 1000
            : 0;

        const latestCallShield = callShieldAnalysisRef.current;
        const latestThreatTimeline = threatTimelineRef.current;

        if (summary.hasVoiceData || latestCallShield) {
            setCallSummary({
                duration,
                verdict: summary.verdict,
                classification: summary.classification,
                voiceReason: summary.reason,
                confidence: summary.confidence,
                averageConfidence: summary.averageConfidence,
                totalWindows: summary.totalWindows,
                aiWindows: summary.aiWindows,
                genuineWindows: summary.genuineWindows,
                uncertainWindows: summary.uncertainWindows,
                rejectedWindows: summary.rejectedWindows,
                collectingWindows: summary.collectingWindows,
                lowConfidenceWindows: summary.lowConfidenceWindows,
                windowBreakdownText,
                averageAiProbability: summary.averageAiProbability,
                averageGenuineProbability: summary.averageGenuineProbability,
                peakAiProbability: summary.peakAiProbability,
                riskLevel: latestCallShield?.risk_level || "UNKNOWN",
                riskScore: Number(latestCallShield?.risk_score) || 0,
                threatCount: latestThreatTimeline.length,
                reasons: Array.isArray(latestCallShield?.reasons)
                    ? latestCallShield.reasons
                    : [],
                recommendation:
                    latestCallShield?.recommendation || "No recommendation available.",
            });
        }

        saveVoipSessionToHistory(summary);
        cleanup({ preserveError });
    };

    const endCall = () => {
        finalizeVoipSession();
    };

    const toggleMute = () => {
        if (!localStreamRef.current) {
            return;
        }
        const nextMuted = !isMuted;
        localStreamRef.current.getAudioTracks().forEach((track) => {
            track.enabled = !nextMuted;
        });
        setIsMuted(nextMuted);
    };

    const toggleIncomingMute = () => {
        if (!remoteAudioRef.current) {
            return;
        }
        const nextMuted = !remoteAudioRef.current.muted;
        remoteAudioRef.current.muted = nextMuted;
        incomingMutedRef.current = nextMuted;
        setIsIncomingMuted(nextMuted);
        syncDiagnosticsSnapshot();
    };

    const toggleCallShield = () => {
        if (!isConnected) {
            return;
        }
        if (!hasPrivacyConsentRef.current) {
            setError("Please accept the CallShield privacy notice before enabling CallShield.");
            return;
        }

        const nextEnabled = !callShieldEnabledRef.current;
        callShieldEnabledRef.current = nextEnabled;
        setIsCallShieldEnabled(nextEnabled);

        if (!nextEnabled) {
            setCallShieldStatus("disabled");
            return;
        }

        setShowCallShieldPanel(true);
        setCallShieldStatus("standby");

        const websocket = callShieldWebSocketRef.current;
        if (!websocket || websocket.readyState !== WebSocket.OPEN) {
            connectCallShield(callSessionRef.current);
        }
    };

    const toggleDetector = () => {
        if (!isConnected) {
            return;
        }
        const nextEnabled = !detectorEnabledRef.current;
        detectorEnabledRef.current = nextEnabled;
        setIsDetectorEnabled(nextEnabled);

        if (!nextEnabled) {
            remoteAnalysisQueueRef.current = [];
            pendingDetectFramesRef.current = [];
            setVoiceStatus("standby");
            setUiState("STANDBY");
        } else {
            sendVoipDetectReset("detector_resumed");
            setVoiceStatus("collecting");
            setUiState("COLLECTING SPEECH");
        }
    };

    // Dev-only debug helpers for automated Playwright failure drills
    useEffect(() => {
        if (!IS_DEV) {
            return undefined;
        }
        window.__svbVoipDebug = {
            killSttSocket: () => {
                const ws = callShieldWebSocketRef.current;
                if (ws && ws.readyState === WebSocket.OPEN) {
                    ws.send(JSON.stringify({ type: "debug-kill-stt" }));
                    return true;
                }
                return false;
            },
            simulateAiError: (mode) => {
                const ws = callShieldWebSocketRef.current;
                if (ws && ws.readyState === WebSocket.OPEN) {
                    ws.send(JSON.stringify({ type: "debug-simulate-ai-error", mode }));
                    return true;
                }
                return false;
            },
            getState: () => ({
                isConnected,
                isConnecting,
                connectionState,
                activeRoomId,
                diagnostics: diagRef.current,
                pcState: peerConnectionRef.current?.connectionState || "none",
                iceState: peerConnectionRef.current?.iceConnectionState || "none",
                signalingState: peerConnectionRef.current?.signalingState || "none",
                wsState: websocketRef.current?.readyState ?? -1,
                detectWsState: detectWebSocketRef.current?.readyState ?? -1,
                csWsState: callShieldWebSocketRef.current?.readyState ?? -1,
                acState: remoteAudioContextRef.current?.state || "closed",
                acSampleRate: remoteAudioContextRef.current?.sampleRate || 0,
                remoteTracks: remoteStreamRef.current?.getAudioTracks()?.length || 0,
                localTracks: localStreamRef.current?.getAudioTracks()?.length || 0,
                remoteAudioPaused: remoteAudioRef.current ? remoteAudioRef.current.paused : true,
                remoteAudioMuted: remoteAudioRef.current ? remoteAudioRef.current.muted : true,
                remoteAudioReadyState: remoteAudioRef.current ? remoteAudioRef.current.readyState : 0,
                transcriptFinal: callShieldTranscriptRef.current,
                analysis: callShieldAnalysisRef.current,
                uiState,
                audioQuality,
                voiceTelemetry,
                liveVerdict,
                collectingInfo,
                micProcessingNotice,
                voipSessionResults: voipSessionResultsRef.current,
            }),
        };
        return () => {
            delete window.__svbVoipDebug;
        };
    }, [isConnected, isConnecting, connectionState, activeRoomId, uiState, audioQuality, voiceTelemetry, liveVerdict, collectingInfo, micProcessingNotice]);

    useEffect(() => {
        const handleBeforeUnload = () => {
            cleanup({ useBeacon: true });
        };
        window.addEventListener("beforeunload", handleBeforeUnload);
        return () => {
            window.removeEventListener("beforeunload", handleBeforeUnload);
            cleanup({ useBeacon: true });
        };
    }, []);

    const formatCallDuration = (seconds) => {
        const totalSeconds = Math.max(0, Math.round(seconds || 0));
        const minutes = Math.floor(totalSeconds / 60);
        const remainingSeconds = totalSeconds % 60;
        return `${String(minutes).padStart(2, "0")}:${String(remainingSeconds).padStart(2, "0")}`;
    };

    const inCallOrWaiting = isConnected || isConnecting;

    return (
        <div className="voip-detector">
            <div className="voip-card">
                {/* HEADER */}
                <div className="voip-header">
                    <div>
                        <span className="small-label">SECURE VOICE CHANNEL</span>
                        <h1 className="voip-page-title">VoIP Voice Analysis</h1>
                        <p>
                            Establish a peer-to-peer voice call where both participants analyze
                            incoming speech for synthetic voice patterns and real-time scam risk.
                        </p>
                    </div>

                    <div className="voip-header-right">
                        {callRole === "caller" && (
                            <div className="voip-role caller-role">HOST</div>
                        )}

                        {callRole === "participant" && (
                            <div className="voip-role monitor-role">PARTICIPANT</div>
                        )}

                        {isConnected && (
                            <div className="voip-role" data-testid="call-duration">
                                {formatCallDuration(callDurationSeconds)}
                            </div>
                        )}

                        <div className="voip-status">
                            <span
                                className={`status-dot ${isConnected ? "connected" : ""}`}
                            />
                            {isConnected
                                ? "CONNECTED"
                                : isConnecting
                                    ? "CONNECTING"
                                    : "OFFLINE"}
                        </div>
                    </div>
                </div>

                {/* PRIVACY & CONSENT NOTICE (shown before audio or transcripts leave the machine) */}
                {!inCallOrWaiting && (
                    <div className="voip-consent-box" data-testid="privacy-consent-notice">
                        <div className="voip-consent-header">
                            <Lock size={15} />
                            <strong>CallShield Privacy & Cloud Processing Notice</strong>
                        </div>
                        <p>
                            Voice authenticity detection (DF-Arena 1B) runs locally on this server.
                            When CallShield is enabled, live incoming audio is sent to Deepgram for
                            transcription (local Vosk fallback) and transcripts are sent to
                            Groq/Gemini for scam-risk analysis (local rules fallback).
                        </p>
                        <label className="voip-consent-checkbox">
                            <input
                                type="checkbox"
                                data-testid="privacy-consent-checkbox"
                                checked={hasPrivacyConsent}
                                onChange={(event) => {
                                    const checked = event.target.checked;
                                    setHasPrivacyConsent(checked);
                                    hasPrivacyConsentRef.current = checked;
                                }}
                            />
                            <span>
                                I consent to streaming incoming call audio and transcripts to
                                CallShield providers for real-time scam detection.
                            </span>
                        </label>
                    </div>
                )}

                {/* CALL AREA */}
                <div className="voip-call-area">
                    <div className="connection-icon">
                        <Wifi size={32} />
                    </div>

                    <div className="connection-title">
                        {connectionState === "waiting"
                            ? "Waiting for participant..."
                            : isConnected
                                ? "Voice channel active — monitoring incoming audio"
                                : isConnecting
                                    ? "Establishing WebRTC connection..."
                                    : "Ready to connect"}
                    </div>

                    <div className="connection-description">
                        {connectionState === "waiting"
                            ? "Share the room invite below with the second participant."
                            : isConnected
                                ? isDetectorEnabled
                                    ? "Two-way audio connected. Incoming speech is being monitored by DF-Arena 1B and CallShield."
                                    : "Two-way audio connected. DF-Arena voice detection is currently paused."
                                : isConnecting
                                    ? "Negotiating peer-to-peer audio..."
                                    : "Create a new secure call room or join an existing invite code."}
                    </div>

                    {/* ACTIVE INVITE BANNER WHEN WAITING OR CONNECTED */}
                    {inCallOrWaiting && activeRoomId && (
                        <div className="voip-invite-bar">
                            <span>
                                ROOM CODE:{" "}
                                <strong data-testid="active-room-code">{activeRoomId}</strong>
                            </span>
                            <button
                                type="button"
                                className="voip-copy-invite-btn"
                                data-testid="copy-invite-btn"
                                onClick={handleCopyInvite}
                            >
                                {copiedInvite ? <Check size={14} /> : <Copy size={14} />}
                                {copiedInvite ? "COPIED INVITE" : "COPY INVITE"}
                            </button>
                        </div>
                    )}

                    {/* LOBBY CONTROLS OR IN-CALL CONTROLS */}
                    <div className="call-controls">
                        {!inCallOrWaiting ? (
                            <div className="voip-lobby-actions">
                                <button
                                    type="button"
                                    className="call-button"
                                    data-testid="create-call-btn"
                                    onClick={handleCreateCall}
                                >
                                    <Phone size={18} />
                                    CREATE CALL
                                </button>

                                <div className="voip-join-group">
                                    <input
                                        type="text"
                                        className="voip-room-input"
                                        data-testid="join-room-input"
                                        aria-label="Room code or invite link"
                                        placeholder="Enter room code or invite link"
                                        value={roomInput}
                                        onChange={(e) => {
                                            setRoomInput(e.target.value);
                                            setError(null);
                                            setErrorDetails(null);
                                        }}
                                    />
                                    <button
                                        type="button"
                                        className="voip-join-btn"
                                        data-testid="join-call-btn"
                                        onClick={handleJoinCall}
                                    >
                                        JOIN CALL
                                    </button>
                                </div>
                            </div>
                        ) : !isConnected ? (
                            <button
                                type="button"
                                className="end-call-button"
                                data-testid="cancel-call-btn"
                                onClick={endCall}
                            >
                                <PhoneOff size={18} />
                                CANCEL / LEAVE
                            </button>
                        ) : (
                            <>
                                {/* Mute local microphone */}
                                <button
                                    type="button"
                                    className={`control-button ${isMuted ? "muted" : ""}`}
                                    data-testid="toggle-mic-btn"
                                    onClick={toggleMute}
                                    title={isMuted ? "Unmute microphone" : "Mute microphone"}
                                    aria-label={isMuted ? "Unmute microphone" : "Mute microphone"}
                                >
                                    {isMuted ? <MicOff size={20} /> : <Mic size={20} />}
                                </button>

                                {/* Mute incoming playback */}
                                <button
                                    type="button"
                                    className={`control-button ${isIncomingMuted ? "muted" : ""}`}
                                    data-testid="toggle-incoming-mute-btn"
                                    onClick={toggleIncomingMute}
                                    title={
                                        isIncomingMuted
                                            ? "Unmute incoming voice"
                                            : "Mute incoming voice"
                                    }
                                    aria-label={
                                        isIncomingMuted
                                            ? "Unmute incoming voice"
                                            : "Mute incoming voice"
                                    }
                                >
                                    {isIncomingMuted ? (
                                        <VolumeX size={20} />
                                    ) : (
                                        <Volume2 size={20} />
                                    )}
                                </button>

                                {/* Toggle DF-Arena voice detector */}
                                <button
                                    type="button"
                                    className={`control-button ${!isDetectorEnabled ? "muted" : ""}`}
                                    data-testid="toggle-detector-btn"
                                    onClick={toggleDetector}
                                    title={
                                        isDetectorEnabled
                                            ? "Disable SecureVoiceBank detector"
                                            : "Enable SecureVoiceBank detector"
                                    }
                                    aria-label={
                                        isDetectorEnabled
                                            ? "Disable SecureVoiceBank detector"
                                            : "Enable SecureVoiceBank detector"
                                    }
                                >
                                    {isDetectorEnabled ? (
                                        <ShieldCheck size={20} />
                                    ) : (
                                        <ShieldOff size={20} />
                                    )}
                                </button>

                                {/* Toggle CallShield */}
                                <button
                                    type="button"
                                    className={`control-button ${!isCallShieldEnabled ? "muted" : ""}`}
                                    data-testid="toggle-callshield-btn"
                                    onClick={toggleCallShield}
                                    title={
                                        isCallShieldEnabled
                                            ? "Disable CallShield"
                                            : "Enable CallShield"
                                    }
                                    aria-label={
                                        isCallShieldEnabled
                                            ? "Disable CallShield"
                                            : "Enable CallShield"
                                    }
                                >
                                    {isCallShieldEnabled ? (
                                        <ShieldAlert size={20} />
                                    ) : (
                                        <ShieldOff size={20} />
                                    )}
                                </button>

                                {/* End call */}
                                <button
                                    type="button"
                                    className="end-call-button"
                                    data-testid="end-call-btn"
                                    onClick={endCall}
                                >
                                    <PhoneOff size={20} />
                                    END CALL
                                </button>
                            </>
                        )}
                    </div>

                    {connectionState !== "offline" && (
                        <div
                            style={{
                                marginTop: "18px",
                                fontSize: "10px",
                                color: "#60758d",
                                letterSpacing: "1px",
                            }}
                        >
                            WEBRTC: {connectionState.toUpperCase()}
                        </div>
                    )}

                    {micProcessingNotice && (
                        <div
                            className="analysis-notice"
                            role="status"
                            data-testid="mic-processing-notice"
                        >
                            {micProcessingNotice}
                        </div>
                    )}

                    {error && (
                        <div className="voip-error" role="alert" data-testid="voip-error">
                            <div>{error}</div>
                            {errorDetails && (
                                <details className="error-technical-details" data-testid="voip-error-details">
                                    <summary>Technical details</summary>
                                    <code>{errorDetails}</code>
                                </details>
                            )}
                        </div>
                    )}

                    <div className="voip-opus-note">
                        Note: Incoming VoIP audio is Opus-encoded by the remote browser; codec processing cannot be disabled from the receiver.
                    </div>
                </div>

                {voiceStatus === "unavailable" && (
                    <div className="voip-detection-result voip-result-ai" data-testid="voip-model-unavailable">
                        <div className="voip-result-header">
                            <div className="voip-result-label">SecureVoiceBank DETECTION</div>
                        </div>
                        <div className="voip-result-title" data-testid="voip-ui-state">
                            MODEL UNAVAILABLE
                        </div>
                        <div className="voip-result-subtitle">
                            DF-Arena 1B inference is unavailable; incoming voice cannot be verified as genuine.
                        </div>
                    </div>
                )}

                {voiceStatus === "low_quality" && (
                    <div className="voip-detection-result voip-result-uncertain" data-testid="voip-low-quality-status">
                        <div className="voip-result-header">
                            <div className="voip-result-label">SecureVoiceBank DETECTION</div>
                        </div>
                        <div className="voip-result-title" data-testid="voip-ui-state">
                            LOW AUDIO QUALITY
                        </div>
                        <div className="voip-result-subtitle">
                            Scoring paused for degraded audio ({voiceTelemetry.rejectedReason || "noise / clipping / WebRTC packet loss"}).
                            {audioQuality && ` RMS ${audioQuality.rms_dbfs} dBFS · SNR ${audioQuality.estimated_snr_db} dB · PLC ${diagnostics.webrtcConcealedRatioPct}%`}
                        </div>
                    </div>
                )}

                {voiceStatus === "analyzing" && !detectionResult && (
                    <div className="voip-analysis-status">ANALYZING RECEIVED VOICE...</div>
                )}

                {voiceStatus === "collecting" && !detectionResult && (
                    <div className="voip-analysis-collecting" data-testid="voip-collecting-status">
                        COLLECTING SPEECH... {(collectingInfo?.collected || 0).toFixed(1)} / 4.0 s
                    </div>
                )}

                {voiceStatus === "speech" && !detectionResult && (
                    <div className="voip-analysis-receiving">● RECEIVING VOICE...</div>
                )}

                {voiceStatus === "silence" && !detectionResult && (
                    <div className="voip-analysis-silence" data-testid="voip-no-speech-status">
                        NO SPEECH DETECTED
                    </div>
                )}

                {detectionResult && voiceStatus !== "unavailable" && voiceStatus !== "low_quality" && (() => {
                    const shownVerdict = liveVerdict?.verdict || detectionResult.verdict;
                    const shownAi = Number(
                        voiceTelemetry.smoothedScore ??
                            liveVerdict?.smoothed_ai_probability ??
                            detectionResult.ai_probability ??
                            0
                    );
                    const shownWinAi = Number(
                        voiceTelemetry.windowScore ??
                            detectionResult.window_ai_probability ??
                            shownAi
                    );
                    const shownConfidence = Number(
                        liveVerdict?.confidence ??
                            detectionResult.confidence ??
                            (shownVerdict === "AI" ? shownAi : 100 - shownAi)
                    );
                    const resultClass =
                        shownVerdict === "AI"
                            ? "voip-result-ai"
                            : shownVerdict === "UNCERTAIN"
                                ? "voip-result-uncertain"
                                : "voip-result-genuine";
                    const titleText =
                        shownVerdict === "AI"
                            ? "AI / SYNTHETIC VOICE DETECTED"
                            : shownVerdict === "UNCERTAIN"
                                ? "UNCERTAIN"
                                : "GENUINE VOICE";
                    return (
                        <div
                            className={`voip-detection-result ${resultClass}`}
                            data-testid="voip-detection-result"
                        >
                            <div className="voip-result-header">
                                <div className="voip-result-label">
                                    SecureVoiceBank ACOUSTIC AUTHENTICITY
                                    {voiceTelemetry.modelStatus === "DEGRADED" ? " (DEGRADED CPU)" : ""}
                                </div>

                                <button
                                    type="button"
                                    className="voip-result-close"
                                    onClick={() => {
                                        setDetectionResult(null);
                                        setLiveVerdict(null);
                                        setVoiceStatus("standby");
                                        setUiState("STANDBY");
                                        setAnalysisCount(0);
                                    }}
                                    aria-label="Close voice detection analysis"
                                >
                                    ×
                                </button>
                            </div>

                            <div className="voip-result-title" data-testid="voip-ui-state">
                                {titleText}
                            </div>

                            {isConfidenceVisible() && (
                                <>
                                    <div className="voip-result-score">
                                        {shownVerdict === "UNCERTAIN"
                                            ? `${shownAi.toFixed(1)}% AI`
                                            : `${shownConfidence.toFixed(1)}%`}
                                    </div>

                                    <div className="voip-result-subtitle" data-testid="voip-window-count">
                                        Window: {shownWinAi.toFixed(1)}% · Smoothed: {shownAi.toFixed(1)}%
                                        {voiceTelemetry.calibrationVerified && voiceTelemetry.calibratedProbability != null
                                            ? ` · Calibrated P(AI): ${voiceTelemetry.calibratedProbability.toFixed(1)}%`
                                            : ""}
                                        {` · Valid windows: ${analysisCount} (N_eff ${voiceTelemetry.effectiveIndependentWindows.toFixed(1)})`}
                                    </div>

                                    <div className="voip-result-subtitle" style={{ marginTop: "4px", opacity: 0.85 }}>
                                        Speech: {voiceTelemetry.speechDurationS.toFixed(1)} s
                                        {voiceTelemetry.latencyMs != null ? ` · Latency: ${voiceTelemetry.latencyMs.toFixed(0)} ms` : ""}
                                        {audioQuality
                                            ? ` · Quality: ${audioQuality.status} (${audioQuality.rms_dbfs} dBFS, SNR ${audioQuality.estimated_snr_db} dB, VAD ${Math.round((audioQuality.speech_ratio || 0) * 100)}%)`
                                            : ""}
                                    </div>
                                </>
                            )}

                            {voiceStatus === "pause" && (
                                <div className="voip-pause-banner">
                                    Listening for remote speech...
                                </div>
                            )}
                        </div>
                    );
                })()}

                {/* REAL-TIME THREAT ALERT */}
                {showThreatAlert &&
                    callShieldAnalysis &&
                    ["HIGH", "CRITICAL"].includes(
                        String(callShieldAnalysis.risk_level || "").toUpperCase()
                    ) && (
                        <div
                            className={`threat-alert ${String(
                                callShieldAnalysis.risk_level
                            ).toLowerCase()}`}
                            data-testid="threat-alert"
                        >
                            <div className="threat-alert-header">
                                <div className="threat-alert-icon">⚠</div>
                                <div>
                                    <div className="threat-alert-label">
                                        SecureVoiceBank THREAT DETECTED
                                    </div>
                                    <div className="threat-alert-title">
                                        {String(callShieldAnalysis.risk_level).toUpperCase()} SOCIAL
                                        ENGINEERING RISK
                                    </div>
                                </div>
                                <button
                                    type="button"
                                    className="threat-alert-close"
                                    onClick={() => setShowThreatAlert(false)}
                                    aria-label="Dismiss threat alert"
                                >
                                    ×
                                </button>
                            </div>

                            <div className="threat-alert-content">
                                {Array.isArray(callShieldAnalysis.reasons) &&
                                    callShieldAnalysis.reasons.length > 0 && (
                                        <ul>
                                            {callShieldAnalysis.reasons
                                                .slice(0, 3)
                                                .map((reason, index) => (
                                                    <li key={index}>{reason}</li>
                                                ))}
                                        </ul>
                                    )}
                            </div>

                            <div className="threat-alert-actions">
                                <button
                                    type="button"
                                    className="threat-alert-dismiss"
                                    onClick={() => setShowThreatAlert(false)}
                                >
                                    DISMISS
                                </button>
                                <button
                                    type="button"
                                    className="threat-alert-end"
                                    onClick={endCall}
                                >
                                    <PhoneOff size={16} />
                                    END CALL
                                </button>
                            </div>
                        </div>
                    )}

                {/* CALLSHIELD ANALYSIS */}
                {showCallShieldPanel && (
                    <div className="callshield-panel" data-testid="callshield-panel">
                        <div className="callshield-header">
                            <div>
                                <div className="callshield-label">CALLSHIELD</div>
                                <div className="callshield-title">
                                    Conversation Threat Analysis
                                </div>
                            </div>

                            <div className="callshield-header-right">
                                <div className={`callshield-status ${callShieldStatus}`}>
                                    {callShieldStatus === "disabled"
                                        ? "OFF"
                                        : callShieldStatus === "analyzed"
                                            ? "ANALYZED"
                                            : callShieldStatus === "degraded"
                                                ? "VOSK FALLBACK"
                                                : callShieldStatus === "reconnecting"
                                                    ? "RECONNECTING"
                                                    : callShieldStatus === "connected"
                                                        ? "MONITORING"
                                                        : "STANDBY"}
                                </div>

                                <button
                                    type="button"
                                    className="callshield-close"
                                    onClick={() => {
                                        setCallShieldTranscript("");
                                        setCallShieldInterim("");
                                        setCallShieldAnalysis(null);
                                        setCallShieldStatus("standby");
                                        setShowCallShieldPanel(false);
                                    }}
                                    aria-label="Close CallShield analysis"
                                >
                                    ×
                                </button>
                            </div>
                        </div>

                        {sttDegradedNotice && (
                            <div className="callshield-notice-banner" data-testid="stt-degraded-notice">
                                <AlertTriangle size={14} />
                                <span>{sttDegradedNotice}</span>
                            </div>
                        )}

                        {providerWarning && (
                            <div className="callshield-warning-banner" data-testid="provider-warning">
                                <AlertTriangle size={14} />
                                <span>{providerWarning}</span>
                            </div>
                        )}

                        {(callShieldTranscript || callShieldInterim) && (
                            <div className="callshield-transcript" data-testid="callshield-transcript">
                                <div className="callshield-section-label">LIVE TRANSCRIPT</div>
                                <div className="callshield-transcript-text">
                                    {callShieldTranscript && (
                                        <span data-testid="transcript-final">
                                            {callShieldTranscript}
                                        </span>
                                    )}
                                    {callShieldInterim && (
                                        <span
                                            className="callshield-interim-text"
                                            data-testid="transcript-interim"
                                        >
                                            {callShieldTranscript ? " " : ""}
                                            {callShieldInterim}
                                        </span>
                                    )}
                                </div>
                            </div>
                        )}

                        {callShieldAnalysis && (
                            <div
                                className={`callshield-risk ${String(
                                    callShieldAnalysis.risk_level || "LOW"
                                ).toLowerCase()}`}
                                data-testid="callshield-risk"
                            >
                                <div className="callshield-risk-top">
                                    <div>
                                        <div className="callshield-section-label">
                                            SOCIAL ENGINEERING RISK
                                        </div>
                                        <div
                                            className="callshield-risk-level"
                                            data-testid="callshield-risk-level"
                                        >
                                            {callShieldAnalysis.risk_level || "UNKNOWN"}
                                        </div>
                                    </div>
                                    <div
                                        className="callshield-risk-score"
                                        data-testid="callshield-risk-score"
                                    >
                                        {Number(callShieldAnalysis.risk_score || 0)}
                                    </div>
                                </div>

                                {Array.isArray(callShieldAnalysis.reasons) &&
                                    callShieldAnalysis.reasons.length > 0 && (
                                        <div className="callshield-reasons">
                                            <div className="callshield-section-label">
                                                DETECTED INDICATORS
                                            </div>
                                            <ul>
                                                {callShieldAnalysis.reasons.map((reason, index) => (
                                                    <li key={index}>{reason}</li>
                                                ))}
                                            </ul>
                                        </div>
                                    )}

                                {callShieldAnalysis.recommendation && (
                                    <div className="callshield-recommendation">
                                        <div className="callshield-section-label">
                                            RECOMMENDATION
                                        </div>
                                        <div>{callShieldAnalysis.recommendation}</div>
                                    </div>
                                )}
                            </div>
                        )}

                        {threatTimeline.length > 0 && (
                            <div className="callshield-timeline">
                                <div className="callshield-section-label">THREAT TIMELINE</div>
                                <div className="callshield-timeline-list">
                                    {threatTimeline.map((event) => (
                                        <div
                                            className={`callshield-timeline-item ${event.riskLevel.toLowerCase()}`}
                                            key={event.id}
                                        >
                                            <div className="callshield-timeline-marker" />
                                            <div className="callshield-timeline-content">
                                                <div className="callshield-timeline-top">
                                                    <span className="callshield-timeline-time">
                                                        {event.time}
                                                    </span>
                                                    <span className="callshield-timeline-risk">
                                                        {event.riskLevel}
                                                    </span>
                                                    <span className="callshield-timeline-score">
                                                        {event.riskScore}
                                                    </span>
                                                </div>
                                                {event.reasons.length > 0 && (
                                                    <div className="callshield-timeline-reason">
                                                        {event.reasons[0]}
                                                    </div>
                                                )}
                                            </div>
                                        </div>
                                    ))}
                                </div>
                            </div>
                        )}

                        {!callShieldTranscript &&
                            !callShieldInterim &&
                            !callShieldAnalysis &&
                            callShieldStatus !== "error" && (
                                <div className="callshield-empty">
                                    Listening for conversation content...
                                </div>
                            )}
                    </div>
                )}

                {/* POST-CALL SECURITY SUMMARY */}
                {callSummary && (
                    <div className="call-summary-panel" data-testid="call-summary-panel">
                        <div className="call-summary-header">
                            <div>
                                <div className="call-summary-label">SecureVoiceBank REPORT</div>
                                <div className="call-summary-title">Call Security Summary</div>
                            </div>
                            <div className="call-summary-ended">CALL ENDED</div>
                        </div>

                        <div className="call-summary-grid">
                            <div className="call-summary-stat">
                                <span>DURATION</span>
                                <strong>{formatCallDuration(callSummary.duration)}</strong>
                            </div>
                            <div className="call-summary-stat">
                                <span>VOICE WINDOWS</span>
                                <strong>{callSummary.totalWindows}</strong>
                            </div>
                            <div className="call-summary-stat">
                                <span>AI VOICE WINDOWS</span>
                                <strong>{callSummary.aiWindows}</strong>
                            </div>
                            <div className="call-summary-stat">
                                <span>GENUINE WINDOWS</span>
                                <strong>{callSummary.genuineWindows}</strong>
                            </div>
                            <div className="call-summary-stat">
                                <span>UNCERTAIN WINDOWS</span>
                                <strong>{callSummary.uncertainWindows || 0}</strong>
                            </div>
                        </div>

                        {callSummary.windowBreakdownText && (
                            <div
                                className="call-summary-breakdown"
                                data-testid="call-summary-breakdown"
                            >
                                Window breakdown: <strong>{callSummary.windowBreakdownText}</strong>
                                {(callSummary.collectingWindows > 0 || callSummary.lowConfidenceWindows > 0) && (
                                    <span>
                                        {" "}({callSummary.collectingWindows || 0} collecting, {callSummary.lowConfidenceWindows || 0} low-confidence excluded)
                                    </span>
                                )}
                            </div>
                        )}

                        <div className="call-summary-section">
                            <div className="callshield-section-label">VOICE AUTHENTICITY</div>
                            {callSummary.totalWindows > 0 && (
                                <div
                                    className={`call-summary-verdict ${(callSummary.verdict || "UNCERTAIN").toLowerCase()}`}
                                    data-testid="call-summary-verdict"
                                >
                                    FINAL VERDICT: {callSummary.classification || callSummary.verdict || "UNCERTAIN"}
                                </div>
                            )}
                            <div className="call-summary-authenticity">
                                <div>
                                    <strong>
                                        {callSummary.averageGenuineProbability.toFixed(1)}%
                                    </strong>
                                    <span>Average genuine probability</span>
                                </div>
                                <div>
                                    <strong>
                                        {callSummary.averageAiProbability.toFixed(1)}%
                                    </strong>
                                    <span>Average AI probability</span>
                                </div>
                                <div>
                                    <strong>
                                        {(callSummary.averageConfidence ?? callSummary.confidence ?? 0).toFixed(1)}%
                                    </strong>
                                    <span>Average confidence</span>
                                </div>
                                <div>
                                    <strong>{callSummary.peakAiProbability.toFixed(1)}%</strong>
                                    <span>Peak AI probability (info only)</span>
                                </div>
                            </div>
                        </div>

                        <div
                            className={`call-summary-risk ${String(
                                callSummary.riskLevel
                            ).toLowerCase()}`}
                        >
                            <div className="call-summary-risk-header">
                                <div>
                                    <div className="callshield-section-label">
                                        CONVERSATION RISK
                                    </div>
                                    <div className="call-summary-risk-level">
                                        {callSummary.riskLevel}
                                    </div>
                                </div>
                                <div className="call-summary-risk-score">
                                    {callSummary.riskScore}
                                </div>
                            </div>
                        </div>

                        {callSummary.reasons.length > 0 && (
                            <div className="call-summary-section">
                                <div className="callshield-section-label">KEY THREATS DETECTED</div>
                                <ul className="call-summary-reasons">
                                    {callSummary.reasons.slice(0, 5).map((reason, index) => (
                                        <li key={index}>{reason}</li>
                                    ))}
                                </ul>
                            </div>
                        )}

                        <div className="call-summary-recommendation">
                            <div className="callshield-section-label">RECOMMENDATION</div>
                            <div>{callSummary.recommendation}</div>
                        </div>
                    </div>
                )}

                {/* COLLAPSIBLE DIAGNOSTICS PANEL (WEBRTC getStats + AUDIO + DF-ARENA + CALLSHIELD) */}
                <details className="voip-diagnostics" data-testid="voip-diagnostics" open={IS_DEV}>
                    <summary>
                        <Activity size={14} />
                        <span>DIAGNOSTICS (WEBRTC getStats / AUDIO / DF-ARENA / CALLSHIELD)</span>
                    </summary>
                    <div className="voip-diag-grid">
                        <div>
                            <span>ICE / Signaling</span>
                            <strong data-testid="diag-ice-state">
                                {diagnostics.iceState} / {diagnostics.signalingState}
                            </strong>
                        </div>
                        <div>
                            <span>WebRTC Codec / Bitrate</span>
                            <strong data-testid="diag-webrtc-codec">
                                {diagnostics.webrtcCodec}
                                {diagnostics.webrtcBitrateKbps != null
                                    ? ` @ ${diagnostics.webrtcBitrateKbps} kbps`
                                    : ""}
                            </strong>
                        </div>
                        <div>
                            <span>Jitter / Packets Lost</span>
                            <strong data-testid="diag-webrtc-loss">
                                {diagnostics.webrtcJitterMs != null ? `${diagnostics.webrtcJitterMs} ms` : "—"} /{" "}
                                {diagnostics.webrtcPacketsLost} lost
                            </strong>
                        </div>
                        <div>
                            <span>PLC Concealed / Level</span>
                            <strong data-testid="diag-webrtc-plc">
                                {diagnostics.webrtcConcealedSamples} ({diagnostics.webrtcConcealedRatioPct}%)
                                {diagnostics.webrtcAudioLevel != null ? ` · lvl ${diagnostics.webrtcAudioLevel}` : ""}
                            </strong>
                        </div>
                        <div>
                            <span>Remote Tracks / Playing</span>
                            <strong data-testid="diag-remote-tracks">
                                {diagnostics.remoteTrackCount} ({diagnostics.remoteAudioPlaying ? "playing" : "paused"})
                            </strong>
                        </div>
                        <div>
                            <span>AudioContext</span>
                            <strong data-testid="diag-audiocontext-state">
                                {diagnostics.audioContextState} @ {diagnostics.audioContextSampleRate} Hz
                            </strong>
                        </div>
                        <div>
                            <span>Detect WS (/ws/detect)</span>
                            <strong data-testid="diag-detect-ws">
                                {diagnostics.detectWsState} · {diagnostics.modelStatus} ({diagnostics.modelDevice})
                            </strong>
                        </div>
                        <div>
                            <span>Worklet Non-Silent</span>
                            <strong data-testid="diag-nonsilent-frames">
                                {diagnostics.nonSilentFrames} (RMS {diagnostics.lastWorkletRms})
                            </strong>
                        </div>
                        <div>
                            <span>DF-Arena Frames</span>
                            <strong data-testid="diag-windows">
                                prod:{diagnostics.windowsProduced} sent:{diagnostics.windowsSent}{" "}
                                ans:{diagnostics.windowsAnswered} skip:{diagnostics.windowsSkipped} gaps:{diagnostics.gapCount}
                            </strong>
                        </div>
                        <div>
                            <span>STT Engine</span>
                            <strong data-testid="diag-stt-engine">
                                {diagnostics.sttEngine} ({diagnostics.sttStatus}, rc:{diagnostics.sttReconnects})
                            </strong>
                        </div>
                        <div>
                            <span>Last Transcript</span>
                            <strong data-testid="diag-last-transcript">
                                {diagnostics.lastTranscriptTime}
                            </strong>
                        </div>
                        <div>
                            <span>AI Provider / Latency</span>
                            <strong data-testid="diag-ai-provider">
                                {diagnostics.aiProvider}
                                {diagnostics.lastProviderLatencyMs !== null
                                    ? ` (${diagnostics.lastProviderLatencyMs} ms)`
                                    : ""}
                            </strong>
                        </div>
                        <div>
                            <span>Last Provider Error</span>
                            <strong data-testid="diag-ai-error">
                                {diagnostics.lastProviderError}
                            </strong>
                        </div>
                        <div>
                            <span>Browser Audio Proc</span>
                            <strong data-testid="diag-browser-audio-proc">
                                {diagnostics.browserAudioProcessing ? "ON (fallback)" : "OFF"}
                            </strong>
                        </div>
                        <div>
                            <span>Live Window Mode</span>
                            <strong data-testid="diag-live-window-mode">
                                {diagnostics.liveWindowMode}
                            </strong>
                        </div>
                    </div>
                </details>

                {/* REMOTE AUDIO ELEMENT */}
                <audio
                    ref={remoteAudioRef}
                    data-testid="remote-audio-element"
                    autoPlay
                    playsInline
                    style={{ display: "none" }}
                />

                {/* INFO */}
                <div className="voip-info-grid">
                    <div className="voip-info">
                        <span>PROTOCOL</span>
                        <strong>WebRTC</strong>
                    </div>
                    <div className="voip-info">
                        <span>CHANNEL</span>
                        <strong>Peer-to-Peer</strong>
                    </div>
                    <div className="voip-info">
                        <span>DETECTOR</span>
                        <strong>DF-Arena 1B</strong>
                    </div>
                    <div className="voip-info">
                        <span>STATUS</span>
                        <strong>{isConnected ? "ACTIVE" : "READY"}</strong>
                    </div>
                </div>
            </div>
        </div>
    );
}

export default VoIPDetector;
