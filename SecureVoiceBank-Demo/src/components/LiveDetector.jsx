import { useEffect, useRef, useState } from "react";
import {
    saveHistory,
    isHistoryAutoSaveEnabled,
    isConfidenceVisible,
} from "../utils/history";
import { getApiUrl } from "../utils/api";
import {
    requestMicrophoneStream,
    formatMicrophoneError,
    getMicrophoneProcessingInfo,
} from "../utils/microphone";
import { float32ToFloatWavBlob } from "../utils/audioEncode";
import pcmWorkletUrl from "../pcm-recorder-worklet.js?url";
import {
    Mic,
    MicOff,
    Activity,
    ShieldCheck,
    ShieldAlert,
    LoaderCircle,
} from "lucide-react";

function LiveDetector({ embedded = false } = {}) {
    const [isRecording, setIsRecording] = useState(false);
    const [isAnalyzing, setIsAnalyzing] = useState(false);
    const [error, setError] = useState(null);
    const [errorDetails, setErrorDetails] = useState(null);
    const [micProcessingNotice, setMicProcessingNotice] = useState(null);
    const [audioLevel, setAudioLevel] = useState(0);
    const [detectionResult, setDetectionResult] = useState(null);
    const [liveVerdict, setLiveVerdict] = useState(null);
    const [collectingInfo, setCollectingInfo] = useState(null);
    const [detectionHistory, setDetectionHistory] = useState([]);
    const [voiceStatus, setVoiceStatus] = useState("standby");

    const streamRef = useRef(null);

    const mediaSourceRef = useRef(null);
    const pcmWorkletRef = useRef(null);
    const silentGainRef = useRef(null);

    const audioContextRef = useRef(null);
    const analyserRef = useRef(null);
    const animationRef = useRef(null);

    const timelineRef = useRef(null);

    const sessionStartRef = useRef(null);
    const liveSessionIdRef = useRef(null);
    const sessionGenRef = useRef(0);
    const startingRef = useRef(false);
    const hasScoredWindowRef = useRef(false);
    const abortControllerRef = useRef(null);
    const windowCounterRef = useRef(0);
    const collectingCountRef = useRef(0);
    const lowConfidenceCountRef = useRef(0);

    const sessionResultsRef = useRef([]);
    const latestSummaryRef = useRef(null);
    const sessionSavedRef = useRef(false);
    const sessionFinalizeTimerRef = useRef(null);
    const finalizingSessionRef = useRef(false);

    // Prevent starting another recording after Stop
    const recordingActiveRef = useRef(false);

    // --------------------------------------------------
    // Analysis queue (bounded, session-scoped)
    // --------------------------------------------------

    const analysisQueueRef = useRef([]);
    const processingQueueRef = useRef(false);

    // --------------------------------------------------
    // Start microphone
    // --------------------------------------------------

    const generateLiveSessionId = () => {
        if (typeof crypto !== "undefined" && crypto.randomUUID) {
            return `live-${crypto.randomUUID()}`;
        }
        return `live-${Date.now()}-${Math.floor(Math.random() * 1e9)}`;
    };

    const flushServerLiveSession = (useBeacon = false) => {
        const sid = liveSessionIdRef.current;
        if (!sid) {
            return;
        }
        liveSessionIdRef.current = null;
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

    const startRecording = async () => {
        if (startingRef.current || recordingActiveRef.current) {
            return;
        }
        startingRef.current = true;
        const myGen = sessionGenRef.current + 1;
        sessionGenRef.current = myGen;

        try {
            // Clear any leftover queue / previous session before starting fresh
            analysisQueueRef.current = [];
            if (abortControllerRef.current) {
                abortControllerRef.current.abort();
                abortControllerRef.current = null;
            }
            flushServerLiveSession(false);

            setError(null);
            setErrorDetails(null);
            setMicProcessingNotice(null);
            setDetectionResult(null);
            setLiveVerdict(null);
            setCollectingInfo(null);
            setDetectionHistory([]);
            setVoiceStatus("standby");

            sessionStartRef.current = Date.now();
            const newSessionId = generateLiveSessionId();
            liveSessionIdRef.current = newSessionId;
            hasScoredWindowRef.current = false;
            windowCounterRef.current = 0;
            collectingCountRef.current = 0;
            lowConfidenceCountRef.current = 0;

            sessionResultsRef.current = [];
            latestSummaryRef.current = null;
            sessionSavedRef.current = false;
            finalizingSessionRef.current = false;

            if (sessionFinalizeTimerRef.current) {
                clearTimeout(sessionFinalizeTimerRef.current);
                sessionFinalizeTimerRef.current = null;
            }

            const stream = await requestMicrophoneStream();

            // Guard against unmount or stop racing while getUserMedia prompt was open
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

            // ------------------------------------------------
            // Single shared AudioContext + MediaStreamSource feeding BOTH
            // activity analyser and lossless Float32 AudioWorklet capture
            // ------------------------------------------------

            const audioContext = new AudioContext();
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

            const source = audioContext.createMediaStreamSource(stream);
            mediaSourceRef.current = source;

            const analyser = audioContext.createAnalyser();
            analyser.fftSize = 256;
            analyser.smoothingTimeConstant = 0.8;
            source.connect(analyser);
            analyserRef.current = analyser;

            // Start raw continuous Float32 PCM capture through AudioWorklet
            await startPCMRecording(source, myGen, newSessionId);

            if (myGen !== sessionGenRef.current) {
                return;
            }

            updateAudioLevel();

            setIsRecording(true);

            console.log(
                "Live microphone recording started.",
                { sampleRate: audioContext.sampleRate, settings: appliedSettings }
            );
        } catch (err) {
            console.error(
                "Microphone error:",
                err
            );

            recordingActiveRef.current = false;
            if (pcmWorkletRef.current) {
                try { pcmWorkletRef.current.disconnect(); } catch {}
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
                streamRef.current.getTracks().forEach((t) => t.stop());
                streamRef.current = null;
            }
            if (audioContextRef.current) {
                audioContextRef.current.close().catch(() => {});
                audioContextRef.current = null;
            }
            setIsRecording(false);

            const formatted = formatMicrophoneError(err);
            setError(formatted.message);
            setErrorDetails(formatted.technicalDetails);
        } finally {
            startingRef.current = false;
        }
    };

    const startPCMRecording = async (source, sessionGen, sessionId) => {
        const audioContext = audioContextRef.current;

        if (!audioContext) {
            throw new Error("AudioContext is not available.");
        }

        await audioContext.audioWorklet.addModule(pcmWorkletUrl);

        if (sessionGen !== sessionGenRef.current) {
            return;
        }

        const worklet = new AudioWorkletNode(
            audioContext,
            "pcm-recorder-processor"
        );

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

            // Lossless IEEE 32-bit float WAV preserves exact Float32 PCM samples
            const wavBlob = float32ToFloatWavBlob(samples, sampleRate);

            // Bound queue to 3 chunks so latency never grows unbounded;
            // backend detects any dropped seq cleanly and breaks splice continuity.
            if (analysisQueueRef.current.length >= 3) {
                analysisQueueRef.current.shift();
            }

            const nowOffset = (Date.now() - sessionStartRef.current) / 1000;
            const chunkDur = samples.length / sampleRate;

            analysisQueueRef.current.push({
                blob: wavBlob,
                seq,
                sessionGen,
                sessionId,
                windowNumber: windowCounterRef.current++,
                windowStart: Math.max(0, nowOffset - chunkDur),
                windowEnd: nowOffset,
            });

            processAnalysisQueue();
        };
    };


    // --------------------------------------------------
    // Process audio windows sequentially
    // --------------------------------------------------

    const processAnalysisQueue = async () => {
        if (processingQueueRef.current) {
            return;
        }

        if (
            analysisQueueRef.current.length ===
            0
        ) {
            return;
        }

        processingQueueRef.current = true;

        while (
            analysisQueueRef.current.length >
            0
        ) {
            const audioWindow =
                analysisQueueRef.current.shift();

            await sendAudioToBackend(
                audioWindow
            );
        }

        processingQueueRef.current = false;
    };

    // --------------------------------------------------
    // Send complete audio file to backend
    // --------------------------------------------------

    const sendAudioToBackend = async (
        audioWindow
    ) => {

        const {
            blob: audioBlob,
            seq,
            sessionGen,
            sessionId,
            windowNumber,
            windowStart,
            windowEnd,
        } = audioWindow;

        if (sessionGen !== sessionGenRef.current) {
            return;
        }

        const controller = new AbortController();
        abortControllerRef.current = controller;

        try {
            setIsAnalyzing(true);
            setError(null);

            // Use ref (not stale React state closure) to avoid flickering "analyzing"
            // once a scored verdict is already displayed.
            if (!hasScoredWindowRef.current) {
                setVoiceStatus("analyzing");
            }

            const formData = new FormData();

            const fileExtension =
                audioBlob.type === "audio/wav"
                    ? "wav"
                    : "webm";

            formData.append(
                "file",
                audioBlob,
                `live_audio.${fileExtension}`
            );
            formData.append("source", "live");
            if (sessionId) {
                formData.append("session_id", sessionId);
            }
            if (typeof seq === "number") {
                formData.append("seq", String(seq));
            }

            const response =
                await fetch(
                    getApiUrl("/api/live-detect"),
                    {
                        method: "POST",
                        body: formData,
                        signal: controller.signal,
                    }
                );

            if (sessionGen !== sessionGenRef.current) {
                return;
            }

            if (!response.ok) {
                let message =
                    "Live detection failed.";

                try {
                    const errorData =
                        await response.json();

                    if (errorData.detail) {
                        message =
                            errorData.detail;
                    }
                } catch {
                    // Ignore JSON parsing errors
                }

                throw new Error(message);
            }

            const data =
                await response.json();

            if (sessionGen !== sessionGenRef.current) {
                return;
            }

            if (data.session_summary) {
                latestSummaryRef.current = data.session_summary;
            }

            if (data.success && data.state === "collecting") {
                collectingCountRef.current += 1;
                setCollectingInfo({
                    collected: Number(data.speech_seconds_collected || 0),
                    required: Number(data.speech_seconds_required || 4.04),
                    provisional: null,
                });
                if (!hasScoredWindowRef.current) {
                    setVoiceStatus("collecting");
                }
            } else if (
                data.success &&
                data.speech_detected &&
                data.detection
            ) {
                setCollectingInfo(null);
                const lv = data.live_verdict || null;

                if (lv?.low_confidence) {
                    lowConfidenceCountRef.current += 1;
                    setDetectionHistory((previous) => [
                        ...previous,
                        {
                            window: previous.length + 1,
                            start: windowStart,
                            end: windowEnd,
                            status: "LOW_CONFIDENCE",
                            aiProbability: null,
                        },
                    ]);
                } else {
                    hasScoredWindowRef.current = true;
                    setDetectionResult(data.detection);
                    setLiveVerdict(lv);
                    setVoiceStatus("speech");

                    const batchWindows =
                        Array.isArray(data.detection.window_results) &&
                        data.detection.window_results.length > 0
                            ? data.detection.window_results
                            : [
                                {
                                    window: windowNumber + 1,
                                    start: windowStart,
                                    end: windowEnd,
                                    verdict: lv?.window_verdict || data.detection.verdict,
                                    ai_probability: Number(data.detection.ai_probability) || 0,
                                    smoothed_ai_probability: Number(data.detection.ai_probability) || 0,
                                },
                            ];

                    const newItems = batchWindows.map((w) => {
                        const wAi = Number(w.ai_probability ?? data.detection.ai_probability) || 0;
                        const wSmoothed = Number(w.smoothed_ai_probability ?? data.detection.ai_probability) || wAi;
                        const item = {
                            window: Number(w.window) || windowNumber + 1,
                            start: Number(w.start ?? windowStart) || 0,
                            end: Number(w.end ?? windowEnd) || 0,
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

                    setDetectionHistory((previous) => [
                        ...previous,
                        ...newItems,
                    ]);
                }
            } else if (
                data.success &&
                !data.speech_detected &&
                data.state !== "duplicate"
            ) {
                setCollectingInfo(null);
                if (!hasScoredWindowRef.current) {
                    setDetectionResult(null);
                    setLiveVerdict(null);
                    setVoiceStatus("silence");
                }

                setDetectionHistory((previous) => [
                    ...previous,
                    {
                        window: previous.length + 1,
                        start: windowStart,
                        end: windowEnd,
                        status: "SILENCE",
                        aiProbability: null,
                    },
                ]);
            }
        } catch (err) {
            if (err?.name === "AbortError" || sessionGen !== sessionGenRef.current) {
                return;
            }
            console.error(
                "Live backend error:",
                err
            );

            setError(err.message);
        } finally {
            if (abortControllerRef.current === controller) {
                abortControllerRef.current = null;
            }
            if (sessionGen === sessionGenRef.current) {
                setIsAnalyzing(false);
            }
        }
    };

    // --------------------------------------------------
    // Audio activity meter
    // --------------------------------------------------

    const updateAudioLevel = () => {
        if (!analyserRef.current) {
            return;
        }

        const analyser =
            analyserRef.current;

        const data =
            new Uint8Array(
                analyser.frequencyBinCount
            );

        analyser.getByteFrequencyData(
            data
        );

        let sum = 0;

        for (
            let i = 0;
            i < data.length;
            i++
        ) {
            sum += data[i];
        }

        const average =
            sum / data.length;

        setAudioLevel(average);

        animationRef.current =
            requestAnimationFrame(
                updateAudioLevel
            );
    };

    // --------------------------------------------------
    // Stop microphone
    // --------------------------------------------------

    const finalizeSessionHistory = () => {

        if (sessionSavedRef.current) {
            return;
        }

        const results = sessionResultsRef.current;

        if (!results || results.length === 0) {
            return;
        }

        // --------------------------------------------------
        // Separate speech windows from silence.
        // Silence does NOT participate in the AI probability
        // calculation.
        // --------------------------------------------------

        const speechResults = results.filter(
            (result) =>
                result.status === "AI" ||
                result.status === "GENUINE" ||
                result.status === "UNCERTAIN"
        );

        if (speechResults.length === 0) {
            return;
        }

        // --------------------------------------------------
        // Window counts
        // --------------------------------------------------

        const totalWindows =
            windowCounterRef.current;

        const speechWindows =
            speechResults.length;

        const aiWindows =
            speechResults.filter(
                (result) => result.status === "AI"
            ).length;

        const genuineWindows =
            speechResults.filter(
                (result) => result.status === "GENUINE"
            ).length;

        const uncertainWindows =
            speechResults.filter(
                (result) => result.status === "UNCERTAIN"
            ).length;

        const collectingWindows = collectingCountRef.current;
        const lowConfidenceWindows = lowConfidenceCountRef.current;

        const silenceWindows =
            Math.max(
                0,
                totalWindows - speechWindows - collectingWindows - lowConfidenceWindows
            );

        // --------------------------------------------------
        // SESSION-LEVEL AI PROBABILITY
        //
        // Average the AI probability of every speech window.
        // One extreme window should NOT decide the entire
        // session.
        // --------------------------------------------------

        const averageAiProbability =
            speechResults.reduce(
                (sum, result) =>
                    sum +
                    Number(
                        result.aiProbabilityAverage || 0
                    ),
                0
            ) / speechResults.length;

        const averageGenuineProbability =
            100 - averageAiProbability;

        // --------------------------------------------------
        // HIGHEST SINGLE-WINDOW AI SCORE
        //
        // This is kept only as forensic information.
        // It does NOT decide the session verdict.
        // --------------------------------------------------

        const peakAiProbability =
            Math.max(
                ...speechResults.map(
                    (result) =>
                        Number(
                            result.aiProbability || 0
                        )
                )
            );

        // --------------------------------------------------
        // FINAL SESSION VERDICT
        // --------------------------------------------------

        const backendSummary = latestSummaryRef.current;
        const verdict =
            backendSummary?.verdict ||
            (averageAiProbability >= 65
                ? "AI"
                : averageAiProbability <= 38
                    ? "GENUINE"
                    : "UNCERTAIN");
        const AI_THRESHOLD = Number(backendSummary?.ai_threshold) || 65;

        const sessionConfidence =
            backendSummary?.confidence !== undefined
                ? Number(backendSummary.confidence)
                : verdict === "AI"
                    ? averageAiProbability
                    : verdict === "GENUINE"
                        ? averageGenuineProbability
                        : Math.min(65, Math.max(averageAiProbability, averageGenuineProbability));

        // --------------------------------------------------
        // SESSION DURATION
        // --------------------------------------------------

        const duration =
            sessionStartRef.current
                ? (Date.now() -
                    sessionStartRef.current) /
                1000
                : 0;

        // --------------------------------------------------
        // SAVE TO HISTORY
        // --------------------------------------------------

        if (isHistoryAutoSaveEnabled()) {

            saveHistory({

                source: "Live Voice",

                // Final session verdict
                verdict,

                // Aggregate session confidence
                confidence:
                    Number(
                        sessionConfidence.toFixed(2)
                    ),

                // Aggregate probabilities
                averageAi:
                    Number(
                        averageAiProbability.toFixed(2)
                    ),

                genuineProbability:
                    Number(
                        averageGenuineProbability.toFixed(2)
                    ),

                // Highest individual window score
                // (for forensic reference only)
                peakAi:
                    Number(
                        peakAiProbability.toFixed(2)
                    ),

                // Window statistics
                windowsAnalyzed:
                    totalWindows,

                speechWindows:
                    speechWindows,

                aiWindows:
                    aiWindows,

                genuineWindows:
                    genuineWindows,

                uncertainWindows:
                    uncertainWindows,

                collectingWindows:
                    collectingWindows,

                lowConfidenceWindows:
                    lowConfidenceWindows,

                silenceWindows:
                    silenceWindows,

                // Threshold used for the session decision
                threshold:
                    AI_THRESHOLD,

                duration:
                    Number(
                        duration.toFixed(1)
                    ),

                model:
                    speechResults[0]?.model ||
                    "DF-Arena 1B",
            });
        }

        sessionSavedRef.current = true;

        console.log(
            "SecureVoiceBank live session saved to history:",
            {
                verdict,

                averageAiProbability,
                averageGenuineProbability,

                peakAiProbability,

                totalWindows,
                speechWindows,
                aiWindows,
                genuineWindows,
                silenceWindows,
            }
        );
    };


    const stopRecording = () => {
        console.log("Stopping live detection...");

        // Prevent another window from starting
        recordingActiveRef.current = false;

        // Stop microphone activity animation
        if (animationRef.current) {
            cancelAnimationFrame(animationRef.current);
            animationRef.current = null;
        }


        // Stop PCM AudioWorklet and shared audio graph nodes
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

        // Stop microphone tracks
        if (streamRef.current) {
            streamRef.current
                .getTracks()
                .forEach((track) => track.stop());

            streamRef.current = null;
        }

        // Close audio analyser
        if (audioContextRef.current) {
            audioContextRef.current.close().catch(() => {});
            audioContextRef.current = null;
        }

        analyserRef.current = null;

        setAudioLevel(0);
        setIsRecording(false);

        const waitForFinalAnalysis = () => {

            if (sessionSavedRef.current) {
                return;
            }

            const queueStillProcessing =
                processingQueueRef.current ||
                analysisQueueRef.current.length > 0;

            if (queueStillProcessing) {
                sessionFinalizeTimerRef.current =
                    setTimeout(
                        waitForFinalAnalysis,
                        250
                    );

                return;
            }

            finalizeSessionHistory();
            flushServerLiveSession(false);

        };

        waitForFinalAnalysis();
    };

    // --------------------------------------------------
    // Cleanup
    // --------------------------------------------------

    useEffect(() => {
        const handleBeforeUnload = () => {
            flushServerLiveSession(true);
        };
        window.addEventListener("beforeunload", handleBeforeUnload);
        return () => {
            window.removeEventListener("beforeunload", handleBeforeUnload);
            sessionGenRef.current += 1;
            analysisQueueRef.current = [];
            if (abortControllerRef.current) {
                abortControllerRef.current.abort();
                abortControllerRef.current = null;
            }
            flushServerLiveSession(true);

            if (sessionFinalizeTimerRef.current) {
                clearTimeout(
                    sessionFinalizeTimerRef.current
                );
            }

            recordingActiveRef.current =
                false;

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
                streamRef.current
                    .getTracks()
                    .forEach((track) =>
                        track.stop()
                    );
                streamRef.current = null;
            }

            if (audioContextRef.current) {
                audioContextRef.current.close().catch(() => {});
                audioContextRef.current = null;
            }

            if (animationRef.current) {
                cancelAnimationFrame(
                    animationRef.current
                );
                animationRef.current = null;
            }
        };
    }, []);

    useEffect(() => {
        if (!timelineRef.current) {
            return;
        }

        timelineRef.current.scrollTo({
            left: timelineRef.current.scrollWidth,
            behavior: "smooth",
        });
    }, [detectionHistory]);

    // --------------------------------------------------
    // UI values
    // --------------------------------------------------

    const activityPercent =
        Math.min(
            100,
            Math.round(
                (audioLevel / 128) * 100
            )
        );

    const displayedVerdict =
        liveVerdict?.verdict ||
        detectionResult?.verdict ||
        null;

    const displayedScore =
        liveVerdict?.smoothed_ai_probability ??
        detectionResult?.ai_probability ??
        detectionResult?.maximum_ai_probability ??
        null;

    const isCollecting =
        voiceStatus === "collecting";

    const isUncertain =
        !isCollecting &&
        displayedVerdict === "UNCERTAIN";

    const isAI =
        !isCollecting &&
        displayedVerdict === "AI";

    const isGenuine =
        !isCollecting &&
        displayedVerdict === "GENUINE";

    const isSilence =
        voiceStatus === "silence";

    const totalWindows =
        detectionHistory.length;

    const aiWindows =
        detectionHistory.filter(
            (item) => item.status === "AI"
        ).length;

    const genuineWindows =
        detectionHistory.filter(
            (item) => item.status === "GENUINE"
        ).length;

    const uncertainWindows =
        detectionHistory.filter(
            (item) => item.status === "UNCERTAIN"
        ).length;

    const silenceWindows =
        detectionHistory.filter(
            (item) => item.status === "SILENCE"
        ).length;

    // --------------------------------------------------
    // UI
    // --------------------------------------------------

    return (
        <div className="live-detector">

            {/* HEADER */}

            <div className="live-header">

                <div>

                    <div className="section-eyebrow">
                        <Activity size={14} />

                        LIVE AUDIO ANALYSIS
                    </div>

                    {embedded ? (
                        <h2>
                            Direct Voice Detection
                        </h2>
                    ) : (
                        <h1>
                            Direct Voice Detection
                        </h1>
                    )}

                    <p>
                        Speak naturally into your
                        microphone. SecureVoiceBank analyzes
                        live speech for synthetic
                        and cloned voice
                        characteristics.
                    </p>

                </div>

                <div
                    className={`live-status ${isRecording
                        ? "active"
                        : "inactive"
                        }`}
                >

                    <span className="status-dot" />

                    {isRecording
                        ? "MICROPHONE ACTIVE"
                        : "STANDBY"}

                </div>

            </div>


            {/* MAIN CARD */}

            <div className="live-main-card">

                <div className="mic-visual">

                    <div
                        className={`mic-ring ${isRecording
                            ? "recording"
                            : ""
                            }`}
                    >

                        <div className="mic-icon">

                            {isRecording ? (
                                <Mic size={42} />
                            ) : (
                                <MicOff size={42} />
                            )}

                        </div>

                    </div>

                </div>


                <div className="live-info">

                    <span className="small-label">
                        INPUT SOURCE
                    </span>

                    <h2>

                        {isRecording
                            ? "Listening to microphone"
                            : "Microphone ready"}

                    </h2>

                    <p>

                        {isRecording
                            ? "Live audio is continuously collected and analyzed in 4-second windows."
                            : "Start the microphone to begin live voice analysis."}

                    </p>


                    {/* ACTIVITY */}

                    <div className="activity-section">

                        <div className="activity-header">

                            <span>
                                MICROPHONE ACTIVITY
                            </span>

                            <span>
                                {activityPercent}%
                            </span>

                        </div>

                        <div className="activity-bar">

                            <div
                                className="activity-fill"
                                style={{
                                    width:
                                        `${activityPercent}%`,
                                }}
                            />

                        </div>

                    </div>


                    {/* BUTTON */}

                    {!isRecording ? (

                        <button
                            className="live-start-button"
                            onClick={
                                startRecording
                            }
                        >

                            <Mic size={19} />

                            Start Live Detection

                        </button>

                    ) : (

                        <button
                            className="live-stop-button"
                            onClick={
                                stopRecording
                            }
                        >

                            <MicOff size={19} />

                            Stop Detection

                        </button>

                    )}


                    {/* MIC PROCESSING NOTICE */}

                    {micProcessingNotice && (
                        <div
                            className="analysis-notice"
                            role="status"
                            data-testid="mic-processing-notice"
                        >
                            <Activity size={18} />
                            <span>{micProcessingNotice}</span>
                        </div>
                    )}

                    {/* ERROR */}

                    {error && (

                        <div className="live-error" role="alert">

                            <ShieldAlert size={18} />

                            <div className="error-message-body">
                                <span>
                                    {error}
                                </span>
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


            {/* DETECTION RESULT */}

            <div
                className={`live-result-card ${isCollecting
                    ? "result-collecting"
                    : isSilence
                        ? "result-silence"
                        : isUncertain
                            ? "result-uncertain"
                            : isAI
                                ? "result-ai"
                                : isGenuine
                                    ? "result-genuine"
                                    : ""
                    }`}
                data-testid="live-result-card"
            >

                <div className="result-icon">

                    {isAnalyzing ? (

                        <LoaderCircle
                            size={24}
                            className="spin"
                        />

                    ) : isCollecting || isSilence || isUncertain ? (

                        <Activity
                            size={24}
                        />

                    ) : isAI ? (

                        <ShieldAlert
                            size={24}
                        />

                    ) : (

                        <ShieldCheck
                            size={24}
                        />

                    )}

                </div>


                <div className="result-content">

                    <span className="small-label">
                        SecureVoiceBank DETECTION STATUS
                    </span>

                    <h3>

                        {isAnalyzing && !detectionResult && !isCollecting
                            ? "Analyzing latest voice window..."
                            : isCollecting
                                ? `Collecting speech... ${(collectingInfo?.collected || 0).toFixed(1)} / 4.0 s`
                                : isSilence
                                    ? "SILENCE / NO SPEECH DETECTED"
                                    : isUncertain
                                        ? "UNCERTAIN — BORDERLINE SCORE"
                                        : isAI
                                            ? "AI / SPOOF VOICE DETECTED"
                                            : isGenuine
                                                ? "GENUINE HUMAN VOICE"
                                                : "Awaiting audio input"}

                    </h3>

                    <p>
                        {isAnalyzing && !detectionResult && !isCollecting
                            ? "DF-Arena 1B is analyzing the latest speech window."
                            : isCollecting
                                ? collectingInfo?.provisional && isConfidenceVisible()
                                    ? `Building a full 4.0 s contiguous speech window. Low-confidence preview (excluded from verdict): ${collectingInfo.provisional.ai_probability}% AI.`
                                    : "Building a full 4.0 s contiguous speech window before scoring."
                                : isSilence
                                    ? "No speech was detected in the latest audio window. SecureVoiceBank is continuing to listen."
                                    : isUncertain
                                        ? isConfidenceVisible()
                                            ? `Smoothed AI probability: ${displayedScore}% (within uncertain band ${liveVerdict?.uncertain_low ?? 35}%–${liveVerdict?.uncertain_high ?? 55}%).`
                                            : "Voice score is borderline; gathering additional speech windows."
                                        : isAI
                                            ? isConfidenceVisible()
                                                ? `Smoothed AI probability: ${displayedScore}% (latest window peak: ${detectionResult?.maximum_ai_probability}%).`
                                                : "Synthetic voice characteristics detected."
                                            : isGenuine
                                                ? isConfidenceVisible()
                                                    ? `Smoothed AI probability: ${displayedScore}% (latest window peak: ${detectionResult?.maximum_ai_probability}%).`
                                                    : "Voice appears genuine based on the analyzed windows."
                                                : "Start live detection and speak normally."}
                    </p>

                </div>


                {/* SCORE */}

                {!isCollecting && detectionResult && isConfidenceVisible() && (

                    <div className="live-score">

                        <strong>
                            {displayedScore}%
                        </strong>

                        <span>
                            {liveVerdict?.windows_in_median > 1 ? "SMOOTHED AI" : "AI SCORE"}
                        </span>

                    </div>

                )}

            </div>

            {/* FORENSIC TIMELINE */}

            {detectionHistory.length > 0 && (
                <div className="live-timeline-card">

                    <div className="timeline-header">

                        <div>
                            <span className="small-label">
                                LIVE FORENSIC ANALYSIS
                            </span>

                            <h3>
                                Detection Timeline
                            </h3>
                        </div>

                        <span className="timeline-count">
                            {detectionHistory.length} WINDOWS
                        </span>

                    </div>

                    <div className="timeline-stats">

                        <div className="timeline-stat">
                            <span>WINDOWS</span>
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

                    <div
                        className="timeline-track"
                        ref={timelineRef}
                    >

                        {detectionHistory.map((item) => (

                            <div
                                key={item.window}
                                className={`timeline-window ${item.status === "AI"
                                    ? "timeline-ai"
                                    : item.status === "GENUINE"
                                        ? "timeline-genuine"
                                        : item.status === "UNCERTAIN"
                                            ? "timeline-uncertain"
                                            : "timeline-silence"
                                    }`}
                                title={
                                    item.status === "SILENCE" || item.status === "LOW_CONFIDENCE"
                                        ? `${item.start.toFixed(1)}s – ${item.end.toFixed(1)}s: ${item.status}`
                                        : isConfidenceVisible()
                                            ? `${item.start.toFixed(1)}s – ${item.end.toFixed(1)}s: ${item.status} (${item.aiProbability}%)`
                                            : `${item.start.toFixed(1)}s – ${item.end.toFixed(1)}s: ${item.status}`
                                }
                            >

                                <div className="timeline-window-top">
                                    <span>
                                        {item.window}
                                    </span>

                                    {isConfidenceVisible() && (
                                        item.status === "SILENCE" || item.status === "LOW_CONFIDENCE" ? (
                                            <span>—</span>
                                        ) : (
                                            <span>
                                                {item.aiProbability}%
                                            </span>
                                        )
                                    )}
                                </div>

                                <div
                                    className="timeline-window-bar"
                                    style={{
                                        opacity:
                                            item.status === "SILENCE" || item.status === "LOW_CONFIDENCE"
                                                ? 0.35
                                                : Math.max(
                                                    0.35,
                                                    item.aiProbability / 100
                                                ),
                                    }}
                                />

                                <div className="timeline-window-time">
                                    {item.start.toFixed(1)}s
                                </div>

                            </div>

                        ))}

                    </div>


                    <div className="timeline-legend">

                        <span>
                            <i className="legend-dot legend-human" />
                            Genuine
                        </span>

                        <span>
                            <i className="legend-dot legend-ai" />
                            AI / Spoof
                        </span>

                        <span>
                            <i className="legend-dot legend-silence" />
                            Silence
                        </span>

                    </div>

                </div>
            )}

        </div>
    );
}

export default LiveDetector;