class PCMRecorderProcessor extends AudioWorkletProcessor {
    constructor() {
        super();

        this.windowBuffer = [];
        this.windowSampleCount = 0;

        this.streamBuffer = [];
        this.streamSampleCount = 0;

        this.chunkSeq = 0;
        this.streamSeq = 0;
        this.totalSamplesEmitted = 0;

        this.port.onmessage = (event) => {
            if (event.data === "reset") {
                this.windowBuffer = [];
                this.windowSampleCount = 0;
                this.streamBuffer = [];
                this.streamSampleCount = 0;
                this.chunkSeq = 0;
                this.streamSeq = 0;
                this.totalSamplesEmitted = 0;
            }
        };
    }

    _mixToMono(inputChannels) {
        const numChannels = inputChannels.length;
        const first = inputChannels[0];
        const len = first.length;
        if (numChannels === 1) {
            return new Float32Array(first);
        }
        // Phase-coherent equal-weight mono average.
        // NEVER flip channel polarity per 128-sample render quantum: dual-mic
        // arrays and stereo streams have natural ~0.5-2 ms inter-channel delay,
        // and per-block sign inversions inject severe step clicks every 2.7 ms.
        const mono = new Float32Array(len);
        const inv = 1.0 / numChannels;
        for (let ch = 0; ch < numChannels; ch++) {
            const channelData = inputChannels[ch];
            if (!channelData) {
                continue;
            }
            for (let i = 0; i < len; i++) {
                mono[i] += channelData[i] * inv;
            }
        }
        return mono;
    }

    _computeStats(samples) {
        if (!samples || samples.length === 0) {
            return { rms: 0, peak: 0, clippingPct: 0 };
        }
        let sumSq = 0;
        let peak = 0;
        let clipped = 0;
        for (let i = 0; i < samples.length; i++) {
            const v = samples[i];
            const av = v < 0 ? -v : v;
            sumSq += v * v;
            if (av > peak) peak = av;
            if (av >= 0.99) clipped += 1;
        }
        return {
            rms: Math.sqrt(sumSq / samples.length),
            peak,
            clippingPct: (clipped / samples.length) * 100.0,
        };
    }

    _computeRms(samples) {
        return this._computeStats(samples).rms;
    }

    _combine(buffers, totalSamples) {
        const combined = new Float32Array(totalSamples);
        let offset = 0;
        for (const chunk of buffers) {
            combined.set(chunk, offset);
            offset += chunk.length;
        }
        return combined;
    }

    process(inputs) {
        const input = inputs[0];

        if (!input || !input[0]) {
            return true;
        }

        const numChannels = input.length;
        const mono = this._mixToMono(input);
        const copyForWindow = new Float32Array(mono);
        const copyForStream = mono;

        // 1. Streaming ~200 ms PCM frames for low-latency CallShield STT
        this.streamBuffer.push(copyForStream);
        this.streamSampleCount += copyForStream.length;

        const streamTarget = Math.max(1600, Math.round(sampleRate * 0.2));
        if (this.streamSampleCount >= streamTarget) {
            const combined = this._combine(this.streamBuffer, this.streamSampleCount);
            const streamChunk = combined.slice(0, streamTarget);
            const rms = this._computeRms(streamChunk);

            this.port.postMessage(
                {
                    type: "stream",
                    seq: this.streamSeq++,
                    samples: streamChunk,
                    sampleRate,
                    numChannels,
                    rms,
                },
                [streamChunk.buffer]
            );

            const remaining = combined.slice(streamTarget);
            this.streamBuffer = remaining.length > 0 ? [remaining] : [];
            this.streamSampleCount = remaining.length;
        }

        // 2. Continuous 1-second raw Float32 PCM chunks with monotonic sequence
        //    numbers feeding the backend native-rate rolling ring buffer (~1 s hop).
        this.windowBuffer.push(copyForWindow);
        this.windowSampleCount += copyForWindow.length;

        const targetSamples = Math.round(sampleRate * 1.0);

        if (this.windowSampleCount >= targetSamples) {
            const combined = this._combine(this.windowBuffer, this.windowSampleCount);
            const chunkSamples = combined.slice(0, targetSamples);
            const stats = this._computeStats(chunkSamples);
            const seq = this.chunkSeq++;
            const startSample = this.totalSamplesEmitted;
            this.totalSamplesEmitted += chunkSamples.length;

            this.port.postMessage(
                {
                    type: "audio",
                    seq,
                    startSample,
                    samples: chunkSamples,
                    sampleRate,
                    numChannels,
                    rms: stats.rms,
                    peak: stats.peak,
                    clippingPct: stats.clippingPct,
                },
                [chunkSamples.buffer]
            );

            const remaining = combined.slice(targetSamples);
            this.windowBuffer = remaining.length > 0 ? [remaining] : [];
            this.windowSampleCount = remaining.length;
        }

        return true;
    }
}

registerProcessor(
    "pcm-recorder-processor",
    PCMRecorderProcessor
);
