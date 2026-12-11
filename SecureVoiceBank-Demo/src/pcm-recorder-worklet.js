class PCMRecorderProcessor extends AudioWorkletProcessor {
    constructor() {
        super();

        this.windowBuffer = [];
        this.windowSampleCount = 0;

        this.streamBuffer = [];
        this.streamSampleCount = 0;

        this.port.onmessage = (event) => {
            if (event.data === "reset") {
                this.windowBuffer = [];
                this.windowSampleCount = 0;
                this.streamBuffer = [];
                this.streamSampleCount = 0;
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
        if (numChannels === 2 && inputChannels[1]) {
            const c0 = inputChannels[0];
            const c1 = inputChannels[1];
            let dot = 0;
            let e0 = 0;
            let e1 = 0;
            for (let i = 0; i < len; i++) {
                dot += c0[i] * c1[i];
                e0 += c0[i] * c0[i];
                e1 += c1[i] * c1[i];
            }
            const sign = e0 > 1e-10 && e1 > 1e-10 && dot / Math.sqrt(e0 * e1) < -0.5 ? -1.0 : 1.0;
            const mono = new Float32Array(len);
            for (let i = 0; i < len; i++) {
                mono[i] = 0.5 * (c0[i] + sign * c1[i]);
            }
            return mono;
        }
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

    _computeRms(samples) {
        if (!samples || samples.length === 0) {
            return 0;
        }
        let sumSq = 0;
        for (let i = 0; i < samples.length; i++) {
            const v = samples[i];
            sumSq += v * v;
        }
        return Math.sqrt(sumSq / samples.length);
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

        // Proper multi-channel mono downmix (preserves stereo WebRTC/mic tracks)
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
                    samples: streamChunk,
                    sampleRate,
                    rms,
                },
                [streamChunk.buffer]
            );

            const remaining = combined.slice(streamTarget);
            this.streamBuffer = remaining.length > 0 ? [remaining] : [];
            this.streamSampleCount = remaining.length;
        }

        // 2. 2-second PCM chunks feeding the backend rolling buffer for
        //    overlapping 4.04s (50%-overlap / 2.02s hop) DF-Arena 1B windows.
        this.windowBuffer.push(copyForWindow);
        this.windowSampleCount += copyForWindow.length;

        const targetSamples = Math.round(sampleRate * 2);

        if (this.windowSampleCount >= targetSamples) {
            const combined = this._combine(this.windowBuffer, this.windowSampleCount);
            const chunkSamples = combined.slice(0, targetSamples);
            const rms = this._computeRms(chunkSamples);

            this.port.postMessage(
                {
                    type: "audio",
                    samples: chunkSamples,
                    sampleRate,
                    rms,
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
