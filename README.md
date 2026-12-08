# 🛡️ SecureVoiceBank-AI

### Intelligent Voice Security for Digital Banking

![Python](https://img.shields.io/badge/Python-3.11-blue)
![React](https://img.shields.io/badge/React-19-61DAFB)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-green)
![PyTorch](https://img.shields.io/badge/AI-PyTorch-orange)
![CUDA](https://img.shields.io/badge/Inference-GPU%20Accelerated-76B900)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-blue)

## About the Project 

SecureVoiceBank-AI is a voice security platform that helps identify AI-generated speech and suspicious conversations in financial communication.

The application allows users to analyze recorded audio, monitor live microphone input, and detect potential threats during browser-based voice calls.

By combining audio deepfake detection with conversation analysis, the system provides users with information about both the authenticity of a voice and the potential risks associated with a conversation.

This project is developed as a final-year academic project in Artificial Intelligence and Cybersecurity.

---

## Why SecureVoiceBank-AI?

Imagine receiving a phone call from someone who sounds exactly like your bank representative. The caller asks you to share an OTP to prevent your account from being blocked.

The voice may be AI-generated, or the caller may be a real person attempting financial fraud.

SecureVoiceBank-AI is designed to address both possibilities.

| Security Question | Detection Mechanism |
|---|---|
| Is the voice artificially generated? | Audio deepfake detection |
| Is the conversation suspicious? | Contextual fraud analysis |
| What information is being requested? | Live speech transcription |
| Should the user be cautious? | Risk assessment and security warnings |

The goal is to help users recognize potential threats before disclosing sensitive information or making financial decisions.

---

## Main Features

| Module | Functionality |
|---|---|
| 📁 Audio Analyzer | Detects potential deepfakes in uploaded recordings |
| 🎙️ Live Detection | Analyzes microphone input continuously |
| 📞 VoIP Monitor | Examines incoming audio during browser-based calls |
| 🛡️ CallShield | Identifies suspicious conversation patterns |
| 📝 Live Transcription | Converts spoken conversations into text |
| 📊 Analytics | Displays historical detection statistics |
| 📋 History | Maintains previous analysis records |
| ⚡ GPU Inference | Accelerates deep learning computations |
| 🔄 Fallback Processing | Maintains basic functionality during API failures |

---

## How the System Works

SecureVoiceBank-AI accepts audio from three different sources.

All three sources use a common voice detection engine, while VoIP conversations also undergo contextual fraud analysis.

```mermaid
flowchart LR
    A[Audio Upload] --> D[Audio Processing]
    B[Microphone] --> D
    C[VoIP Call] --> D
    D --> E[Deepfake Detection]
    E --> F[Voice Result]
    C --> G[Transcription]
    G --> H[Fraud Analysis]
    H --> I[Risk Warning]
    F --> J[User Interface]
    I --> J
```

The system presents voice authenticity and conversation risk as separate results.

---

## 1. Audio Upload Detection

This module allows users to check whether a previously recorded audio file contains potential synthetic speech.

### Supported Files

| Format | Supported |
|---|---|
| WAV | Yes |
| MP3 | Yes |
| M4A | Yes |
| FLAC | Yes |
| OGG | Yes |
| AAC | Yes |

Maximum file size: **20 MB**

### Analysis Process

```mermaid
flowchart LR
    A[Upload Recording] --> B[Normalize Audio]
    B --> C[Extract Speech]
    C --> D[Analyze Windows]
    D --> E[Generate Result]
```

FFmpeg converts the recording into a standardized audio format. Silero VAD identifies speech regions, and DF-Arena 1B analyzes the audio using approximately 4.04-second windows.

### Results Displayed

- Voice authenticity result
- Average AI probability
- Highest detected AI probability
- Audio waveform
- Window-level detection timeline
- Analysis history

### How to Use

1. Open the Audio Analyzer.
2. Select a supported audio recording.
3. Start the analysis.
4. Review the detection result and timeline.

---

## 2. Live Voice Detection

The live detection module monitors speech directly from the user's microphone.

Instead of requiring a complete recording, the application captures and analyzes short audio segments during an active session.

### Live Processing

```mermaid
flowchart LR
    A[Microphone] --> B[AudioWorklet]
    B --> C[4 Second Window]
    C --> D[Backend]
    D --> E[Voice Analysis]
    E --> F[Live Result]
```

### Main Functions

- Browser microphone capture
- Continuous audio monitoring
- Speech and silence filtering
- Updated detection probabilities
- Start and stop controls
- Automatic session history

### How to Use

1. Navigate to Live Detection.
2. Grant microphone permission.
3. Start the detection session.
4. Speak into the microphone.
5. Observe the updated results.
6. Stop the session when finished.

The completed session is saved to the application's history.

---

## 3. VoIP Call Monitoring

SecureVoiceBank-AI provides a browser-based voice calling environment where two participants can communicate while monitoring incoming audio.

WebRTC establishes the voice connection between participants.

### Communication Architecture

```mermaid
flowchart TD
    A[Caller] <-->|WebRTC Connection| B[Receiver]
    A --> C[Incoming Audio Monitor]
    B --> D[Incoming Audio Monitor]
    C --> E[Voice Authenticity Analysis]
    D --> E
    C --> F[Conversation Analysis]
    D --> F
    E --> G[Detection Results]
    F --> H[Fraud Warnings]
```

### Available Controls

- Create a call room
- Copy and share an invitation
- Join an existing call
- Monitor incoming audio
- View live transcripts
- Review fraud warnings
- Disconnect and rejoin

### Starting a Call

**First participant:**

1. Open the VoIP Monitor.
2. Review the consent notice.
3. Create a call.
4. Share the invitation.

**Second participant:**

1. Open the invitation.
2. Accept the consent notice.
3. Join the call.
4. Enable microphone access.

Once connected, both participants can monitor incoming speech.

> The current implementation supports browser-based calls. Direct monitoring of ordinary cellular calls is not implemented.

---

## 4. CallShield — Financial Fraud Intelligence

CallShield examines the meaning of a conversation to identify potential financial fraud and social-engineering attempts.

It operates independently of the voice deepfake detector.

For example, a genuine human voice may still be used to conduct a scam. Similarly, an AI-generated voice is not necessarily being used for fraudulent purposes.

### Suspicious Conversation Indicators

| Indicator | Example |
|---|---|
| Credential Request | Asking for an OTP or banking password |
| Impersonation | Claiming to represent a financial institution |
| Urgency | Threatening immediate account suspension |
| Financial Manipulation | Requesting an unexpected payment |
| Social Engineering | Pressuring the user to disclose private information |

### Fraud Analysis Workflow

```mermaid
flowchart LR
    A[Spoken Conversation] --> B[Live Transcript]
    B --> C[Context Analysis]
    C --> D[Risk Assessment]
    D --> E[Security Recommendation]
```

### Example

**Caller statement:**

> To prevent your account from being suspended, please provide the verification code you just received.

**Possible system assessment:**

```json
{
  "risk_level": "HIGH",
  "risk_score": 85,
  "reasons": [
    "Request for a confidential verification code",
    "Pressure caused by threatened account suspension"
  ],
  "recommendation": "Do not disclose the verification code."
}
```

This example illustrates how the system may respond to suspicious conversation patterns. It is not a recorded benchmark result.

---

## Speech Recognition and AI Services

SecureVoiceBank-AI uses separate services for speech recognition and conversation analysis.

| Service | Responsibility |
|---|---|
| Deepgram Nova-3 | Primary live speech transcription |
| Vosk | Offline transcription fallback |
| Groq | Contextual conversation analysis |
| Gemini | Alternative conversation analysis |
| Local Security Rules | Basic fraud analysis during provider failures |

### Service Reliability

The application includes fallback mechanisms to reduce dependency on external AI services.

```mermaid
flowchart TD
    A[Incoming Speech] --> B{Deepgram Available?}
    B -->|Yes| C[Deepgram Transcription]
    B -->|No| D[Vosk Transcription]
    C --> E[Conversation Text]
    D --> E
    E --> F{AI Provider Available?}
    F -->|Yes| G[Groq or Gemini]
    F -->|No| H[Local Security Rules]
    G --> I[Risk Assessment]
    H --> I
```

Fallback operation may occur because of:

- Network connectivity problems
- Invalid API credentials
- Request timeouts
- API rate limits
- Invalid provider responses

The interface displays a warning when an alternative processing mode is active.

---

## Voice Detection Engine

The primary detection engine is DF-Arena 1B, a deep learning model used for audio anti-spoofing.

### Model Details

| Parameter | Configuration |
|---|---|
| Model | DF-Arena 1B |
| Architecture | XLS-R + Conformer |
| Input Sample Rate | 16 kHz |
| Audio Channels | Mono |
| Analysis Duration | Approximately 4.04 seconds |
| Speech Filtering | Silero VAD |
| Inference Framework | PyTorch |
| Hardware Acceleration | CUDA |

Model source:

[DF-Arena 1B — Hugging Face](https://huggingface.co/Speech-Arena-2025/DF_Arena_1B_V_1)

### Audio Processing Stages

| Stage | Purpose |
|---|---|
| Audio Normalization | Converts input into a consistent audio format |
| Voice Activity Detection | Identifies speech and removes unnecessary silence |
| Window Segmentation | Divides audio into manageable analysis segments |
| Model Inference | Estimates synthetic speech probability |
| Result Aggregation | Combines window-level analysis results |

Detection probabilities represent model estimates rather than guaranteed identification of synthetic speech.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Frontend | React 19, Vite, JavaScript |
| Backend | Python 3.11, FastAPI, Uvicorn |
| Deep Learning | PyTorch, DF-Arena 1B, Transformers |
| Audio Processing | FFmpeg, TorchAudio, Silero VAD |
| Real-Time Communication | WebRTC, WebSockets, AudioWorklet |
| Speech Recognition | Deepgram Nova-3, Vosk |
| Conversation Intelligence | Groq, Gemini, Local Security Rules |
| GPU Computing | NVIDIA CUDA |
| Storage | Browser LocalStorage |

---

## Repository Layout

```text
SecureVoiceBank-AI/
│
├── SecureVoiceBank-Backend/
│   └── Backend services and AI processing
│
├── SecureVoiceBank-Demo/
│   └── React frontend application
│
├── tests/
│   └── Automated verification scripts
│
├── AUDIT_LOG.md
├── DEMO_RUNBOOK.md
├── MANUAL_TEST_GUIDE.md
├── start_securevoicebank.sh
├── .gitignore
└── README.md
```

| Directory / File | Description |
|---|---|
| SecureVoiceBank-Backend | Audio analysis, model inference and backend communication |
| SecureVoiceBank-Demo | User interface and browser audio capture |
| tests | Feature and stability verification |
| AUDIT_LOG.md | Development verification records |
| DEMO_RUNBOOK.md | Demonstration procedures |
| MANUAL_TEST_GUIDE.md | Manual testing procedures |
| start_securevoicebank.sh | Application service management |

---

## Getting Started

### Prerequisites

Install or configure the following before running the application:

- Git
- Python 3.11
- Conda
- Node.js and npm
- FFmpeg
- Compatible PyTorch installation
- Modern web browser

An NVIDIA CUDA-compatible GPU is recommended for efficient model inference.

### Step 1 — Download the Project

```bash
git clone https://github.com/intelli-bud/SecureVoiceBank-AI.git
cd SecureVoiceBank-AI
```

### Step 2 — Configure Python

```bash
conda create -n securevoicebank-gpu python=3.11
conda activate securevoicebank-gpu
```

### Step 3 — Install Backend Dependencies

```bash
cd SecureVoiceBank-Backend
python -m pip install -r requirements.txt
```

The PyTorch and TorchAudio versions must be compatible with the installed CUDA environment.

Check FFmpeg availability:

```bash
ffmpeg -version
```

### Step 4 — Configure Environment Variables

From the repository root:

```bash
cp SecureVoiceBank-Backend/.env.example SecureVoiceBank-Backend/.env
```

Update the backend `.env` file with the required configuration.

```env
DEEPGRAM_API_KEY=

SCAM_AI_PROVIDER=groq

GROQ_API_KEY=
GROQ_MODEL=openai/gpt-oss-20b

GEMINI_API_KEY=
GEMINI_MODEL=

VOSK_MODEL_PATH=
```

| Variable | Purpose |
|---|---|
| DEEPGRAM_API_KEY | Speech transcription service |
| SCAM_AI_PROVIDER | Selected AI provider |
| GROQ_API_KEY | Groq service credentials |
| GROQ_MODEL | Conversation analysis model |
| GEMINI_API_KEY | Optional Gemini credentials |
| GEMINI_MODEL | Optional Gemini model |
| VOSK_MODEL_PATH | Local speech recognition model |

**Keep all API keys private. Never commit the `.env` file.**

### Step 5 — Install Frontend Dependencies

From the repository root:

```bash
cd SecureVoiceBank-Demo
npm ci
```

---

## Launching SecureVoiceBank-AI

The application requires both backend and frontend services.

### Terminal 1 — Backend

From the repository root:

```bash
conda activate securevoicebank-gpu
cd SecureVoiceBank-Backend

python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

### Terminal 2 — Frontend

Open another terminal from the repository root:

```bash
cd SecureVoiceBank-Demo
npm run dev
```

### Access the Application

| Service | URL |
|---|---|
| Application | http://localhost:5173 |
| Backend | http://127.0.0.1:8000 |
| API Documentation | http://127.0.0.1:8000/docs |
| Health Check | http://127.0.0.1:8000/api/health |

The first startup may take additional time while the AI model initializes.

---

## Linux Service Management

The provided startup script manages both application services in the configured Linux environment.

Run these commands from the repository root.

| Operation | Command |
|---|---|
| Start | `bash start_securevoicebank.sh start` |
| Status | `bash start_securevoicebank.sh status` |
| Restart | `bash start_securevoicebank.sh restart` |
| Stop | `bash start_securevoicebank.sh stop` |

Environment-specific paths may require modification when using a different machine.

---

## Remote GPU Server Access

The application can also run on a remote GPU-enabled development server.

Use SSH port forwarding to access the frontend and backend from your local computer.

```bash
ssh -L 5173:127.0.0.1:5173 -L 8000:127.0.0.1:8000 username@server-address
```

Replace the username and server address with your authorized server details.

Open `http://localhost:5173` in your browser.

---

## API Reference

The frontend communicates with the backend using REST APIs and WebSockets.

| Type | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Checks backend availability |
| POST | `/api/detect` | Processes uploaded audio |
| POST | `/api/live-detect` | Processes live audio windows |
| WebSocket | `/ws/callshield` | Handles transcription and fraud analysis |
| WebSocket | `/ws/{room_id}` | Handles WebRTC signaling |

The frontend uses Vite proxy configuration to forward requests to the backend.

### Backend Health Response

```json
{
  "status": "ok",
  "service": "SecureVoiceBank backend"
}
```

---

## Dashboard and Detection Records

The application maintains historical information about completed analysis sessions.

Users can review:

- Analysis date and time
- Audio input source
- Detection result
- AI probability
- Peak AI probability
- Session duration
- Analyzed audio windows
- Conversation risk information

The analytics interface summarizes previous detection activity.

Records are stored in browser LocalStorage. A separate database server is not currently required.

---

## Performance and Development Evaluation

SecureVoiceBank-AI has been tested in a GPU-enabled development environment.

### Test Environment

| Component | Specification |
|---|---|
| Operating System | Ubuntu 22.04 LTS |
| Graphics Hardware | 2 × NVIDIA RTX 4000 Ada Generation |
| GPU Memory | 19.55 GB per GPU |
| Inference Device | cuda:0 |
| Python | 3.11.18 |
| PyTorch | 2.11.0+cu128 |
| CUDA | 12.8 |
| Node.js | 22.23.5 |
| npm | 10.9.9 |
| FFmpeg | 9.1 |

### Recorded Inference Benchmarks

| Measurement | Result |
|---|---:|
| First GPU Inference | 395.69 ms |
| Average Warm Inference | 66.57 ms |
| Minimum Inference Time | 63.81 ms |
| Maximum Inference Time | 67.47 ms |
| Peak GPU Memory Usage | 4.54 GB |
| Real-Time Factor | 0.0165 |

### Voice Call Stability

A three-minute two-way browser call was used to evaluate audio-window processing.

| Measurement | Result |
|---|---:|
| Call Duration | 180 seconds |
| Answered Windows per Peer | 44/44 |
| Skipped Windows | 0 |

These measurements describe the documented development tests.

The inference benchmarks exclude the complete audio collection and communication delay. They do not represent model classification accuracy.

---

## Testing the Application

The repository includes automated scripts for verifying individual application features.

| Test File | Purpose |
|---|---|
| `test_f1_upload.py` | Uploaded audio analysis |
| `test_f2_live.py` | Live microphone processing |
| `test_f3_voip_core.py` | Voice call functionality |
| `test_f3_fallbacks_drills.py` | Alternative provider behavior |
| `test_f3_3min_call.py` | Voice call stability |

Run the tests from the repository root using the configured test environment.

```bash
python tests/test_f1_upload.py
python tests/test_f2_live.py
python tests/test_f3_voip_core.py
python tests/test_f3_fallbacks_drills.py
python tests/test_f3_3min_call.py
```

### Frontend Build Check

```bash
cd SecureVoiceBank-Demo
npm run build
```

### Additional Documentation

- [Demo Runbook](DEMO_RUNBOOK.md)
- [Manual Testing Guide](MANUAL_TEST_GUIDE.md)
- [Development Audit Log](AUDIT_LOG.md)

---

## Research and Evaluation

The project explores the integration of acoustic deepfake detection and contextual fraud intelligence for financial communication.

Further research will focus on evaluating:

- Genuine and synthetic voice classification
- False positive and false negative rates
- Detection accuracy and F1-score
- Equal error rate
- Speech transcription accuracy
- End-to-end response time
- Performance across languages and recording conditions

A larger and more diverse evaluation dataset is required to establish generalizable detection accuracy.

---

## Privacy and Responsible Usage

SecureVoiceBank-AI is designed to support consent-based voice monitoring.

- Users are informed before monitored audio processing.
- Voice detection inference runs on the configured backend.
- Historical analysis records are stored in the browser.
- API credentials are managed through environment variables.
- Cloud transcription may transmit audio to external services.
- Cloud fraud analysis may transmit conversation text to external AI providers.

The application should only be used to analyze recordings and conversations for which appropriate permission has been obtained.

The current account management system is intended for demonstration purposes.

---

## Current Development Limitations

| Area | Limitation |
|---|---|
| Audio Detection | Performance depends on audio quality and model generalization |
| Voice Calls | Limited to browser-based WebRTC communication |
| Network Connectivity | Strict firewalls may require a TURN server |
| Microphone Testing | Physical hardware behavior requires additional validation |
| Offline Transcription | Uncommon terms and acronyms may be misrecognized |
| Cloud Services | External providers may introduce rate limits |
| Storage | No centralized database |
| Authentication | Demonstration-level account management |

SecureVoiceBank-AI is an academic research prototype, not a certified banking security product.

Its detection results should support user awareness rather than serve as definitive proof of fraud.

---

## Development Roadmap

### Detection Improvements

- Evaluate additional deepfake detection models.
- Improve detection under noisy recording conditions.
- Expand multilingual evaluation.
- Investigate speaker identity verification.

### Communication Improvements

- Introduce TURN-based cross-network connectivity.
- Explore enterprise VoIP and SIP integration.
- Improve long-duration call monitoring.

### Security Improvements

- Introduce secure backend authentication.
- Implement centralized incident storage.
- Develop forensic reporting capabilities.
- Improve privacy and access controls.

### Research Improvements

- Evaluate larger benchmark datasets.
- Compare detection approaches.
- Measure complete system response time.
- Study the effectiveness of contextual fraud analysis.

---

## Potential Applications

- Banking customer communication
- Financial fraud awareness
- Customer-support security
- Voice impersonation monitoring
- Cybersecurity research
- Social-engineering detection
- Voice authentication research

Production integration would require additional security and regulatory validation.

---

## Contributing

Contributions to documentation, feature development, testing and security improvements are welcome, subject to repository permissions.

Create a separate branch for proposed changes and submit a pull request for review.

Please avoid committing:

- API credentials
- Environment files
- Private audio recordings
- Sensitive conversation transcripts
- Downloaded model weights
- Virtual environments

---

## Technical References

- [DF-Arena 1B](https://huggingface.co/Speech-Arena-2025/DF_Arena_1B_V_1)
- [Silero VAD](https://github.com/snakers4/silero-vad)
- [PyTorch](https://pytorch.org/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [React](https://react.dev/)
- [WebRTC](https://webrtc.org/)
- [Deepgram](https://deepgram.com/)
- [Vosk](https://alphacephei.com/vosk/)
- [Groq](https://groq.com/)
- [Google Gemini](https://ai.google.dev/)
- [FFmpeg](https://ffmpeg.org/)

---

## Licensing and Attribution

Third-party models, libraries and reused source components are subject to their respective licensing and attribution requirements.

Required upstream copyright notices and permissions must be retained.

---

## Project Information

| Category | Details |
|---|---|
| Project | SecureVoiceBank-AI |
| Domain | Artificial Intelligence and Cybersecurity |
| Category | Software |
| Project Type | Final-Year Major Project |
| Focus | Voice Deepfake Detection and Financial Fraud Intelligence |

---

<div align="center">

### SecureVoiceBank-AI

"Recognize the voice. Understand the conversation. Identify the risk."

AI-powered security for safer financial communication.

</div>