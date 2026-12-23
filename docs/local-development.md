# Local development

## Start from any checkout

The [Bash launcher](../start_securevoicebank.sh) assumes fixed repository and Conda paths under `/home/user3`. With dependencies installed and the backend environment active, open two terminals at the repository root.

```sh
cd SecureVoiceBank-Backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

```sh
cd SecureVoiceBank-Demo
npm run dev
```
