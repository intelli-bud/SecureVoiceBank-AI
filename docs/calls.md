# Voice rooms and CallShield

## Join a room

Connect both peers to `/ws/{room_id}`. Avoid `detect` and `callshield` as room IDs because [FastAPI registers those paths first](../SecureVoiceBank-Backend/main.py).

The first participant receives `waiting`. When the second joins, the newcomer receives `peer-present` and the waiting participant receives `peer-joined`.
