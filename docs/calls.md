# Voice rooms and CallShield

## Join a room

Connect both peers to `/ws/{room_id}`. Avoid `detect` and `callshield` as room IDs because [FastAPI registers those paths first](../SecureVoiceBank-Backend/main.py).

The first participant receives `waiting`. When the second joins, the newcomer receives `peer-present` and the waiting participant receives `peer-joined`.

## Diagnose a closed signaling socket

The [room manager](../SecureVoiceBank-Backend/api/signaling.py) accepts the socket before checking capacity. Inspect the close code if the connection ends immediately.

| Code | Cause | Next step |
| --- | --- | --- |
| 4001 | `room-full` | Wait for one of the two participants to leave. |
| 4002 | `room-limit` | Retry creating a room when fewer than 200 rooms are active in the manager. |
| 1009 | Oversized signaling message | Keep each JSON message within 65,536 UTF-8 bytes. |

## Follow the signaling exchange

The server forwards `offer`, `answer` and `ice-candidate` JSON messages to the other participant. A `leave` message exits the receive loop. Handle `peer-left` on the remaining client for both explicit departures and socket disconnects.
