# Browser history and analytics

## Locate saved results

[The history helper](../SecureVoiceBank-Demo/src/utils/history.js) reads `securevoicebank_detection_history` from browser local storage. Check the browser profile and site origin where you ran the analysis. If the stored JSON cannot be parsed, `getHistory()` logs an error and returns an empty list. Check the console before assuming the records were cleared.
