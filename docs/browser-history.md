# Browser history and analytics

## Locate saved results

[The history helper](../SecureVoiceBank-Demo/src/utils/history.js) reads `securevoicebank_detection_history` from browser local storage. Check the browser profile and site origin where you ran the analysis. If the stored JSON cannot be parsed, `getHistory()` logs an error and returns an empty list. Check the console before assuming the records were cleared.

## Recover older entries

[The storage helper](../SecureVoiceBank-Demo/src/utils/storage.js) consults `vigil_detection_history` only when the current key is absent. Even an empty string in the current key takes precedence. When the helper finds a legacy value, it tries to copy and verify it. A migration warning can appear even while the page still displays the legacy data.

## Check preferences for missing results

The live microphone and VoIP components check `autoSaveHistory` before saving. The History page checks `showConfidence` when rendering confidence details. Hiding confidence leaves saved entries intact.

Both helpers read `securevoicebank_settings`. Only the JSON boolean `false` disables the corresponding option. Missing or unreadable settings leave both enabled.

## Add an entry from a component

`saveHistory(entry)` prepends the new record, so insertion order determines which entry comes first. It supplies a millisecond ID and an ISO timestamp before spreading the caller's fields. Omit `id` and `timestamp` to keep those defaults. The helper returns the new entry on success and `null` on a caught error.

## Diagnose stale views

[History](../SecureVoiceBank-Demo/src/pages/History.jsx) and [Analytics](../SecureVoiceBank-Demo/src/pages/Analytics.jsx) load records on mount and listen for `securevoicebank-history-updated` on `window`. The save and clear helpers dispatch this event. Writing directly to local storage bypasses the notification, so a mounted view can keep showing its previous data.

## Interpret the AI detection rate

Analytics divides the number of records with verdict `AI` by the total record count and multiplies by 100. For example, two `AI`, one `GENUINE` and one `UNCERTAIN` record produce a 50% detection rate. The uncertain record stays in the denominator. An empty history yields 0%.

## Clear saved analyses

Confirming the clear dialog on the History page removes both the current and legacy history keys. Removing both prevents a later read from restoring the old entries. The page also clears its expanded selection. The separate settings key remains in place.
