import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { test } from "node:test";

// Match Vite's extension resolution for history.js without changing app imports.
const historyUrl = new URL("../src/utils/history.js", import.meta.url).href;
const hooks = registerHooks({
    resolve(specifier, context, nextResolve) {
        if (context.parentURL === historyUrl && specifier === "./storage") {
            return nextResolve("./storage.js", context);
        }
        return nextResolve(specifier, context);
    },
});
const { clearHistory, getHistory, saveHistory } = await import(historyUrl);
hooks.deregister();

const historyKey = "securevoicebank_detection_history";

function installWindow(t) {
    const values = new Map();
    const browser = new EventTarget();
    browser.localStorage = {
        getItem: (key) => values.get(key) ?? null,
        setItem: (key, value) => values.set(key, value),
        removeItem: (key) => values.delete(key),
    };
    globalThis.window = browser;
    t.after(() => { delete globalThis.window; });
    return browser;
}

test("missing history is empty and does not initialize storage", (t) => {
    const { localStorage } = installWindow(t);
    assert.deepEqual(getHistory(), []);
    assert.equal(localStorage.getItem(historyKey), null);
});

test("malformed history is reported and left intact", (t) => {
    const { localStorage } = installWindow(t);
    const log = t.mock.method(console, "error", () => {});
    localStorage.setItem(historyKey, "{");
    assert.deepEqual(getHistory(), []);
    assert.equal(log.mock.callCount(), 1);
    assert.equal(localStorage.getItem(historyKey), "{");
});

test("listeners see newest-first history immediately after each save and clear", (t) => {
    const browser = installWindow(t);
    const snapshots = [];
    browser.addEventListener("securevoicebank-history-updated", () => {
        snapshots.push(getHistory());
    });

    const first = saveHistory({ source: "upload" });
    assert.equal(typeof first.id, "number");
    assert.equal(new Date(first.timestamp).toISOString(), first.timestamp);
    const second = saveHistory({ source: "mic", id: 7 });
    assert.equal(second.id, 7);
    assert.equal(second.source, "mic");

    clearHistory();
    assert.deepEqual(snapshots, [[first], [second, first], []]);
    assert.equal(browser.localStorage.getItem(historyKey), null);
});
