import assert from "node:assert/strict";
import { test } from "node:test";
import { getStorageItem, removeStorageItem } from "../src/utils/storage.js";

const current = "securevoicebank_detection_history";
const legacy = "vigil_detection_history";

function makeStorage(entries) {
    const values = new Map(entries);
    return {
        getItem: (key) => values.get(key) ?? null,
        setItem: (key, value) => values.set(key, value),
        removeItem: (key) => values.delete(key),
    };
}

test("a current value takes precedence even when it is empty", () => {
    for (const value of ["new history", ""]) {
        const storage = makeStorage([[current, value], [legacy, "old history"]]);
        assert.equal(getStorageItem(current, storage), value);
        assert.equal(storage.getItem(current), value);
    }
});

test("a legacy read copies the value once and preserves the original", (t) => {
    const storage = makeStorage([[legacy, "old history"]]);
    const write = t.mock.method(storage, "setItem");

    assert.equal(getStorageItem(current, storage), "old history");
    assert.equal(storage.getItem(current), "old history");
    assert.equal(storage.getItem(legacy), "old history");
    assert.equal(getStorageItem(current, storage), "old history");
    assert.equal(write.mock.callCount(), 1);
});

test("missing history returns null without creating a key", (t) => {
    const storage = makeStorage();
    const write = t.mock.method(storage, "setItem");
    assert.equal(getStorageItem(current, storage), null);
    assert.equal(write.mock.callCount(), 0);
});

test("a failed or unverifiable copy warns and returns the original value", (t) => {
    const warn = t.mock.method(console, "warn", () => {});
    for (const write of [
        () => { throw new Error("Storage full"); },
        () => {}, // Simulate a write that silently fails to persist.
    ]) {
        const storage = makeStorage([[legacy, "existing history"]]);
        storage.setItem = write;
        assert.equal(getStorageItem(current, storage), "existing history");
        assert.equal(storage.getItem(current), null);
        assert.equal(storage.getItem(legacy), "existing history");
    }
    assert.equal(warn.mock.callCount(), 2);
});

test("removing history prevents a later read from restoring legacy data", () => {
    const storage = makeStorage([
        [current, "new history"],
        [legacy, "old history"],
        ["other", "keep"],
    ]);
    removeStorageItem(current, storage);

    assert.equal(storage.getItem(current), null);
    assert.equal(storage.getItem(legacy), null);
    assert.equal(getStorageItem(current, storage), null);
    assert.equal(storage.getItem("other"), "keep");
});
