import assert from "node:assert/strict";
import { test } from "node:test";
import { getStorageItem } from "../src/utils/storage.js";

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
