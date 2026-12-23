const LEGACY_STORAGE_KEYS = {
    securevoicebank_auth: "vigil_auth",
    securevoicebank_account: "vigil_account",
    securevoicebank_user_email: "vigil_user_email",
    securevoicebank_user_name: "vigil_user_name",
    securevoicebank_detection_history: "vigil_detection_history",
    securevoicebank_settings: "vigil_settings",
};

/**
 * Read the current key first, including an explicitly stored empty string.
 * A legacy value is copied on demand and remains readable if the copy fails
 * or cannot be verified. The original key survives until explicit removal.
 * @param {string} key Current application key.
 * @param {Storage} [storage] Defaults to local storage.
 * @returns {string|null} Stored value, or null if neither key exists.
 */
export function getStorageItem(key, storage = window.localStorage) {
    const currentValue = storage.getItem(key);

    if (currentValue !== null) {
        return currentValue;
    }

    const legacyKey = LEGACY_STORAGE_KEYS[key];

    if (!legacyKey) {
        return null;
    }

    const legacyValue = storage.getItem(legacyKey);

    if (legacyValue === null) {
        return null;
    }

    try {
        storage.setItem(key, legacyValue);

        if (storage.getItem(key) === legacyValue) {
            return legacyValue;
        }

        console.warn(
            `Could not verify migration of browser storage key "${legacyKey}".`
        );
    } catch (error) {
        console.warn(
            `Could not migrate browser storage key "${legacyKey}":`,
            error
        );
    }

    return legacyValue;
}

export function setStorageItem(key, value, storage = window.localStorage) {
    storage.setItem(key, value);
}

/**
 * Remove both names so the next read cannot restore a deleted legacy value.
 * @param {string} key Current application key.
 * @param {Storage} [storage] Use the same store as the corresponding read.
 */
export function removeStorageItem(key, storage = window.localStorage) {
    storage.removeItem(key);

    const legacyKey = LEGACY_STORAGE_KEYS[key];

    if (legacyKey) {
        storage.removeItem(legacyKey);
    }
}
