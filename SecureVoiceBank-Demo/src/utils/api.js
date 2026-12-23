const API_BASE_URL = (
    import.meta.env.VITE_API_BASE_URL || ""
).replace(/\/$/, "");

const WS_BASE_URL = (
    import.meta.env.VITE_WS_BASE_URL || ""
).replace(/\/$/, "");

/**
 * Build a request URL using the configured API base or a same-origin path.
 * @param {string} path Route including the API prefix, with or without a leading slash.
 * @returns {string} URL or root-relative path for fetch.
 */
export function getApiUrl(path) {
    const normalizedPath = path.startsWith("/") ? path : `/${path}`;
    return `${API_BASE_URL}${normalizedPath}`;
}

/**
 * Use the socket override when set, otherwise follow the page's host and
 * choose wss for HTTPS. The HTTP API override is independent.
 * @param {string} path Socket route including any encoded query string.
 * @returns {string} WebSocket URL.
 */
export function getWsUrl(path) {
    const normalizedPath = path.startsWith("/") ? path : `/${path}`;

    if (WS_BASE_URL) {
        return `${WS_BASE_URL}${normalizedPath}`;
    }

    const protocol =
        window.location.protocol === "https:" ? "wss:" : "ws:";

    return `${protocol}//${window.location.host}${normalizedPath}`;
}
