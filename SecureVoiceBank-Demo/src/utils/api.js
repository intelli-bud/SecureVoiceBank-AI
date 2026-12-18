const API_BASE_URL = (
    import.meta.env.VITE_API_BASE_URL || ""
).replace(/\/$/, "");

const WS_BASE_URL = (
    import.meta.env.VITE_WS_BASE_URL || ""
).replace(/\/$/, "");

const DEFAULT_ICE_SERVERS = [
    { urls: import.meta.env.VITE_STUN_URL || "stun:stun.l.google.com:19302" },
];

export function getApiUrl(path) {
    const normalizedPath = path.startsWith("/") ? path : `/${path}`;
    return `${API_BASE_URL}${normalizedPath}`;
}

export function getWsUrl(path) {
    const normalizedPath = path.startsWith("/") ? path : `/${path}`;

    if (WS_BASE_URL) {
        return `${WS_BASE_URL}${normalizedPath}`;
    }

    if (API_BASE_URL) {
        const derivedWs = API_BASE_URL.replace(/^https:/i, "wss:").replace(
            /^http:/i,
            "ws:"
        );
        return `${derivedWs}${normalizedPath}`;
    }

    const protocol =
        window.location.protocol === "https:" ? "wss:" : "ws:";

    return `${protocol}//${window.location.host}${normalizedPath}`;
}

function getEnvFallbackIceServers() {
    const rawJson = import.meta.env.VITE_ICE_SERVERS_JSON;
    if (rawJson) {
        try {
            const parsed = JSON.parse(rawJson);
            if (Array.isArray(parsed) && parsed.length > 0) {
                return parsed;
            }
        } catch {
            // Fall through to default STUN server
        }
    }
    return DEFAULT_ICE_SERVERS;
}

export async function getIceServers() {
    const fallback = getEnvFallbackIceServers();
    try {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), 3000);
        const response = await fetch(getApiUrl("/api/webrtc/ice-servers"), {
            method: "GET",
            cache: "no-store",
            signal: controller.signal,
        });
        clearTimeout(timer);
        if (!response.ok) {
            return fallback;
        }
        const data = await response.json();
        if (Array.isArray(data?.iceServers) && data.iceServers.length > 0) {
            return data.iceServers;
        }
    } catch {
        // Fallback safely to env/default STUN when endpoint is unreachable
    }
    return fallback;
}
