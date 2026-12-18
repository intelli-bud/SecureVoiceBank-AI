# ==============================================================================
# SecureVoiceBank Frontend — Multi-Stage Production Dockerfile
# Builds React 19 + Vite bundle from package-lock.json and serves via
# unprivileged Nginx (non-root UID 101) with /api and /ws reverse proxying.
# ==============================================================================
FROM node:22-alpine AS builder

WORKDIR /build

ARG VITE_API_BASE_URL=""
ARG VITE_WS_BASE_URL=""
ARG VITE_STUN_URL="stun:stun.l.google.com:19302"

ENV VITE_API_BASE_URL=$VITE_API_BASE_URL \
    VITE_WS_BASE_URL=$VITE_WS_BASE_URL \
    VITE_STUN_URL=$VITE_STUN_URL

COPY package.json package-lock.json ./
RUN npm ci

COPY index.html vite.config.js ./
COPY src/ ./src/

RUN npm run build

# Production stage (non-root nginx-unprivileged on port 8080)
FROM nginxinc/nginx-unprivileged:1.27-alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /build/dist /usr/share/nginx/html

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD wget -qO- http://127.0.0.1:8080/healthz || exit 1
