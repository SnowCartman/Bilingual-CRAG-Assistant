# syntax=docker/dockerfile:1.7
#
# Cloud Run frontend = the normal frontend/ plus the files in frontend-overlay/
# (login, session check, server-side backend route). The local Docker version in
# frontend/ stays untouched.
#
# Build context is the repo root:
#   docker build -f google-cloud/frontend.Dockerfile -t frontend .

ARG PNPM_VERSION=11.8.0

FROM node:22-alpine AS deps
ARG PNPM_VERSION
WORKDIR /app
RUN corepack enable && corepack prepare pnpm@${PNPM_VERSION} --activate
COPY frontend/package.json frontend/pnpm-lock.yaml frontend/pnpm-workspace.yaml ./
RUN pnpm install --frozen-lockfile

FROM node:22-alpine AS builder
ARG PNPM_VERSION
WORKDIR /app
RUN corepack enable && corepack prepare pnpm@${PNPM_VERSION} --activate
COPY --from=deps /app/node_modules ./node_modules
COPY frontend/ ./
COPY google-cloud/frontend-overlay/ ./
# Same origin: the browser only ever talks to this service.
ENV NEXT_PUBLIC_API_BASE=/api/backend
ENV NEXT_TELEMETRY_DISABLED=1
RUN pnpm build

FROM node:22-alpine AS runner
WORKDIR /app
ENV NODE_ENV=production
ENV NEXT_TELEMETRY_DISABLED=1
# Cloud Run overrides PORT at runtime.
ENV PORT=8080
ENV HOSTNAME=0.0.0.0
RUN addgroup -g 1001 -S nodejs && adduser -S nextjs -u 1001
COPY --from=builder /app/public ./public
COPY --from=builder --chown=nextjs:nodejs /app/.next/standalone ./
COPY --from=builder --chown=nextjs:nodejs /app/.next/static ./.next/static
USER nextjs
EXPOSE 8080
CMD ["node", "server.js"]
