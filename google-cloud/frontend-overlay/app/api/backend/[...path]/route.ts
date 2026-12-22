// The browser never talks to the backend directly. It calls this route on the
// same origin, and the route forwards the request to the private Cloud Run
// backend with a Google-signed identity token.

const ALLOWED = new Set(["query/stream", "feedback", "admin/cache/clear"]);
const MAX_BODY_CHARS = 20_000;
const METADATA_URL =
  "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/identity";
const TOKEN_REUSE_MS = 45 * 60 * 1000; // tokens live for one hour

let cachedToken: { value: string; until: number } | null = null;

async function authHeaders(backendUrl: string): Promise<Record<string, string>> {
  // BACKEND_AUTH=none exists only for the local rehearsal, where there is no
  // Google metadata server.
  if (process.env.BACKEND_AUTH === "none") return {};
  if (!cachedToken || cachedToken.until <= Date.now()) {
    const res = await fetch(
      `${METADATA_URL}?audience=${encodeURIComponent(backendUrl)}`,
      { headers: { "Metadata-Flavor": "Google" }, cache: "no-store" },
    );
    if (!res.ok) throw new Error(`metadata server: HTTP ${res.status}`);
    cachedToken = { value: await res.text(), until: Date.now() + TOKEN_REUSE_MS };
  }
  return { Authorization: `Bearer ${cachedToken.value}` };
}

export async function POST(
  request: Request,
  { params }: { params: Promise<{ path: string[] }> },
): Promise<Response> {
  const path = (await params).path.join("/");
  if (!ALLOWED.has(path)) {
    return Response.json({ detail: "not found" }, { status: 404 });
  }
  const body = await request.text();
  if (body.length > MAX_BODY_CHARS) {
    return Response.json({ detail: "request too large" }, { status: 413 });
  }

  try {
    const backendUrl = process.env.BACKEND_URL;
    if (!backendUrl) throw new Error("BACKEND_URL is not set");
    const upstream = await fetch(`${backendUrl}/${path}`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(await authHeaders(backendUrl)),
      },
      body,
      cache: "no-store",
      signal: request.signal,
    });
    // Passing the stream through untouched keeps the token-by-token answer.
    return new Response(upstream.body, {
      status: upstream.status,
      headers: {
        "Content-Type":
          upstream.headers.get("Content-Type") ?? "application/json",
        "Cache-Control": "no-store, no-transform",
        "X-Accel-Buffering": "no",
      },
    });
  } catch (error) {
    if (!request.signal.aborted) console.error("backend call failed:", error);
    return Response.json({ detail: "backend not reachable" }, { status: 502 });
  }
}
