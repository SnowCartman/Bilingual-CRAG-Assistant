import {
  SESSION_COOKIE,
  SESSION_MAX_AGE_S,
  createSession,
  passwordMatches,
} from "@/lib/cloud-session";

const MAX_FAILURES = 10;
const WINDOW_MS = 15 * 60 * 1000;

// In memory is enough because the service is deployed with max-instances=1.
const failures = new Map<string, { count: number; resetAt: number }>();

function clientIp(request: Request): string {
  // Cloud Run appends the real client address, so only the LAST entry can be
  // trusted; everything before it may have been sent by the client.
  const forwarded = request.headers.get("x-forwarded-for") ?? "";
  return forwarded.split(",").pop()?.trim() || "unknown";
}

function redirect(location: string, cookie?: string): Response {
  const headers = new Headers({ Location: location });
  if (cookie) headers.set("Set-Cookie", cookie);
  return new Response(null, { status: 303, headers });
}

export async function POST(request: Request): Promise<Response> {
  const now = Date.now();
  for (const [ip, entry] of failures) {
    if (entry.resetAt <= now) failures.delete(ip);
  }

  const ip = clientIp(request);
  const entry = failures.get(ip);
  if (entry && entry.count >= MAX_FAILURES) return redirect("/login?error=locked");

  let password: FormDataEntryValue | null = null;
  try {
    password = (await request.formData()).get("password");
  } catch {
    return redirect("/login?error=wrong");
  }
  if (typeof password !== "string" || !passwordMatches(password)) {
    failures.set(ip, {
      count: (entry?.count ?? 0) + 1,
      resetAt: entry?.resetAt ?? now + WINDOW_MS,
    });
    return redirect("/login?error=wrong");
  }

  failures.delete(ip);
  // COOKIE_SECURE=false exists only for the local rehearsal over plain http.
  const secure = process.env.COOKIE_SECURE === "false" ? "" : "; Secure";
  return redirect(
    "/",
    `${SESSION_COOKIE}=${createSession()}; Path=/; Max-Age=${SESSION_MAX_AGE_S}; HttpOnly; SameSite=Lax${secure}`,
  );
}
