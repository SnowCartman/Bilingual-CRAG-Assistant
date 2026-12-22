import { createHash, createHmac, timingSafeEqual } from "node:crypto";

// Stateless login: the cookie is "<expiry>.<HMAC(expiry)>". No user database is
// needed for one shared password, and rotating SESSION_SECRET logs everyone out.
export const SESSION_COOKIE = "session";
export const SESSION_MAX_AGE_S = 60 * 60 * 24 * 30;

function requireEnv(name: string): string {
  const value = process.env[name];
  // Fail closed: a missing secret must never mean "no password needed".
  if (!value) throw new Error(`${name} is not set`);
  return value;
}

function sameText(a: string, b: string): boolean {
  // Hashing first gives equal lengths, which timingSafeEqual requires.
  const digest = (s: string) => createHash("sha256").update(s).digest();
  return timingSafeEqual(digest(a), digest(b));
}

function sign(payload: string): string {
  return createHmac("sha256", requireEnv("SESSION_SECRET"))
    .update(payload)
    .digest("base64url");
}

export function passwordMatches(input: string): boolean {
  return sameText(input, requireEnv("APP_PASSWORD"));
}

export function createSession(): string {
  const expires = String(Math.floor(Date.now() / 1000) + SESSION_MAX_AGE_S);
  return `${expires}.${sign(expires)}`;
}

export function isValidSession(value: string | undefined): boolean {
  if (!value) return false;
  const [expires, signature, ...rest] = value.split(".");
  if (!expires || !signature || rest.length > 0) return false;
  if (!sameText(signature, sign(expires))) return false;
  // The upper bound also ends older sessions when SESSION_MAX_AGE_S is shortened.
  const remaining = Number(expires) - Date.now() / 1000;
  return remaining > 0 && remaining <= SESSION_MAX_AGE_S;
}
