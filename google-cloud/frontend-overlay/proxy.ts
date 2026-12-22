import { NextResponse, type NextRequest } from "next/server";
import { SESSION_COOKIE, isValidSession } from "@/lib/cloud-session";

// Runs before every page and API call. Only the login itself, the static build
// output and the home-screen icon are reachable without a valid session.
export function proxy(request: NextRequest) {
  if (isValidSession(request.cookies.get(SESSION_COOKIE)?.value)) {
    return NextResponse.next();
  }
  if (request.nextUrl.pathname.startsWith("/api/")) {
    return NextResponse.json({ detail: "login required" }, { status: 401 });
  }
  // Built from the Host header on purpose: inside the container the server only
  // knows itself as 0.0.0.0:<port>, which would be a dead link in the browser.
  const host = request.headers.get("host") ?? request.nextUrl.host;
  const proto = request.headers.get("x-forwarded-proto") ?? "http";
  return NextResponse.redirect(`${proto}://${host}/login`);
}

export const config = {
  matcher: [
    "/((?!_next/static/|login$|api/login$|favicon\\.ico$|apple-icon|manifest\\.webmanifest$).*)",
  ],
};
