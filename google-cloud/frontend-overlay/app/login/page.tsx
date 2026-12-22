import { BookOpen } from "lucide-react";

const MESSAGES: Record<string, string> = {
  wrong: "Falsches Passwort. / \u041d\u0435\u0432\u0435\u0440\u043d\u044b\u0439 \u043f\u0430\u0440\u043e\u043b\u044c.",
  locked:
    "Zu viele Versuche, bitte 15 Minuten warten. / \u0421\u043b\u0438\u0448\u043a\u043e\u043c \u043c\u043d\u043e\u0433\u043e \u043f\u043e\u043f\u044b\u0442\u043e\u043a, \u043f\u043e\u0434\u043e\u0436\u0434\u0438\u0442\u0435 15 \u043c\u0438\u043d\u0443\u0442.",
};

// A plain HTML form: works without client-side JavaScript, and iPadOS offers to
// save the password.
export default async function LoginPage({
  searchParams,
}: {
  searchParams: Promise<{ error?: string }>;
}) {
  const { error } = await searchParams;
  const message = error ? MESSAGES[error] : undefined;
  return (
    <main className="flex min-h-dvh items-center justify-center p-6">
      <form
        action="/api/login"
        method="post"
        className="w-full max-w-sm space-y-4 rounded-2xl border border-border bg-surface p-8"
      >
        <div className="flex items-center gap-3">
          <span className="rounded-md bg-accent p-2 text-on-accent">
            <BookOpen className="h-5 w-5" aria-hidden />
          </span>
          <h1 className="font-semibold leading-snug">
            Bilingual German-Russian Language Learning Assistant
          </h1>
        </div>
        <input type="hidden" name="username" autoComplete="username" value="app" />
        <label className="block space-y-2">
          <span className="text-sm">
            Passwort / {"\u041f\u0430\u0440\u043e\u043b\u044c"}
          </span>
          <input
            type="password"
            name="password"
            autoComplete="current-password"
            required
            autoFocus
            className="w-full rounded-lg border border-border bg-background px-3 py-2 text-base"
          />
        </label>
        {message && (
          <p role="alert" className="text-sm text-rust-text">
            {message}
          </p>
        )}
        <button
          type="submit"
          className="w-full rounded-lg bg-accent px-4 py-2.5 font-medium text-on-accent"
        >
          Anmelden / {"\u0412\u043e\u0439\u0442\u0438"}
        </button>
      </form>
    </main>
  );
}
