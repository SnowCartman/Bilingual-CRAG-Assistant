# Hosting on Google Cloud Run (optional)

Runs the app privately on Google Cloud Run, so it can be used from a tablet or
phone with nothing but a link and a password. Everything runs in **your own**
Google Cloud project with **your own** keys. The local Docker version in the parent
folder keeps working unchanged.

```
Browser (tablet, phone, PC)
   |  https + login cookie
   v
language-frontend   Cloud Run, public URL, shared-password login
   |  Google-signed identity token
   v
language-backend    Cloud Run, private, only the frontend may call it
   |
   v
Qdrant Cloud, Redis Cloud, Gemini, Voyage, Tavily, Opik   (unchanged)
```

## What is in here

| File | Purpose |
|---|---|
| `frontend-overlay/` | Login page, session check and backend route, copied over `../frontend` at build time |
| `frontend.Dockerfile`, `backend.Dockerfile` | Cloud images |
| `compose.yaml` | Local rehearsal on http://localhost:3100 |
| `setup.ps1` | One-time project setup: services, registry, identities, secrets |
| `deploy.ps1` | Build, upload, deploy. Run again after every change |

## Design decisions

- **Two services, one public.** The backend has no login of its own, so Cloud Run
  itself rejects every caller except the frontend's service account.
- **Same origin.** The browser only talks to the frontend, which forwards three
  allow-listed endpoints. No CORS, no backend URL and no key in the browser.
- **Secrets in Secret Manager**, not in the image or in plain settings. Each
  service can read only its own secrets.
- **Scale to zero, at most one instance.** Nothing runs while nobody uses it. The
  first request after a pause is slower (cold start).
- **BM25 model baked into the image**, so a cold start does not download it.

## Before you start

- Index your corpus first (step 2 in the main README) and fill in `.env`.
- The scripts expect Redis, Tavily and Opik as optional: keys missing from `.env`
  are skipped. Delete the placeholder lines you do not use.
- The scripts are PowerShell for Windows. On macOS or Linux, run the same `gcloud`
  commands by hand.
- Keep the login if your corpus is copyrighted: answers quote it.

## Steps

1. Pick a project at https://console.cloud.google.com (an existing one is fine, or
   create a new one) and make sure a billing account is linked.
2. Billing > Budgets & alerts: create a small budget. An alerts-only budget sends
   mails, it does **not** stop the spending. Set usage limits at Gemini and Voyage too.
3. Install the CLI, then open a new PowerShell window:
   ```powershell
   winget install Google.CloudSDK
   gcloud.cmd auth login
   ```
4. Start Docker Desktop and run, from this folder:
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\setup.ps1 -ProjectId YOUR_PROJECT_ID
   powershell -ExecutionPolicy Bypass -File .\deploy.ps1 -ProjectId YOUR_PROJECT_ID
   ```
   `setup.ps1` asks you to choose the login password, see below. Right after the
   first deploy, questions can fail with HTTP 403 for a few minutes until the new
   permission is active.
5. Open the printed URL and log in. On an iPad: Share > Add to Home Screen.

## The login password

There is no default password and no sign-up. **You choose one shared password
yourself:** `setup.ps1` asks for it (at least 12 characters, typing is hidden) and
stores it in Secret Manager. It is never written to `.env` or to the repository.

- Everyone who should use the app gets the link and this password.
- A login lasts 30 days on each device, then the password is needed again.
- After 10 wrong attempts, that network address has to wait 15 minutes.
- Use a password you do not use anywhere else.

## Rehearse locally

```powershell
$env:APP_PASSWORD = 'any-test-password'
docker compose up --build -d     # http://localhost:3100
docker compose down
```

## Operate

- **Change the password / log everyone out:** run `setup.ps1` and `deploy.ps1` again.
- **Logs:** Cloud Console > Cloud Run > service > Logs.
- **Old images** pile up in Artifact Registry (0.5 GB is free). Delete old tags now and then.
- **Switch it off:** delete both Cloud Run services. Do not delete the whole project
  if it also holds the Gemini API key, the key would be gone too.
