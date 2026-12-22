# Shared by setup.ps1 and deploy.ps1.
$ErrorActionPreference = 'Stop'

$Repo            = 'language-app'
$BackendService  = 'language-backend'
$FrontendService = 'language-frontend'

# Keys that go to Secret Manager. Everything else from .env is a plain setting.
$BackendSecrets  = @('QDRANT_API_KEY', 'GEMINI_API_KEY', 'VOYAGE_API_KEY',
                     'REDIS_PASSWORD', 'OPIK_API_KEY', 'TAVILY_API_KEY')
$FrontendSecrets = @('APP_PASSWORD', 'SESSION_SECRET')
$BackendSettings = @('QDRANT_URL', 'QDRANT_COLLECTION', 'REDIS_HOST', 'REDIS_PORT',
                     'REDIS_USERNAME', 'REDIS_SSL', 'OPIK_WORKSPACE', 'OPIK_PROJECT_NAME',
                     'SPARSE_MODEL', 'CACHE_EMBED_MODEL', 'CACHE_EMBED_DIMENSION',
                     'CACHE_DISTANCE_THRESHOLD', 'CACHE_TTL',
                     'CONVERSATION_WINDOW_SIZE', 'CONVERSATION_SESSION_TTL',
                     'CRAG_THRESHOLD', 'PER_CHUNK_THRESHOLD')

function Invoke-Gcloud {
    & gcloud.cmd @args
    if ($LASTEXITCODE -ne 0) { throw "gcloud failed: gcloud $($args[0..2] -join ' ')" }
}

function Get-ServiceAccount([string]$Name, [string]$ProjectId) {
    "$Name@$ProjectId.iam.gserviceaccount.com"
}

function Read-DotEnv {
    $path = "$PSScriptRoot\..\.env"
    if (-not (Test-Path $path)) { throw 'No .env found in the repo root (copy .env.example first).' }
    $values = @{}
    foreach ($line in [IO.File]::ReadAllLines((Resolve-Path $path))) {
        if ($line -match '^\s*([A-Z][A-Z0-9_]*)\s*=\s*(.*?)\s*$') {
            $key = $Matches[1]; $value = $Matches[2]
            if ($value -match '^"(.*)"$' -or $value -match "^'(.*)'$") { $value = $Matches[1] }
            else { $value = ($value -replace '\s+#.*$', '') }
            if ($value) { $values[$key] = $value }
        }
    }
    $values
}
