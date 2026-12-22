# Builds both images, uploads them and starts them on Cloud Run.
# Run it again after every code change.
#
#   .\deploy.ps1 -ProjectId my-project-id
param(
    [Parameter(Mandatory)] [string]$ProjectId,
    [string]$Region = 'europe-west1'
)
. "$PSScriptRoot\common.ps1"

$values   = Read-DotEnv
$registry = "$Region-docker.pkg.dev"
$tag      = Get-Date -Format 'yyyyMMdd-HHmmss'
$context  = (Resolve-Path "$PSScriptRoot\..").Path
$images   = @{}

Write-Host '1/4 Build and upload the images'
Invoke-Gcloud auth configure-docker $registry --quiet
foreach ($part in 'backend', 'frontend') {
    $images[$part] = "$registry/$ProjectId/$Repo/${part}:$tag"
    docker build --platform linux/amd64 --provenance=false `
        -f "$PSScriptRoot\$part.Dockerfile" -t $images[$part] $context
    if ($LASTEXITCODE -ne 0) { throw "docker build failed: $part" }
    docker push $images[$part]
    if ($LASTEXITCODE -ne 0) { throw "docker push failed: $part" }
}

Write-Host '2/4 Backend (private: only callers with permission get in)'
$secrets  = $BackendSecrets | Where-Object { $values.ContainsKey($_) } | ForEach-Object { "$_=${_}:latest" }
$settings = [ordered]@{}
foreach ($name in $BackendSettings) { if ($values.ContainsKey($name)) { $settings[$name] = [string]$values[$name] } }
$file = [IO.Path]::GetTempFileName()
try {
    [IO.File]::WriteAllText($file, ($settings | ConvertTo-Json))   # JSON is valid YAML
    Invoke-Gcloud run deploy $BackendService "--image=$($images['backend'])" `
        "--project=$ProjectId" "--region=$Region" `
        "--service-account=$(Get-ServiceAccount $BackendService $ProjectId)" `
        '--no-allow-unauthenticated' "--env-vars-file=$file" "--set-secrets=$($secrets -join ',')" `
        '--memory=1Gi' '--cpu=1' '--cpu-boost' '--min-instances=0' '--max-instances=1' '--timeout=300' --quiet
} finally { Remove-Item $file -Force }
$backendUrl = Invoke-Gcloud run services describe $BackendService "--project=$ProjectId" "--region=$Region" '--format=value(status.url)'

Write-Host '3/4 Allow the frontend (and nobody else) to call the backend'
Invoke-Gcloud run services add-iam-policy-binding $BackendService "--project=$ProjectId" "--region=$Region" `
    "--member=serviceAccount:$(Get-ServiceAccount $FrontendService $ProjectId)" `
    '--role=roles/run.invoker' '--format=none'

Write-Host '4/4 Frontend (reachable from the internet, protected by the login)'
Invoke-Gcloud run deploy $FrontendService "--image=$($images['frontend'])" `
    "--project=$ProjectId" "--region=$Region" `
    "--service-account=$(Get-ServiceAccount $FrontendService $ProjectId)" `
    '--allow-unauthenticated' "--set-env-vars=BACKEND_URL=$backendUrl" `
    '--set-secrets=APP_PASSWORD=APP_PASSWORD:latest,SESSION_SECRET=SESSION_SECRET:latest' `
    '--memory=512Mi' '--cpu=1' '--cpu-boost' '--min-instances=0' '--max-instances=1' '--timeout=300' --quiet
$url = Invoke-Gcloud run services describe $FrontendService "--project=$ProjectId" "--region=$Region" '--format=value(status.url)'

Write-Host "`nLive: $url"
Write-Host 'After the very first deploy, questions can fail with HTTP 403 for a few minutes until the permission is active everywhere.'
