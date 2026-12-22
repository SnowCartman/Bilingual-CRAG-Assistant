# One-time setup of the Google Cloud project. Safe to run again: existing things
# are kept, secrets get a new version.
#
#   .\setup.ps1 -ProjectId my-project-id
param(
    [Parameter(Mandatory)] [string]$ProjectId,
    [string]$Region = 'europe-west1',
    [SecureString]$AppPassword
)
. "$PSScriptRoot\common.ps1"

if (-not $AppPassword) {
    $AppPassword = Read-Host 'Shared password for the app (min. 12 characters)' -AsSecureString
}
$password = [Net.NetworkCredential]::new('', $AppPassword).Password
if ($password.Length -lt 12) { throw 'Please choose a password with at least 12 characters.' }

$random = New-Object byte[] 32
$rng = [Security.Cryptography.RandomNumberGenerator]::Create()
$rng.GetBytes($random); $rng.Dispose()

$values = Read-DotEnv
$values['APP_PASSWORD'] = $password
$values['SESSION_SECRET'] = [Convert]::ToBase64String($random)

Write-Host '1/4 Switching on the Google services we need'
Invoke-Gcloud services enable run.googleapis.com artifactregistry.googleapis.com `
    secretmanager.googleapis.com "--project=$ProjectId"

Write-Host '2/4 Image registry'
$repos = @(Invoke-Gcloud artifacts repositories list "--project=$ProjectId" "--location=$Region" '--format=value(name.basename())')
if ($repos -notcontains $Repo) {
    Invoke-Gcloud artifacts repositories create $Repo '--repository-format=docker' `
        "--location=$Region" "--project=$ProjectId"
}

Write-Host '3/4 One identity per service (least privilege)'
$accounts = @(Invoke-Gcloud iam service-accounts list "--project=$ProjectId" '--format=value(email)')
$created = $false
foreach ($name in $BackendService, $FrontendService) {
    if ($accounts -notcontains (Get-ServiceAccount $name $ProjectId)) {
        Invoke-Gcloud iam service-accounts create $name "--project=$ProjectId"
        $created = $true
    }
}
if ($created) { Start-Sleep -Seconds 15 }   # new accounts need a moment to become visible

Write-Host '4/4 Secrets'
$existing = @(Invoke-Gcloud secrets list "--project=$ProjectId" '--format=value(name.basename())')
foreach ($name in $BackendSecrets + $FrontendSecrets) {
    if (-not $values.ContainsKey($name)) { Write-Host "  $name is not in .env, skipped"; continue }
    if ($existing -notcontains $name) {
        Invoke-Gcloud secrets create $name '--replication-policy=automatic' "--project=$ProjectId"
    }
    # Via a temp file, so the value never shows up on a command line.
    $file = [IO.Path]::GetTempFileName()
    try {
        [IO.File]::WriteAllText($file, $values[$name])
        Invoke-Gcloud secrets versions add $name "--data-file=$file" "--project=$ProjectId"
    } finally { Remove-Item $file -Force }
    $owner = if ($FrontendSecrets -contains $name) { $FrontendService } else { $BackendService }
    Invoke-Gcloud secrets add-iam-policy-binding $name "--project=$ProjectId" `
        "--member=serviceAccount:$(Get-ServiceAccount $owner $ProjectId)" `
        '--role=roles/secretmanager.secretAccessor' '--format=none'
}

Write-Host "`nSetup done. Next: .\deploy.ps1 -ProjectId $ProjectId"
