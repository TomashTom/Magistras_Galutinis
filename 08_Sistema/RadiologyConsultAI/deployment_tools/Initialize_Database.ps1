param(
    [string]$Server = ".",

    [string]$Database = "RadiologyConsultAI_FusionV6",

    [switch]$AllowExisting
)

$ErrorActionPreference = "Stop"

$App = Split-Path $PSScriptRoot -Parent

$Infrastructure = Join-Path $App `
    "RadiologyConsultAI.Infrastructure\RadiologyConsultAI.Infrastructure.csproj"

$Web = Join-Path $App `
    "RadiologyConsultAI.Web\RadiologyConsultAI.Web.csproj"

if ($Database -notin @("RadiologyConsultAI_FusionV6", "RadiologyConsultAI_FusionV6_Clean", "RadiologyConsultAI_FusionV7", "RadiologyConsultAI_FusionV7_Clean")) {
    throw "Invalid or unsupported database name."
}

if ($Server -ne ".") {
    throw "Invalid SQL Server name."
}

foreach ($Project in @($Infrastructure, $Web)) {
    if (-not (Test-Path $Project -PathType Leaf)) {
        throw "Required project missing: $Project"
    }
}

if (-not (Get-Command sqlcmd -ErrorAction SilentlyContinue)) {
    throw "SQLCMD is required."
}

dotnet ef --version

if ($LASTEXITCODE -ne 0) {
    throw "Entity Framework CLI is required."
}

$Exists = @(
    sqlcmd -S $Server -E -C -b -h -1 -W -Q `
        "SET NOCOUNT ON; SELECT COUNT(*) FROM sys.databases WHERE name = N'$Database';"
)

if ($LASTEXITCODE -ne 0) {
    throw "SQL Server connection failed."
}

$ExistsValue = ($Exists -join "").Trim()

if ($ExistsValue -notin @("0", "1")) {
    throw "Unexpected database existence check result."
}

if (($ExistsValue -eq "1") -and (-not $AllowExisting)) {

    $MigrationDirectory = Join-Path $App `
        "RadiologyConsultAI.Infrastructure\Migrations"

    $Expected = @(
        Get-ChildItem $MigrationDirectory -File -Filter "*.cs" |
        Where-Object {
            $_.Name -match "^\d{14}_.+\.cs$" -and
            $_.Name -notlike "*.Designer.cs"
        } |
        ForEach-Object { $_.BaseName } |
        Sort-Object
    )

    $Applied = @(
        sqlcmd -S $Server -E -C -b -d $Database -h -1 -W -Q `
            "SET NOCOUNT ON; SELECT MigrationId FROM dbo.__EFMigrationsHistory ORDER BY MigrationId;" |
        ForEach-Object { $_.Trim() } |
        Where-Object { $_ -ne "" }
    )

    if ($LASTEXITCODE -ne 0) {
        throw "Existing database verification failed."
    }

    if ($Expected.Count -eq 0) {
        throw "Source migrations missing."
    }

    if (@(Compare-Object $Expected $Applied).Count -gt 0) {
        throw "Existing database migration history differs. Manual review required."
    }

    Write-Host "Existing database migration history: EXACT MATCH"
    Write-Host "Existing database modified: NO"
    Write-Host "STATUS: DATABASE_ALREADY_INITIALIZED"
    return
}

$Connection = "Server=$Server;Database=$Database;Trusted_Connection=True;TrustServerCertificate=True;"

$PreviousConnection = $env:ConnectionStrings__DefaultConnection
$PreviousBuildFlag = $env:EnableProjectDataOnBuild

try {
    $env:ConnectionStrings__DefaultConnection = $Connection
    $env:EnableProjectDataOnBuild = "false"

    Write-Host "Target database: $Database"

    dotnet build $Web `
        -p:EnableProjectDataOnBuild=false `
        --verbosity quiet

    if ($LASTEXITCODE -ne 0) {
        throw "Application build failed."
    }

    dotnet ef database update `
        --project $Infrastructure `
        --startup-project $Web `
        --context ApplicationDbContext `
        --connection $Connection `
        --no-build

    if ($LASTEXITCODE -ne 0) {
        throw "Database migration failed."
    }

    sqlcmd -S $Server -E -C -b -d $Database -Q `
        "SET NOCOUNT ON; SELECT DB_NAME() AS DatabaseName; SELECT COUNT(*) AS AppliedMigrations FROM dbo.__EFMigrationsHistory; SELECT COUNT(*) AS ApplicationTables FROM sys.tables WHERE name <> '__EFMigrationsHistory';"

    if ($LASTEXITCODE -ne 0) {
        throw "Database schema verification failed."
    }

    Write-Host "STATUS: DATABASE_INITIALIZATION_PASS"
}
finally {
    $env:ConnectionStrings__DefaultConnection = $PreviousConnection
    $env:EnableProjectDataOnBuild = $PreviousBuildFlag
}
