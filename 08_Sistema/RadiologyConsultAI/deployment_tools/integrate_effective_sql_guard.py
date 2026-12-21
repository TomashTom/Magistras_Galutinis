import json
import hashlib
import shutil
import subprocess

from pathlib import Path
from datetime import datetime

APP = Path.cwd().resolve()
TOOLS = APP / "deployment_tools"
WEB = APP / "RadiologyConsultAI.Web"

DOTNET = Path(
    r"C:\Program Files\dotnet\dotnet.exe"
)

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def replace_once(source, old, new, name):

    require(
        source.count(old) == 1,
        f"Unexpected integration point: {name}"
    )

    return source.replace(old, new, 1)


print("=" * 65)
print("11.93.9.6.3.3.2 - EFFECTIVE SQL CONFIGURATION GUARD")
print("=" * 65)

print("\n[1] PREREQUISITES")

hardening = read_json(
    TOOLS / "shutdown_status_hardening_verification.json"
)

inventory = read_json(
    TOOLS / "production_integration_inventory.json"
)

state = read_json(
    APP / "system_runtime/system_processes.json"
)

require(
    hardening["status"] == "PASS",
    "Shutdown hardening verification failed."
)

require(
    state["status"] == "STOPPED",
    "System must be stopped."
)

require(
    sha256(APP / "Start_System.ps1").lower()
    == hardening["startup_sha256"].lower(),
    "Startup integrity mismatch."
)

require(
    sha256(APP / "Stop_System.ps1").lower()
    == hardening["updated_shutdown_sha256"].lower(),
    "Shutdown integrity mismatch."
)

program = WEB / "Program.cs"
project = WEB / "RadiologyConsultAI.Web.csproj"

original_hash = sha256(program)

require(
    original_hash.lower()
    == inventory["file_inventory"]["web_program"]["sha256"].lower(),
    "Program.cs integrity mismatch."
)

settings = WEB / "appsettings.json"
development = WEB / "appsettings.Development.json"

settings_hash = sha256(settings)
development_hash = sha256(development)
project_hash = sha256(project)

require(
    DOTNET.is_file(),
    ".NET executable not found."
)

print("Startup and shutdown integrity: PASS")
print("ASP.NET source integrity: PASS")
print("System state: STOPPED")

print("\n[2] BACKUP")

stamp = datetime.now().strftime(
    "%Y%m%d_%H%M%S_%f"
)

backup = (
    TOOLS / "backups" /
    f"effective_sql_guard_{stamp}"
)

backup.mkdir(parents=True, exist_ok=False)

shutil.copy2(
    program,
    backup / "Program.cs"
)

require(
    sha256(backup / "Program.cs") == original_hash,
    "Backup integrity mismatch."
)

print("Program.cs backup: PASS")

print("\n[3] EFFECTIVE CONNECTION STRING GUARD")

source = program.read_text(
    encoding="utf-8-sig"
)

old = "using System.Globalization;"

new = """using System.Globalization;
using Microsoft.Data.SqlClient;"""

updated = replace_once(
    source,
    old,
    new,
    "SQL provider import"
)

old = """builder.Services.AddDbContext<ApplicationDbContext>("""

new = """// Validate the effective connection string before any SQL connection.
const string expectedDatabase = "RadiologyConsultAI_FusionV6";

static bool IsAllowedSqlConfiguration(
    SqlConnectionStringBuilder configuration
)
{
    return string.Equals(
        configuration.DataSource.Trim(),
        ".",
        StringComparison.OrdinalIgnoreCase
    )
    && string.Equals(
        configuration.InitialCatalog,
        "RadiologyConsultAI_FusionV6",
        StringComparison.OrdinalIgnoreCase
    )
    && configuration.IntegratedSecurity
    && string.IsNullOrWhiteSpace(configuration.AttachDBFilename)
    && string.IsNullOrWhiteSpace(configuration.FailoverPartner)
    && string.IsNullOrWhiteSpace(configuration.UserID)
    && string.IsNullOrWhiteSpace(configuration.Password);
}

// Pure configuration checks: no SQL connections are opened.
var sqlConfigurationCases = new (string Value, bool Expected)[]
{
    (
        "Server=.;Database=RadiologyConsultAI_FusionV6;Trusted_Connection=True;",
        true
    ),
    (
        "Server=.;Database=RadiologyConsultAI;Trusted_Connection=True;",
        false
    ),
    (
        "Server=remote-server;Database=RadiologyConsultAI_FusionV6;Trusted_Connection=True;",
        false
    ),
    (
        "Server=.;Database=RadiologyConsultAI_FusionV6;Integrated Security=False;",
        false
    ),
    (
        "Server=.;Database=RadiologyConsultAI_FusionV6;Trusted_Connection=True;AttachDbFilename=test.mdf;",
        false
    ),
    (
        "Server=.;Database=RadiologyConsultAI_FusionV6;Trusted_Connection=True;Failover Partner=other;",
        false
    )
};

foreach (var testCase in sqlConfigurationCases)
{
    var testConfiguration =
        new SqlConnectionStringBuilder(testCase.Value);

    if (IsAllowedSqlConfiguration(testConfiguration) != testCase.Expected)
    {
        throw new InvalidOperationException(
            "SQL configuration guard control test failed."
        );
    }
}

var effectiveSqlConfiguration =
    new SqlConnectionStringBuilder(connectionString);

if (!IsAllowedSqlConfiguration(effectiveSqlConfiguration))
{
    throw new InvalidOperationException(
        "Effective SQL configuration is not allowed for the Fusion V6 system."
    );
}

Console.WriteLine(
    "[SYSTEM-INTEGRITY] SQL configuration control tests: 6/6 PASS"
);

Console.WriteLine(
    "[SYSTEM-INTEGRITY] Effective SQL configuration: PASS"
);

builder.Services.AddDbContext<ApplicationDbContext>("""

updated = replace_once(
    updated,
    old,
    new,
    "Effective SQL configuration"
)

print("Effective database restriction: IMPLEMENTED")
print("Local SQL server restriction: IMPLEMENTED")
print("Windows authentication restriction: IMPLEMENTED")
print("SQL configuration control cases: 6 PREPARED")

print("\n[4] ACTUAL DATABASE CONNECTION CHECK")

old = "builder.Build();"

new = """builder.Build();

// Verify the database actually used by the registered EF Core context.
using (var verificationScope = app.Services.CreateScope())
{
    var verificationDb =
        verificationScope.ServiceProvider
            .GetRequiredService<ApplicationDbContext>();

    var actualConnection =
        verificationDb.Database.GetDbConnection();

    var actualConfiguration =
        new SqlConnectionStringBuilder(
            actualConnection.ConnectionString
        );

    if (!IsAllowedSqlConfiguration(actualConfiguration))
    {
        throw new InvalidOperationException(
            "Registered EF Core SQL configuration is not allowed."
        );
    }

    verificationDb.Database.OpenConnection();

    try
    {
        using var verificationCommand =
            actualConnection.CreateCommand();

        verificationCommand.CommandText = "SELECT DB_NAME()";
        verificationCommand.CommandTimeout = 10;

        var actualDatabase =
            Convert.ToString(
                verificationCommand.ExecuteScalar(),
                CultureInfo.InvariantCulture
            );

        if (!string.Equals(
            actualDatabase,
            expectedDatabase,
            StringComparison.OrdinalIgnoreCase
        ))
        {
            throw new InvalidOperationException(
                "Actual SQL database does not match the Fusion V6 database."
            );
        }

        Console.WriteLine(
            "[SYSTEM-INTEGRITY] Actual SQL database: "
            + actualDatabase
        );

        Console.WriteLine(
            "[SYSTEM-INTEGRITY] EF Core SQL connection: PASS"
        );
    }
    finally
    {
        verificationDb.Database.CloseConnection();
    }
}
"""

updated = replace_once(
    updated,
    old,
    new,
    "Actual SQL connection verification"
)

require(
    updated.count('"http://127.0.0.1:8000"')
    == source.count('"http://127.0.0.1:8000"'),
    "Unexpected FastAPI address modification."
)

print("Actual EF Core connection check: IMPLEMENTED")
print("Read-only database verification: IMPLEMENTED")
print("FastAPI configuration: UNCHANGED")
print("Connection string logging: DISABLED")

print("\n[5] APPLY AND BUILD")

require(
    sha256(program) == original_hash,
    "Program.cs changed before integration."
)

build_log = (
    TOOLS /
    f"effective_sql_guard_build_{stamp}.log"
)

try:

    program.write_text(
        updated,
        encoding="utf-8-sig"
    )

    require(
        program.read_text(encoding="utf-8-sig") == updated,
        "Program.cs write verification failed."
    )

    result = subprocess.run(
        [
            str(DOTNET),
            "build",
            str(project),
            "/p:CustomAfterMicrosoftCommonTargets=",
            "/p:CustomBeforeMicrosoftCommonTargets=",
            "--verbosity", "quiet",
            "--nologo"
        ],
        cwd=APP,
        capture_output=True,
        text=True,
        errors="replace"
    )

    build_log.write_text(
        result.stdout + "\n" + result.stderr,
        encoding="utf-8"
    )

    if result.returncode != 0:

        print(
            "\n".join(
                (result.stdout + result.stderr)
                .splitlines()[-20:]
            )
        )

        raise RuntimeError("ASP.NET build failed.")

    require(
        sha256(settings) == settings_hash,
        "Unexpected appsettings.json modification."
    )

    require(
        sha256(development) == development_hash,
        "Unexpected development settings modification."
    )

    require(
        sha256(project) == project_hash,
        "Unexpected project dependency modification."
    )

except BaseException:

    shutil.copy2(
        backup / "Program.cs",
        program
    )

    print("Original Program.cs restored.")
    raise

print("ASP.NET build: PASS")
print("Program.cs: UPDATED")
print("Configuration files: UNCHANGED")
print("Project dependencies: UNCHANGED")

print("\n[6] VERIFICATION REPORT")

report = {
    "status": "PASS",
    "completed_at": datetime.now().isoformat(),
    "application_root": str(APP),
    "backup_directory": str(backup),

    "original_program_sha256": original_hash,
    "updated_program_sha256": sha256(program),
    "appsettings_sha256": settings_hash,
    "development_settings_sha256": development_hash,
    "project_sha256": project_hash,

    "expected_sql_server": ".",
    "expected_database": "RadiologyConsultAI_FusionV6",
    "expected_authentication": "WINDOWS_INTEGRATED",
    "expected_fastapi_address": "http://127.0.0.1:8000",

    "effective_sql_configuration_guard_implemented": True,
    "registered_ef_core_configuration_guard_implemented": True,
    "actual_database_check_implemented": True,
    "sql_configuration_control_cases_prepared": 6,
    "sql_configuration_control_tests_runtime_verified": False,

    "database_verification_query": "SELECT DB_NAME()",
    "database_write_operations_added": False,
    "connection_string_logging_added": False,
    "public_diagnostic_endpoint_added": False,
    "new_dependencies_added": False,

    "aspnet_build_passed": True,
    "build_log": str(build_log),

    "effective_sql_configuration_runtime_verified": False,
    "actual_database_runtime_verified": False,
    "integrated_fastapi_runtime_verified": False,
    "full_system_independence_verified": False
}

output = (
    TOOLS /
    "effective_sql_configuration_guard_verification.json"
)

output.write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("Verification report: SAVED")

print("\n" + "=" * 65)
print("Effective SQL configuration guard: IMPLEMENTED")
print("ASP.NET build: PASS")
print("SQL control cases prepared: 6")
print("Runtime verification: PENDING")
print("Report:", output.name)
print("STATUS: PASS")
print("=" * 65)
