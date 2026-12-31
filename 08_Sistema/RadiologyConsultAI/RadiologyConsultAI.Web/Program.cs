using System.Globalization;
using Microsoft.Data.SqlClient;
using Microsoft.AspNetCore.Localization;
using Microsoft.AspNetCore.Builder;
using Microsoft.EntityFrameworkCore;
using QuestPDF.Infrastructure;
using RadiologyConsultAI.Application.AI;
using RadiologyConsultAI.Infrastructure.AI;
using RadiologyConsultAI.Infrastructure.Data;
using RadiologyConsultAI.Web.Services;


// ============================================================
// QUESTPDF LICENSE
// ============================================================

QuestPDF.Settings.License =
    LicenseType.Community;


// ============================================================
// BUILDER
// ============================================================

var builder =
    WebApplication.CreateBuilder(args);


// ============================================================
// DATABASE
// ============================================================

// Pasiimame duomenų bazės prisijungimą iš appsettings.json
var connectionString =
    builder.Configuration
        .GetConnectionString(
            "DefaultConnection"
        )
    ?? throw new InvalidOperationException(
        "Nerasta duomenų bazės prisijungimo eilutė 'DefaultConnection'."
    );


// Užregistruojame mūsų DbContext
// ir nurodome naudoti SQL Server
// Validate the effective connection string before any SQL connection.
static bool IsAllowedDatabase(string name)
{
    return name.Equals("RadiologyConsultAI_FusionV6", StringComparison.OrdinalIgnoreCase)
        || name.Equals("RadiologyConsultAI_FusionV6_Clean", StringComparison.OrdinalIgnoreCase)
        || name.Equals("RadiologyConsultAI_FusionV7", StringComparison.OrdinalIgnoreCase)
        || name.Equals("RadiologyConsultAI_FusionV7_Clean", StringComparison.OrdinalIgnoreCase);
}

static bool IsAllowedSqlConfiguration(
    SqlConnectionStringBuilder configuration
)
{
    return string.Equals(
        configuration.DataSource.Trim(),
        ".",
        StringComparison.OrdinalIgnoreCase
    )
    && IsAllowedDatabase(configuration.InitialCatalog)
    && configuration.IntegratedSecurity
    && string.IsNullOrWhiteSpace(configuration.AttachDBFilename)
    && string.IsNullOrWhiteSpace(configuration.FailoverPartner)
    && string.IsNullOrWhiteSpace(configuration.UserID)
    && string.IsNullOrWhiteSpace(configuration.Password);
}

// Pure configuration checks: no SQL connections are opened.
var sqlConfigurationCases = new (string Value, bool Expected)[]
{
    ("Server=.;Database=RadiologyConsultAI_FusionV6;Trusted_Connection=True;", true),
    ("Server=.;Database=RadiologyConsultAI_FusionV6_Clean;Trusted_Connection=True;", true),
    ("Server=.;Database=RadiologyConsultAI_FusionV7;Trusted_Connection=True;", true),

    (
        "Server=.;Database=RadiologyConsultAI_FusionV7_Clean;Trusted_Connection=True;",
        true
    ),
    (
        "Server=.;Database=RadiologyConsultAI;Trusted_Connection=True;",
        false
    ),
    (
        "Server=remote-server;Database=RadiologyConsultAI_FusionV7_Clean;Trusted_Connection=True;",
        false
    ),
    (
        "Server=.;Database=RadiologyConsultAI_FusionV7_Clean;Integrated Security=False;",
        false
    ),
    (
        "Server=.;Database=RadiologyConsultAI_FusionV7_Clean;Trusted_Connection=True;AttachDbFilename=test.mdf;",
        false
    ),
    (
        "Server=.;Database=RadiologyConsultAI_FusionV7_Clean;Trusted_Connection=True;Failover Partner=other;",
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

var expectedDatabase = effectiveSqlConfiguration.InitialCatalog;

var selectedDatabase =
    Environment.GetEnvironmentVariable("RADIOLOGYCONSULTAI_DATABASE");

if (!IsAllowedSqlConfiguration(effectiveSqlConfiguration)
    || (!string.IsNullOrWhiteSpace(selectedDatabase)
        && !string.Equals(
            effectiveSqlConfiguration.InitialCatalog,
            selectedDatabase,
            StringComparison.OrdinalIgnoreCase)))
{
    throw new InvalidOperationException(
        "Effective SQL configuration is not allowed."
    );
}

Console.WriteLine(
    "[SYSTEM-INTEGRITY] SQL configuration control tests: 9/9 PASS"
);

Console.WriteLine(
    "[SYSTEM-INTEGRITY] Effective SQL configuration: PASS"
);

builder.Services.AddDbContext<ApplicationDbContext>(
    options =>
        options.UseSqlServer(
            connectionString
        )
);


// ============================================================
// AI SERVICE
// ============================================================

builder.Services
    .AddHttpClient<
        IAIAnalysisService,
        AIAnalysisService
    >(
        client =>
        {
            client.BaseAddress =
                new Uri(
                    "http://127.0.0.1:8000"
                );

            client.Timeout =
                TimeSpan.FromMinutes(5);
        }
    );


// ============================================================
// APPLICATION SERVICES
// ============================================================

builder.Services.AddScoped<
    CaseAuditService
>();

builder.Services.AddScoped<
    FinalReportPdfService
>();


// ============================================================
// MVC
// ============================================================

builder.Services.AddLocalization(options =>
{
    options.ResourcesPath = "Resources";
});

builder.Services.Configure<RequestLocalizationOptions>(options =>
{
    var supportedCultures = new[]
    {
        new CultureInfo("lt-LT"),
        new CultureInfo("en-US")
    };

    options.DefaultRequestCulture =
        new RequestCulture("lt-LT");

    options.SupportedCultures = supportedCultures;
    options.SupportedUICultures = supportedCultures;

    options.RequestCultureProviders.Clear();

    options.RequestCultureProviders.Add(
        new CookieRequestCultureProvider()
    );

    options.ApplyCurrentCultureToResponseHeaders = true;
});

builder.Services
    .AddControllersWithViews()
    .AddViewLocalization()
    .AddDataAnnotationsLocalization();


// ============================================================
// APP
// ============================================================

var app =
    builder.Build();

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



// ============================================================
// ERROR HANDLING
// ============================================================

if (!app.Environment.IsDevelopment())
{
    app.UseExceptionHandler(
        "/Home/Error"
    );

    app.UseHsts();
}


// ============================================================
// PIPELINE
// ============================================================

app.UseHttpsRedirection();


// Leidžiame naudoti CSS,
// JavaScript, paveikslėlius
// ir kitus wwwroot failus
app.UseStaticFiles();


app.UseRequestLocalization();

app.UseRouting();


// Autentifikaciją prijungsime vėliau,
// kai užbaigsime minimalų Identity
app.UseAuthorization();


// ============================================================
// ROUTES
// ============================================================

app.MapControllerRoute(
    name: "default",
    pattern:
        "{controller=Home}/{action=Index}/{id?}"
);


// ============================================================
// RUN
// ============================================================

app.Run();
