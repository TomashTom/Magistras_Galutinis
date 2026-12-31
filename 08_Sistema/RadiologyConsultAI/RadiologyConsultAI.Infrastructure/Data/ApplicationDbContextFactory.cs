using System;
using Microsoft.Data.SqlClient;
using Microsoft.EntityFrameworkCore;
using Microsoft.EntityFrameworkCore.Design;

namespace RadiologyConsultAI.Infrastructure.Data;

public sealed class ApplicationDbContextFactory
    : IDesignTimeDbContextFactory<ApplicationDbContext>
{
    public ApplicationDbContext CreateDbContext(string[] args)
    {
        var connectionString =
            Environment.GetEnvironmentVariable(
                "ConnectionStrings__DefaultConnection"
            );

        if (string.IsNullOrWhiteSpace(connectionString))
        {
            throw new InvalidOperationException(
                "An explicit database connection is required for migrations."
            );
        }

        var configuration =
            new SqlConnectionStringBuilder(connectionString);

        var allowedServer = string.Equals(
            configuration.DataSource.Trim(),
            ".",
            StringComparison.OrdinalIgnoreCase
        );

        var allowedDatabase =
            string.Equals(
                configuration.InitialCatalog,
                "RadiologyConsultAI_FusionV6",
                StringComparison.OrdinalIgnoreCase
            )
            ||
            string.Equals(
                configuration.InitialCatalog,
                "RadiologyConsultAI_FusionV6_Clean",
                StringComparison.OrdinalIgnoreCase
            )
            ||
            string.Equals(
                configuration.InitialCatalog,
                "RadiologyConsultAI_FusionV7",
                StringComparison.OrdinalIgnoreCase
            )
            ||
            string.Equals(
                configuration.InitialCatalog,
                "RadiologyConsultAI_FusionV7_Clean",
                StringComparison.OrdinalIgnoreCase
            );

        var allowedConfiguration =
            allowedServer
            && allowedDatabase
            && configuration.IntegratedSecurity
            && string.IsNullOrWhiteSpace(configuration.AttachDBFilename)
            && string.IsNullOrWhiteSpace(configuration.FailoverPartner)
            && string.IsNullOrWhiteSpace(configuration.UserID)
            && string.IsNullOrWhiteSpace(configuration.Password);

        if (!allowedConfiguration)
        {
            throw new InvalidOperationException(
                "Database migration configuration is not allowed."
            );
        }

        var options =
            new DbContextOptionsBuilder<ApplicationDbContext>()
                .UseSqlServer(configuration.ConnectionString)
                .Options;

        Console.WriteLine(
            "[DATABASE-FACTORY] Migration configuration: PASS"
        );

        return new ApplicationDbContext(options);
    }
}
