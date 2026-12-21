using System;
using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace RadiologyConsultAI.Infrastructure.Migrations
{
    /// <inheritdoc />
    public partial class AddESveikataSubmissionStatus : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.AddColumn<string>(
                name: "ESveikataReferenceNumber",
                table: "FinalReports",
                type: "nvarchar(100)",
                maxLength: 100,
                nullable: true);

            migrationBuilder.AddColumn<bool>(
                name: "SubmittedToESveikata",
                table: "FinalReports",
                type: "bit",
                nullable: false,
                defaultValue: false);

            migrationBuilder.AddColumn<DateTime>(
                name: "SubmittedToESveikataAt",
                table: "FinalReports",
                type: "datetime2",
                nullable: true);
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropColumn(
                name: "ESveikataReferenceNumber",
                table: "FinalReports");

            migrationBuilder.DropColumn(
                name: "SubmittedToESveikata",
                table: "FinalReports");

            migrationBuilder.DropColumn(
                name: "SubmittedToESveikataAt",
                table: "FinalReports");
        }
    }
}
