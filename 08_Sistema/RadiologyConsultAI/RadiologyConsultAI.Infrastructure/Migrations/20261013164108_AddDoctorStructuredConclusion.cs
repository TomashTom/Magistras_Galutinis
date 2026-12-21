using System;
using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace RadiologyConsultAI.Infrastructure.Migrations
{
    /// <inheritdoc />
    public partial class AddDoctorStructuredConclusion : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.AddColumn<bool>(
                name: "ApprovedByDoctor",
                table: "FinalReports",
                type: "bit",
                nullable: false,
                defaultValue: false);

            migrationBuilder.AddColumn<DateTime>(
                name: "ApprovedByDoctorAt",
                table: "FinalReports",
                type: "datetime2",
                nullable: true);

            migrationBuilder.AddColumn<string>(
                name: "DoctorDetectedZone",
                table: "FinalReports",
                type: "nvarchar(50)",
                maxLength: 50,
                nullable: true);

            migrationBuilder.AddColumn<bool>(
                name: "DoctorFractureDetected",
                table: "FinalReports",
                type: "bit",
                nullable: true);

            migrationBuilder.AddColumn<bool>(
                name: "ReviewedByDoctor",
                table: "FinalReports",
                type: "bit",
                nullable: false,
                defaultValue: false);

            migrationBuilder.AddColumn<DateTime>(
                name: "ReviewedByDoctorAt",
                table: "FinalReports",
                type: "datetime2",
                nullable: true);
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropColumn(
                name: "ApprovedByDoctor",
                table: "FinalReports");

            migrationBuilder.DropColumn(
                name: "ApprovedByDoctorAt",
                table: "FinalReports");

            migrationBuilder.DropColumn(
                name: "DoctorDetectedZone",
                table: "FinalReports");

            migrationBuilder.DropColumn(
                name: "DoctorFractureDetected",
                table: "FinalReports");

            migrationBuilder.DropColumn(
                name: "ReviewedByDoctor",
                table: "FinalReports");

            migrationBuilder.DropColumn(
                name: "ReviewedByDoctorAt",
                table: "FinalReports");
        }
    }
}
