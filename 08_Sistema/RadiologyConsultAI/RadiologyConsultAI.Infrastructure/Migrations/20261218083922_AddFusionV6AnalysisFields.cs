using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace RadiologyConsultAI.Infrastructure.Migrations
{
    /// <inheritdoc />
    public partial class AddFusionV6AnalysisFields : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.AddColumn<bool>(
                name: "AnatomyAvailable",
                table: "AIAnalyses",
                type: "bit",
                nullable: true);

            migrationBuilder.AddColumn<string>(
                name: "AnatomyMethod",
                table: "AIAnalyses",
                type: "nvarchar(max)",
                nullable: true);

            migrationBuilder.AddColumn<bool>(
                name: "AutomaticDiagnosticOverride",
                table: "AIAnalyses",
                type: "bit",
                nullable: true);

            migrationBuilder.AddColumn<double>(
                name: "ClassificationMargin",
                table: "AIAnalyses",
                type: "float",
                nullable: true);

            migrationBuilder.AddColumn<string>(
                name: "ClassifierMethod",
                table: "AIAnalyses",
                type: "nvarchar(max)",
                nullable: true);

            migrationBuilder.AddColumn<bool>(
                name: "ClinicalValidationCompleted",
                table: "AIAnalyses",
                type: "bit",
                nullable: true);

            migrationBuilder.AddColumn<int>(
                name: "DetectorCandidateCount",
                table: "AIAnalyses",
                type: "int",
                nullable: true);

            migrationBuilder.AddColumn<string>(
                name: "DetectorMethod",
                table: "AIAnalyses",
                type: "nvarchar(max)",
                nullable: true);

            migrationBuilder.AddColumn<string>(
                name: "ExternalAnalysisId",
                table: "AIAnalyses",
                type: "nvarchar(max)",
                nullable: true);

            migrationBuilder.AddColumn<string>(
                name: "FusionDetailsJson",
                table: "AIAnalyses",
                type: "nvarchar(max)",
                nullable: true);

            migrationBuilder.AddColumn<bool>(
                name: "GradCamAvailable",
                table: "AIAnalyses",
                type: "bit",
                nullable: true);

            migrationBuilder.AddColumn<string>(
                name: "GradCamMethod",
                table: "AIAnalyses",
                type: "nvarchar(max)",
                nullable: true);

            migrationBuilder.AddColumn<bool>(
                name: "LocalizationAvailable",
                table: "AIAnalyses",
                type: "bit",
                nullable: true);

            migrationBuilder.AddColumn<string>(
                name: "LocalizationEvidenceStatus",
                table: "AIAnalyses",
                type: "nvarchar(max)",
                nullable: true);

            migrationBuilder.AddColumn<double>(
                name: "ModelDisagreementScore",
                table: "AIAnalyses",
                type: "float",
                nullable: true);

            migrationBuilder.AddColumn<double>(
                name: "TotalInferenceMs",
                table: "AIAnalyses",
                type: "float",
                nullable: true);

            migrationBuilder.AddColumn<double>(
                name: "ZoneConfidence",
                table: "AIAnalyses",
                type: "float",
                nullable: true);

            migrationBuilder.AddColumn<string>(
                name: "ZoneEvidence",
                table: "AIAnalyses",
                type: "nvarchar(max)",
                nullable: true);

            migrationBuilder.AddColumn<double>(
                name: "ZoneMargin",
                table: "AIAnalyses",
                type: "float",
                nullable: true);

            migrationBuilder.AddColumn<string>(
                name: "ZoneMethod",
                table: "AIAnalyses",
                type: "nvarchar(max)",
                nullable: true);
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropColumn(
                name: "AnatomyAvailable",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "AnatomyMethod",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "AutomaticDiagnosticOverride",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "ClassificationMargin",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "ClassifierMethod",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "ClinicalValidationCompleted",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "DetectorCandidateCount",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "DetectorMethod",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "ExternalAnalysisId",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "FusionDetailsJson",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "GradCamAvailable",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "GradCamMethod",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "LocalizationAvailable",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "LocalizationEvidenceStatus",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "ModelDisagreementScore",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "TotalInferenceMs",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "ZoneConfidence",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "ZoneEvidence",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "ZoneMargin",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "ZoneMethod",
                table: "AIAnalyses");
        }
    }
}
