using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace RadiologyConsultAI.Infrastructure.Migrations
{
    /// <inheritdoc />
    public partial class AddModelComparisonFields : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.AddColumn<bool>(
                name: "ClassificationFractureDetected",
                table: "AIAnalyses",
                type: "bit",
                nullable: true);

            migrationBuilder.AddColumn<bool>(
                name: "DetectorFractureDetected",
                table: "AIAnalyses",
                type: "bit",
                nullable: true);

            migrationBuilder.AddColumn<bool>(
                name: "ModelDisagreement",
                table: "AIAnalyses",
                type: "bit",
                nullable: true);
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropColumn(
                name: "ClassificationFractureDetected",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "DetectorFractureDetected",
                table: "AIAnalyses");

            migrationBuilder.DropColumn(
                name: "ModelDisagreement",
                table: "AIAnalyses");
        }
    }
}
