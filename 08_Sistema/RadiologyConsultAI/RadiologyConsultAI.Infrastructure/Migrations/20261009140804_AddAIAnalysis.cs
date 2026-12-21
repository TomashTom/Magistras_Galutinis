using System;
using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace RadiologyConsultAI.Infrastructure.Migrations
{
    /// <inheritdoc />
    public partial class AddAIAnalysis : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.CreateTable(
                name: "AIAnalyses",
                columns: table => new
                {
                    Id = table.Column<int>(type: "int", nullable: false)
                        .Annotation("SqlServer:Identity", "1, 1"),
                    MedicalCaseId = table.Column<int>(type: "int", nullable: false),
                    MedicalImageId = table.Column<int>(type: "int", nullable: false),
                    FractureDetected = table.Column<bool>(type: "bit", nullable: false),
                    FractureProbability = table.Column<double>(type: "float", nullable: false),
                    ClassificationThreshold = table.Column<double>(type: "float", nullable: false),
                    DetectedZone = table.Column<string>(type: "nvarchar(max)", nullable: true),
                    DetectionConfidence = table.Column<double>(type: "float", nullable: true),
                    FusionScore = table.Column<double>(type: "float", nullable: true),
                    ModelVersion = table.Column<string>(type: "nvarchar(max)", nullable: false),
                    StartedAt = table.Column<DateTime>(type: "datetime2", nullable: false),
                    CompletedAt = table.Column<DateTime>(type: "datetime2", nullable: true),
                    Status = table.Column<string>(type: "nvarchar(max)", nullable: false),
                    ErrorMessage = table.Column<string>(type: "nvarchar(max)", nullable: true)
                },
                constraints: table =>
                {
                    table.PrimaryKey("PK_AIAnalyses", x => x.Id);
                    table.ForeignKey(
                        name: "FK_AIAnalyses_MedicalCases_MedicalCaseId",
                        column: x => x.MedicalCaseId,
                        principalTable: "MedicalCases",
                        principalColumn: "Id",
                        onDelete: ReferentialAction.Cascade);
                    table.ForeignKey(
                        name: "FK_AIAnalyses_MedicalImages_MedicalImageId",
                        column: x => x.MedicalImageId,
                        principalTable: "MedicalImages",
                        principalColumn: "Id",
                        onDelete: ReferentialAction.Restrict);
                });

            migrationBuilder.CreateIndex(
                name: "IX_AIAnalyses_MedicalCaseId",
                table: "AIAnalyses",
                column: "MedicalCaseId");

            migrationBuilder.CreateIndex(
                name: "IX_AIAnalyses_MedicalImageId",
                table: "AIAnalyses",
                column: "MedicalImageId");
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropTable(
                name: "AIAnalyses");
        }
    }
}
