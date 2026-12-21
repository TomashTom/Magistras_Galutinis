using System;
using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace RadiologyConsultAI.Infrastructure.Migrations
{
    /// <inheritdoc />
    public partial class AddAIAnalysisArtifacts : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.CreateTable(
                name: "AIAnalysisArtifacts",
                columns: table => new
                {
                    Id = table.Column<int>(type: "int", nullable: false)
                        .Annotation("SqlServer:Identity", "1, 1"),
                    AIAnalysisId = table.Column<int>(type: "int", nullable: false),
                    ArtifactType = table.Column<string>(type: "nvarchar(max)", nullable: false),
                    FilePath = table.Column<string>(type: "nvarchar(max)", nullable: false),
                    CreatedAt = table.Column<DateTime>(type: "datetime2", nullable: false)
                },
                constraints: table =>
                {
                    table.PrimaryKey("PK_AIAnalysisArtifacts", x => x.Id);
                    table.ForeignKey(
                        name: "FK_AIAnalysisArtifacts_AIAnalyses_AIAnalysisId",
                        column: x => x.AIAnalysisId,
                        principalTable: "AIAnalyses",
                        principalColumn: "Id",
                        onDelete: ReferentialAction.Cascade);
                });

            migrationBuilder.CreateIndex(
                name: "IX_AIAnalysisArtifacts_AIAnalysisId",
                table: "AIAnalysisArtifacts",
                column: "AIAnalysisId");
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropTable(
                name: "AIAnalysisArtifacts");
        }
    }
}
