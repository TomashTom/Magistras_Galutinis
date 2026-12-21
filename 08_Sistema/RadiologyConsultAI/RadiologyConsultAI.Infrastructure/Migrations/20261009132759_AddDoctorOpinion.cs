using System;
using Microsoft.EntityFrameworkCore.Migrations;

#nullable disable

namespace RadiologyConsultAI.Infrastructure.Migrations
{
    /// <inheritdoc />
    public partial class AddDoctorOpinion : Migration
    {
        /// <inheritdoc />
        protected override void Up(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.CreateTable(
                name: "DoctorOpinions",
                columns: table => new
                {
                    Id = table.Column<int>(type: "int", nullable: false)
                        .Annotation("SqlServer:Identity", "1, 1"),
                    MedicalCaseId = table.Column<int>(type: "int", nullable: false),
                    DoctorUserId = table.Column<string>(type: "nvarchar(max)", nullable: false),
                    OpinionText = table.Column<string>(type: "nvarchar(max)", nullable: false),
                    CreatedAt = table.Column<DateTime>(type: "datetime2", nullable: false),
                    UpdatedAt = table.Column<DateTime>(type: "datetime2", nullable: true)
                },
                constraints: table =>
                {
                    table.PrimaryKey("PK_DoctorOpinions", x => x.Id);
                    table.ForeignKey(
                        name: "FK_DoctorOpinions_MedicalCases_MedicalCaseId",
                        column: x => x.MedicalCaseId,
                        principalTable: "MedicalCases",
                        principalColumn: "Id",
                        onDelete: ReferentialAction.Cascade);
                });

            migrationBuilder.CreateIndex(
                name: "IX_DoctorOpinions_MedicalCaseId",
                table: "DoctorOpinions",
                column: "MedicalCaseId",
                unique: true);
        }

        /// <inheritdoc />
        protected override void Down(MigrationBuilder migrationBuilder)
        {
            migrationBuilder.DropTable(
                name: "DoctorOpinions");
        }
    }
}
