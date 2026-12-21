using System.ComponentModel.DataAnnotations;

namespace RadiologyConsultAI.Domain.Entities;

public class FinalReport
{
    public int Id { get; set; }


    // =====================================================
    // TYRIMO ATVEJIS
    // =====================================================

    [Required]
    public int MedicalCaseId { get; set; }

    public MedicalCase MedicalCase { get; set; } = null!;


    // =====================================================
    // GALUTINIS GYDYTOJO APRAŠAS
    // =====================================================

    [Required]
    [MaxLength(8000)]
    public string ReportText { get; set; } = string.Empty;


    [Required]
    [MaxLength(150)]
    public string AuthorName { get; set; } = "Demo gydytojas";


    // =====================================================
    // STRUKTŪRIZUOTA GYDYTOJO IŠVADA
    // =====================================================

    /// <summary>
    /// Gydytojo galutinė išvada dėl lūžio.
    /// true = lūžis yra
    /// false = lūžio nėra
    /// null = nenurodyta
    /// </summary>
    public bool? DoctorFractureDetected { get; set; }


    /// <summary>
    /// Gydytojo nustatyta anatominė zona:
    /// Proximal / Shaft / Distal / Undetermined
    /// </summary>
    [MaxLength(50)]
    public string? DoctorDetectedZone { get; set; }


    // =====================================================
    // GYDYTOJO PERŽIŪRA / PATVIRTINIMAS
    // =====================================================

    public bool ReviewedByDoctor { get; set; } = false;

    public DateTime? ReviewedByDoctorAt { get; set; }


    public bool ApprovedByDoctor { get; set; } = false;

    public DateTime? ApprovedByDoctorAt { get; set; }


    // =====================================================
    // DATOS
    // =====================================================

    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;

    public DateTime? UpdatedAt { get; set; }


    // =====================================================
    // E. SVEIKATOS PATEIKIMO IMITACIJA
    // =====================================================

    public bool SubmittedToESveikata { get; set; } = false;

    public DateTime? SubmittedToESveikataAt { get; set; }


    [MaxLength(100)]
    public string? ESveikataReferenceNumber { get; set; }
}