using System.ComponentModel.DataAnnotations;

namespace RadiologyConsultAI.Domain.Entities;

public class CaseAuditEvent
{
    public int Id { get; set; }


    // =====================================================
    // ATVEJIS
    // =====================================================

    [Required]
    public int MedicalCaseId { get; set; }

    public MedicalCase MedicalCase { get; set; } = null!;


    // =====================================================
    // ĮVYKIO INFORMACIJA
    // =====================================================

    /// <summary>
    /// Sisteminė įvykio reikšmė, pvz.:
    /// CaseCreated
    /// AIAnalysisCompleted
    /// FinalReportSaved
    /// DoctorReviewed
    /// DoctorApproved
    /// SubmittedToESveikata
    /// </summary>
    [Required]
    [MaxLength(100)]
    public string EventType { get; set; } = string.Empty;


    /// <summary>
    /// Įvykio šaltinis:
    /// System / AI / Doctor / ESveikata
    /// </summary>
    [Required]
    [MaxLength(50)]
    public string Source { get; set; } = "System";


    /// <summary>
    /// Kas atliko veiksmą.
    /// Pvz. Demo gydytojas, AI sistema, Sistema.
    /// </summary>
    [MaxLength(150)]
    public string? ActorName { get; set; }


    /// <summary>
    /// Žmogui suprantamas įvykio pavadinimas.
    /// Pvz. "Galutinis aprašas patvirtintas gydytojo".
    /// </summary>
    [Required]
    [MaxLength(300)]
    public string Summary { get; set; } = string.Empty;


    /// <summary>
    /// Papildoma tekstinė informacija.
    /// Pvz. DI rezultatas, zona, gydytojo pasirinkimas.
    /// </summary>
    [MaxLength(2000)]
    public string? Details { get; set; }


    // =====================================================
    // PAPILDOMOS STRUKTŪRIZUOTOS REIKŠMĖS
    // =====================================================

    /// <summary>
    /// Lūžio būsena konkretaus įvykio metu.
    /// true / false / null.
    /// </summary>
    public bool? FractureDetected { get; set; }


    /// <summary>
    /// Anatominė zona:
    /// Proximal / Shaft / Distal / Undetermined.
    /// </summary>
    [MaxLength(50)]
    public string? DetectedZone { get; set; }


    /// <summary>
    /// Tikimybė arba confidence, jei aktualu.
    /// </summary>
    public double? Confidence { get; set; }


    // =====================================================
    // LAIKAS
    // =====================================================

    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
}