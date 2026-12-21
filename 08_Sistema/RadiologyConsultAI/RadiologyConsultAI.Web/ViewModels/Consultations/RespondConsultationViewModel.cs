using System.ComponentModel.DataAnnotations;

namespace RadiologyConsultAI.Web.ViewModels.Consultations;

public class RespondConsultationViewModel
{
    public int ConsultationId { get; set; }

    public int MedicalCaseId { get; set; }


    // =====================================================
    // RODOMA INFORMACIJA
    // =====================================================

    public string PatientCode { get; set; } = string.Empty;

    public string CaseTitle { get; set; } = string.Empty;

    public string RequestedByName { get; set; } = string.Empty;

    public string? ConsultantName { get; set; }

    public string? ConsultantSpecialty { get; set; }

    public string Question { get; set; } = string.Empty;


    // =====================================================
    // KONSULTANTO ATSAKYMAS
    // =====================================================

    [Display(Name = "Konsultanto atsakymas")]
    [Required(ErrorMessage = "Įrašykite konsultanto atsakymą.")]
    [StringLength(
        5000,
        ErrorMessage = "Atsakymas negali būti ilgesnis nei 5000 simbolių."
    )]
    public string Response { get; set; } = string.Empty;


    [Display(Name = "Rekomendacija")]
    [StringLength(
        3000,
        ErrorMessage = "Rekomendacija negali būti ilgesnė nei 3000 simbolių."
    )]
    public string? Recommendation { get; set; }
}