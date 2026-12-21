using System.ComponentModel.DataAnnotations;

namespace RadiologyConsultAI.Web.ViewModels.Consultations;

public class CreateConsultationViewModel
{
    public int MedicalCaseId { get; set; }


    // =====================================================
    // CASE INFO
    // Rodoma formoje, bet naudotojas nekeičia
    // =====================================================

    public string PatientCode { get; set; } = string.Empty;

    public string CaseTitle { get; set; } = string.Empty;


    // =====================================================
    // CONSULTATION
    // =====================================================

    [Display(Name = "Konsultacijos prašo")]
    [Required(ErrorMessage = "Nurodykite konsultacijos prašantį gydytoją.")]
    [StringLength(150)]
    public string RequestedByName { get; set; } = string.Empty;


    [Display(Name = "Konsultantas")]
    [StringLength(150)]
    public string? ConsultantName { get; set; }


    [Display(Name = "Konsultanto specialybė")]
    [StringLength(150)]
    public string? ConsultantSpecialty { get; set; }


    [Display(Name = "Klausimas konsultantui")]
    [Required(ErrorMessage = "Įrašykite konsultacijos klausimą.")]
    [StringLength(
        3000,
        ErrorMessage = "Klausimas negali būti ilgesnis nei 3000 simbolių."
    )]
    public string Question { get; set; } = string.Empty;
}