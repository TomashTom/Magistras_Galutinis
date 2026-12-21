// using System.ComponentModel.DataAnnotations;
// using RadiologyConsultAI.Domain.Enums;
// using Microsoft.AspNetCore.Http;

// namespace RadiologyConsultAI.Web.ViewModels.Cases;

// public class EditMedicalCaseViewModel
// {
//     public int Id { get; set; }

//     [Required(ErrorMessage = "Įveskite paciento arba tyrimo kodą.")]
//     [StringLength(50, ErrorMessage = "Kodas negali viršyti 50 simbolių.")]
//     public string PatientCode { get; set; } = string.Empty;

//     [Required(ErrorMessage = "Įveskite tyrimo pavadinimą.")]
//     [StringLength(150, ErrorMessage = "Pavadinimas negali viršyti 150 simbolių.")]
//     public string Title { get; set; } = string.Empty;

//     [StringLength(2000, ErrorMessage = "Aprašymas negali viršyti 2000 simbolių.")]
//     public string? Description { get; set; }

//     [Required(ErrorMessage = "Pasirinkite tyrimo tipą.")]
//     public StudyType StudyType { get; set; }

//     // Informacinis laukas, serveris tikrina tikrą DB būseną.
//     public bool HasAIAnalysis { get; set; }
//     // ================================================
//     // X-RAY IMAGE
//     // ================================================

//     // Dabartinės rentgenogramos kelias
//     public string? CurrentImagePath { get; set; }

//     // Dabartinės rentgenogramos pavadinimas
//     public string? CurrentImageFileName { get; set; }

//     // Nauja rentgenograma
//     public IFormFile? NewImageFile { get; set; }
// }


// v2
using System.ComponentModel.DataAnnotations;
using Microsoft.AspNetCore.Http;
using RadiologyConsultAI.Domain.Enums;

namespace RadiologyConsultAI.Web.ViewModels.Cases;

public class EditMedicalCaseViewModel
{
    // ================================================
    // CASE
    // ================================================

    public int Id { get; set; }

    // Naudojamas tik senų atvejų suderinamumui.
    public string? PatientCode { get; set; }

    [Required(ErrorMessage = "Pasirinkite pacientą iš registro.")]
    [Display(Name = "Pacientas")]
    public int? PatientId { get; set; }


    [Required(
        ErrorMessage = "Įveskite tyrimo pavadinimą."
    )]
    [StringLength(
        150,
        ErrorMessage = "Pavadinimas negali viršyti 150 simbolių."
    )]
    public string Title { get; set; }
        = string.Empty;


    [StringLength(
        2000,
        ErrorMessage = "Aprašymas negali viršyti 2000 simbolių."
    )]
    public string? Description { get; set; }


    [Required(
        ErrorMessage = "Pasirinkite tyrimo tipą."
    )]
    public StudyType StudyType { get; set; }


    // ================================================
    // AI
    // ================================================

    public bool HasAIAnalysis { get; set; }


    // ================================================
    // CURRENT X-RAY
    // ================================================

    public string? CurrentImagePath { get; set; }

    public string? CurrentImageFileName { get; set; }


    // ================================================
    // NEW X-RAY
    // ================================================

    public IFormFile? NewImageFile { get; set; }


    // ================================================
    // IMAGE REPLACEMENT PERMISSIONS
    // ================================================

    public bool CanReplaceImage { get; set; }

    public string? ImageReplaceBlockReason { get; set; }
}