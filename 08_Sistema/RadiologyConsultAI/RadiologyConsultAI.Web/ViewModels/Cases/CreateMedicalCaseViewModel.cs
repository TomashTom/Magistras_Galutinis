using System.ComponentModel.DataAnnotations;
using Microsoft.AspNetCore.Http;
using RadiologyConsultAI.Domain.Enums;

namespace RadiologyConsultAI.Web.ViewModels.Cases;

public class CreateMedicalCaseViewModel
{
    [Required(ErrorMessage = "Pasirinkite rentgenogramos vaizdą.")]
    [Display(Name = "Rentgenogramos vaizdas")]
    public IFormFile? ImageFile { get; set; }

    // Suderinamumui su senais atvejais; reikšmę nustato serveris, ne forma.
    public string? PatientCode { get; set; }

    [Required(ErrorMessage = "Pasirinkite pacientą iš registro.")]
    [Display(Name = "Pacientas")]
    public int? PatientId { get; set; }

    [Required(ErrorMessage = "Įveskite atvejo pavadinimą.")]
    [StringLength(150)]
    [Display(Name = "Pavadinimas")]
    public string Title { get; set; } = string.Empty;

    [StringLength(1000)]
    [Display(Name = "Atvejo aprašymas")]
    public string? Description { get; set; }

    [Display(Name = "Tyrimo tipas")]
    public StudyType StudyType { get; set; } = StudyType.XRay;

    [StringLength(3000)]
    [Display(Name = "Pirminė gydytojo nuomonė")]
    public string? InitialOpinion { get; set; }
}