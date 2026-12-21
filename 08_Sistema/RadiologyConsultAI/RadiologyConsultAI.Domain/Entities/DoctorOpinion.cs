namespace RadiologyConsultAI.Domain.Entities;

public class DoctorOpinion
{
    public int Id { get; set; }

    public int MedicalCaseId { get; set; }

    // Gydytojas, kuris pateikė pirminę nuomonę
    public string DoctorUserId { get; set; } = string.Empty;

    public string OpinionText { get; set; } = string.Empty;

    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;

    public DateTime? UpdatedAt { get; set; }

    public MedicalCase MedicalCase { get; set; } = null!;
}