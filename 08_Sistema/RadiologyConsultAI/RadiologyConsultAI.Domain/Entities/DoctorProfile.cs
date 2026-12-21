namespace RadiologyConsultAI.Domain.Entities;

public class DoctorProfile
{
    public int Id { get; set; }

    // Susieja gydytojo profilį su prisijungimo naudotoju
    public string UserId { get; set; } = string.Empty;

    public int SpecialtyId { get; set; }

    public string? LicenseNumber { get; set; }

    public string? Institution { get; set; }

    public string? Position { get; set; }

    // Gydytojas priklauso vienai specialybei
    public Specialty Specialty { get; set; } = null!;
}
