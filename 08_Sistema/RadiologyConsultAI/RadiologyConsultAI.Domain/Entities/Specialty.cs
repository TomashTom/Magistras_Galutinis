namespace RadiologyConsultAI.Domain.Entities;

public class Specialty
{
    public int Id { get; set; }

    public string Name { get; set; } = string.Empty;

    // Vieną specialybę gali turėti keli gydytojai
    public ICollection<DoctorProfile> Doctors { get; set; } = new List<DoctorProfile>();
}
