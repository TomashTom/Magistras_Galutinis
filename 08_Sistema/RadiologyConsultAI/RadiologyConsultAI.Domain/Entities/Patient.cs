using System;
using System.Collections.Generic;

namespace RadiologyConsultAI.Domain.Entities;

public class Patient
{
    public int Id { get; set; }

    // Unikalus sistemos sugeneruotas paciento kodas.
    public string PatientCode { get; set; } = string.Empty;

    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;

    // Vienas pacientas gali tureti daug medicininiu atveju.
    public ICollection<MedicalCase> MedicalCases { get; set; }
        = new List<MedicalCase>();
}
