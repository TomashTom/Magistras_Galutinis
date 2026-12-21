namespace RadiologyConsultAI.Domain.Entities;

public class MedicalImage
{
    public int Id { get; set; }

    // Atvejis, kuriam priklauso šis vaizdas
    public int MedicalCaseId { get; set; }

    public string OriginalFileName { get; set; } = string.Empty;

    public string StoredFileName { get; set; } = string.Empty;

    public string FilePath { get; set; } = string.Empty;

    public string ContentType { get; set; } = string.Empty;

    public DateTime UploadedAt { get; set; } = DateTime.UtcNow;

    public string UploadedByUserId { get; set; } = string.Empty;

    // Nurodo, kuris vaizdas bus naudojamas DI analizei
    public bool IsPrimaryForAI { get; set; }

    public MedicalCase MedicalCase { get; set; } = null!;
    // Vienas vaizdas gali būti analizuojamas kelis kartus
    public ICollection<AIAnalysis> AIAnalyses { get; set; } = new List<AIAnalysis>();
}