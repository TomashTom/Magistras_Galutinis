namespace RadiologyConsultAI.Domain.Entities;

public class AIAnalysisArtifact
{
    public int Id { get; set; }

    public int AIAnalysisId { get; set; }

    // Pvz. GradCam, BoundingBox, AnatomyMask arba CombinedResult
    public string ArtifactType { get; set; } = string.Empty;

    // Kelias iki sugeneruoto vaizdo
    public string FilePath { get; set; } = string.Empty;

    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;

    public AIAnalysis AIAnalysis { get; set; } = null!;
}