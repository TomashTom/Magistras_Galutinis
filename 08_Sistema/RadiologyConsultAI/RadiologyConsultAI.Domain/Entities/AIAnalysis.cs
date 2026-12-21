namespace RadiologyConsultAI.Domain.Entities;

public class AIAnalysis
{
    // Identifiers

    public int Id { get; set; }

    public int MedicalCaseId { get; set; }

    public int MedicalImageId { get; set; }

    public string? ExternalAnalysisId { get; set; }

    // Classification

    public bool FractureDetected { get; set; }

    public double FractureProbability { get; set; }

    public double ClassificationThreshold { get; set; }

    public double? ClassificationMargin { get; set; }

    // Legacy compatibility

    public bool? ClassificationFractureDetected { get; set; }

    public bool? DetectorFractureDetected { get; set; }

    public bool? ModelDisagreement { get; set; }

    // Classifier MIX

    public double? ModelDisagreementScore { get; set; }

    // Localization

    public bool? LocalizationAvailable { get; set; }

    public string? LocalizationEvidenceStatus { get; set; }

    public double? DetectionConfidence { get; set; }

    public int? DetectorCandidateCount { get; set; }

    // Anatomy and zone fusion

    public bool? AnatomyAvailable { get; set; }

    public string? DetectedZone { get; set; }

    public string? ZoneEvidence { get; set; }

    public double? ZoneConfidence { get; set; }

    public double? ZoneMargin { get; set; }

    public double? FusionScore { get; set; }

    // Grad-CAM

    public bool? GradCamAvailable { get; set; }

    // Model version and methods

    public string ModelVersion { get; set; } = string.Empty;

    public string? ClassifierMethod { get; set; }

    public string? DetectorMethod { get; set; }

    public string? AnatomyMethod { get; set; }

    public string? GradCamMethod { get; set; }

    public string? ZoneMethod { get; set; }

    // Performance

    public double? TotalInferenceMs { get; set; }

    // Safety and limitations

    public bool? AutomaticDiagnosticOverride { get; set; }

    public bool? ClinicalValidationCompleted { get; set; }

    // Complete structured Fusion V6 results

    public string? FusionDetailsJson { get; set; }

    // Analysis status

    public DateTime StartedAt { get; set; }

    public DateTime? CompletedAt { get; set; }

    public string Status { get; set; } = "Pending";

    public string? ErrorMessage { get; set; }

    // Navigation properties

    public MedicalCase MedicalCase { get; set; } = null!;

    public MedicalImage MedicalImage { get; set; } = null!;

    // Generated artifacts

    public ICollection<AIAnalysisArtifact> Artifacts { get; set; }
        = new List<AIAnalysisArtifact>();
}
