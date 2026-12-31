using System.Text.Json;

namespace RadiologyConsultAI.Application.AI;

public class AIAnalysisResult
{

    // FULL FUSION V6



    // Analysis identification

    public string? AnalysisId { get; set; }

    public string? DiagnosticMethod { get; set; }
    public double? DiagnosticScore { get; set; }
    public double? DiagnosticThreshold { get; set; }
    public bool? ScoreIsCalibrated { get; set; }

    public double? ClassifierControlScore { get; set; }
    public double? ClassifierControlThreshold { get; set; }
    public bool? ClassifierControlFractureDetected { get; set; }

    public int? FeatureCount { get; set; }
    public bool? ResearchOnly { get; set; }
    public string? SelectionType { get; set; }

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

    public Dictionary<string, double>?
        IndividualClassifierProbabilities { get; set; }

    // Detector MIX

    public bool? LocalizationAvailable { get; set; }

    public string? LocalizationEvidenceStatus { get; set; }

    public double? DetectionConfidence { get; set; }

    public int? DetectorCandidateCount { get; set; }

    public double[]? BoundingBox { get; set; }

    public string? BoundingBoxCoordinateFrame { get; set; }

    public JsonElement? DetectorConsensus { get; set; }

    // Anatomy MIX and zone fusion

    public bool? AnatomyAvailable { get; set; }

    public string? DetectedZone { get; set; }

    public string? ZoneEvidence { get; set; }

    public double? ZoneConfidence { get; set; }

    public double? ZoneMargin { get; set; }

    public Dictionary<string, double>? ZoneScores { get; set; }

    public double? FusionScore { get; set; }

    // Grad-CAM MIX

    public bool? GradCamAvailable { get; set; }

    public JsonElement? GradCamPoints { get; set; }

    public JsonElement? GradCamDetectorAgreement { get; set; }

    // Model versions and methods

    public string ModelVersion { get; set; } = string.Empty;

    public string? ClassifierMethod { get; set; }

    public string? DetectorMethod { get; set; }

    public string? AnatomyMethod { get; set; }

    public string? GradCamMethod { get; set; }

    public string? ZoneMethod { get; set; }

    // Performance

    public Dictionary<string, double>? Timing { get; set; }

    // Safety and limitations

    public bool? AutomaticDiagnosticOverride { get; set; }

    public bool? ClinicalValidationCompleted { get; set; }

    // Generated visualizations

    public string? GradCamPath { get; set; }

    public string? BoundingBoxPath { get; set; }

    public string? AnatomyMaskPath { get; set; }

    public string? CombinedResultPath { get; set; }
}
