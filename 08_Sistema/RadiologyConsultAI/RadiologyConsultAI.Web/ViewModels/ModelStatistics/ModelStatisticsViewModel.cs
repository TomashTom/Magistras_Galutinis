using System;
using System.Collections.Generic;
using System.Linq;

namespace RadiologyConsultAI.Web.ViewModels.ModelStatistics;

/// <summary>
/// Modelių sprendimų SUTAPIMO, o ne klinikinio tikslumo analizė.
/// </summary>
public sealed class ModelStatisticsViewModel
{
    /// <summary>"latest" – po vieną naujausią analizę atvejui; "all" – visos analizės.</summary>
    public string Scope { get; set; } = "latest";

    public List<ModelComparisonRowViewModel> Rows { get; set; } = new();

    public int TotalAnalyses => Rows.Count;

    public int ComparableAnalyses => Rows.Count(x => x.HasComparison);

    public int MissingComparisonData => TotalAnalyses - ComparableAnalyses;

    public int BothDetected => Rows.Count(x => x.ComparisonCategory == "both-positive");

    public int NeitherDetected => Rows.Count(x => x.ComparisonCategory == "both-negative");

    public int DenseNetOnly => Rows.Count(x => x.ComparisonCategory == "dense-only");

    public int DetectorOnly => Rows.Count(x => x.ComparisonCategory == "detector-only");

    public int AgreementCount => BothDetected + NeitherDetected;

    public int DisagreementCount => DenseNetOnly + DetectorOnly;

    public int DataConsistencyWarnings => Rows.Count(x => x.HasInconsistentStoredDisagreement);

    public double AgreementPercentage => Percent(AgreementCount, ComparableAnalyses);

    public double DisagreementPercentage => Percent(DisagreementCount, ComparableAnalyses);

    public double BothDetectedPercentage => Percent(BothDetected, ComparableAnalyses);

    public double NeitherDetectedPercentage => Percent(NeitherDetected, ComparableAnalyses);

    public double DenseNetOnlyPercentage => Percent(DenseNetOnly, ComparableAnalyses);

    public double DetectorOnlyPercentage => Percent(DetectorOnly, ComparableAnalyses);

    private static double Percent(int count, int total) =>
        total == 0 ? 0.0 : 100.0 * count / total;
}

public sealed class ModelComparisonRowViewModel
{
    public int AnalysisId { get; set; }

    public int MedicalCaseId { get; set; }

    public int MedicalImageId { get; set; }

    public DateTime StartedAt { get; set; }

    public DateTime? CompletedAt { get; set; }

    public bool? ClassificationFractureDetected { get; set; }

    public bool? DetectorFractureDetected { get; set; }

    /// <summary>Originali saugota reikšmė. Palyginimas skaičiuojamas iš atskirų sprendimų.</summary>
    public bool? ModelDisagreement { get; set; }

    public double FractureProbability { get; set; }

    public double ClassificationThreshold { get; set; }

    public double? DetectionConfidence { get; set; }

    public string? DetectedZone { get; set; }

    public string ModelVersion { get; set; } = string.Empty;

    public DateTime AnalysisTime => CompletedAt ?? StartedAt;

    public bool HasComparison =>
        ClassificationFractureDetected.HasValue && DetectorFractureDetected.HasValue;

    public bool? CalculatedDisagreement => HasComparison
        ? ClassificationFractureDetected!.Value != DetectorFractureDetected!.Value
        : null;

    public bool HasInconsistentStoredDisagreement =>
        CalculatedDisagreement.HasValue &&
        ModelDisagreement.HasValue &&
        CalculatedDisagreement.Value != ModelDisagreement.Value;

    public string ComparisonCategory
    {
        get
        {
            if (!HasComparison) return "missing";
            if (ClassificationFractureDetected == true && DetectorFractureDetected == true)
                return "both-positive";
            if (ClassificationFractureDetected == false && DetectorFractureDetected == false)
                return "both-negative";
            if (ClassificationFractureDetected == true)
                return "dense-only";
            return "detector-only";
        }
    }

    public string ComparisonDescription => ComparisonCategory switch
    {
        "both-positive" => "Abu aptiko",
        "both-negative" => "Abu neaptiko",
        "dense-only" => "Tik DenseNet161",
        "detector-only" => "Tik Faster R-CNN",
        _ => "Nepakanka duomenų"
    };

    public static string DecisionLabel(bool? value) => value switch
    {
        true => "Aptiko",
        false => "Neaptiko",
        null => "Nežinoma"
    };
}
