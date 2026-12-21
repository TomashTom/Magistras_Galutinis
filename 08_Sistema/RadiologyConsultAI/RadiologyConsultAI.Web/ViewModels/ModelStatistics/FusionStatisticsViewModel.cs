using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;

namespace RadiologyConsultAI.Web.ViewModels.ModelStatistics;

public sealed class FusionStatisticsViewModel
{
    public string Scope { get; set; } = "latest";
    public List<FusionStatisticsRow> Rows { get; set; } = new();
    public int ExcludedLegacyAnalyses { get; set; }

    public int Total => Rows.Count;

    public int Positive => Rows.Count(x => x.FractureDetected);

    public int Negative => Total - Positive;

    public int KnownDisagreement =>
        Rows.Count(x => x.Disagreement.HasValue);

    public int DisagreementCount =>
        Rows.Count(x => x.Disagreement > 0);

    public int UnanimousCount =>
        Rows.Count(x => x.Disagreement == 0);

    public int KnownMargin =>
        Rows.Count(x => x.Margin.HasValue);

    public int NearThreshold =>
        Rows.Count(x => x.Margin.HasValue &&
                        Math.Abs(x.Margin.Value) <= 0.05);

    public int LocalizationKnown =>
        Rows.Count(x => x.LocalizationAvailable.HasValue);

    public int Localized =>
        Rows.Count(x => x.LocalizationAvailable == true);

    public int AnatomyKnown =>
        Rows.Count(x => x.AnatomyAvailable.HasValue);

    public int AnatomyCount =>
        Rows.Count(x => x.AnatomyAvailable == true);

    public int GradCamKnown =>
        Rows.Count(x => x.GradCamAvailable.HasValue);

    public int GradCamCount =>
        Rows.Count(x => x.GradCamAvailable == true);

    public double? MeanProbability =>
        Mean(Rows.Select(x => (double?)x.Probability));

    public double? MeanDisagreement =>
        Mean(Rows.Select(x => x.Disagreement));

    public double? MeanInferenceMs =>
        Mean(Rows.Select(x => x.InferenceMs));

    public double? MeanDetectorSupport =>
        Mean(Rows.Select(x => x.DetectorSupport));

    public double? MeanDetectorIoU =>
        Mean(Rows.Select(x => x.DetectorIoU));

    public double? MeanCamEnergy =>
        Mean(Rows.Select(x => x.CamEnergy));

    public double? MedianInferenceMs
    {
        get
        {
            var values = Rows
                .Where(x => x.InferenceMs.HasValue)
                .Select(x => x.InferenceMs!.Value)
                .OrderBy(x => x)
                .ToArray();

            if (values.Length == 0) return null;

            int mid = values.Length / 2;

            return values.Length % 2 == 0
                ? (values[mid - 1] + values[mid]) / 2.0
                : values[mid];
        }
    }

    public int ZoneCount(string zone) =>
        Rows.Count(x => x.FractureDetected &&
            string.Equals(x.Zone, zone,
                StringComparison.OrdinalIgnoreCase));

    public int UnknownZone =>
        Positive - ZoneCount("Proximal")
                 - ZoneCount("Shaft")
                 - ZoneCount("Distal");

    public List<ClassifierStatisticsRow> Classifiers =>
        Rows.SelectMany(x => x.ClassifierProbabilities)
            .GroupBy(x => x.Key)
            .Select(g => new ClassifierStatisticsRow
            {
                Name = g.Key,
                Count = g.Count(),
                MeanProbability = g.Average(x => x.Value)
            })
            .OrderBy(x => x.Name)
            .ToList();

    public static double? Mean(IEnumerable<double?> values)
    {
        var valid = values
            .Where(x => x.HasValue)
            .Select(x => x!.Value)
            .ToArray();

        return valid.Length == 0
            ? null
            : valid.Average();
    }
}

public sealed class ClassifierStatisticsRow
{
    public string Name { get; set; } = "";
    public int Count { get; set; }
    public double MeanProbability { get; set; }
}

public sealed class FusionStatisticsRow
{
    public int AnalysisId { get; set; }
    public int MedicalCaseId { get; set; }
    public int MedicalImageId { get; set; }

    public DateTime AnalysisTime { get; set; }

    public bool FractureDetected { get; set; }

    public double Probability { get; set; }
    public double Threshold { get; set; }

    public double? Margin { get; set; }
    public double? Disagreement { get; set; }

    public bool? LocalizationAvailable { get; set; }
    public double? DetectionConfidence { get; set; }
    public int? CandidateCount { get; set; }

    public bool? AnatomyAvailable { get; set; }
    public string? Zone { get; set; }
    public double? ZoneConfidence { get; set; }

    public bool? GradCamAvailable { get; set; }

    public double? InferenceMs { get; set; }

    public string ModelVersion { get; set; } = "";

    public string? DetailsJson { get; set; }

    public Dictionary<string, double> ClassifierProbabilities
        { get; set; } = new();

    public double? DetectorSupport { get; set; }
    public double? DetectorIoU { get; set; }
    public double? CamEnergy { get; set; }

    public void ReadDetails()
    {
        if (string.IsNullOrWhiteSpace(DetailsJson))
            return;

        try
        {
            using var document = JsonDocument.Parse(DetailsJson);
            var root = document.RootElement;

            if (root.TryGetProperty(
                "individualClassifierProbabilities", out var models)
                && models.ValueKind == JsonValueKind.Object)
            {
                foreach (var model in models.EnumerateObject())
                {
                    if (model.Value.ValueKind == JsonValueKind.Number &&
                        model.Value.TryGetDouble(out var value) &&
                        double.IsFinite(value) &&
                        value >= 0 && value <= 1)
                    {
                        ClassifierProbabilities[model.Name] = value;
                    }
                }
            }

            DetectorSupport = ReadNumber(
                root, "detectorConsensus", "support50_fraction");

            DetectorIoU = ReadNumber(
                root, "detectorConsensus", "mean_best_iou");

            CamEnergy = ReadNumber(
                root, "gradCamDetectorAgreement", "energy_inside_bbox");
        }
        catch (JsonException)
        {
            // Invalid historical JSON must not break statistics.
        }
    }

    private static double? ReadNumber(
        JsonElement root, string group, string key)
    {
        if (root.ValueKind == JsonValueKind.Object &&
            root.TryGetProperty(group, out var item) &&
            item.ValueKind == JsonValueKind.Object &&
            item.TryGetProperty(key, out var value) &&
            value.ValueKind == JsonValueKind.Number &&
            value.TryGetDouble(out var number) &&
            double.IsFinite(number))
        {
            return number;
        }

        return null;
    }
}
