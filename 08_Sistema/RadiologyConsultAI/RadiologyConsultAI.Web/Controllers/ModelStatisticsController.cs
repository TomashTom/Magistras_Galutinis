using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text;
using System.Threading.Tasks;
using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;
using RadiologyConsultAI.Infrastructure.Data;
using RadiologyConsultAI.Web.ViewModels.ModelStatistics;

namespace RadiologyConsultAI.Web.Controllers;

public class ModelStatisticsController : Controller
{
    private readonly ApplicationDbContext _context;

    public ModelStatisticsController(ApplicationDbContext context)
    {
        _context = context;
    }

    [HttpGet]
    public async Task<IActionResult> Index(string? scope = "latest")
    {
        return View(await LoadStatisticsAsync(scope));
    }

    [HttpGet]
    public IActionResult Experiments()
    {
        return View();
    }

    [HttpGet]
    public async Task<IActionResult> ExportCsv(string? scope = "latest")
    {
        var model = await LoadStatisticsAsync(scope);
        var csv = new StringBuilder();

        csv.AppendLine(
            "AnalysisId;CaseId;ImageId;AnalysisTimeUTC;" +
            "FractureDetected;FractureProbability;Threshold;" +
            "ClassificationMargin;DisagreementScore;" +
            "LocalizationAvailable;DetectionConfidence;" +
            "DetectorCandidateCount;DetectorSupport;DetectorIoU;" +
            "AnatomyAvailable;DetectedZone;ZoneConfidence;" +
            "GradCamAvailable;CamEnergy;InferenceMs;ModelVersion");

        foreach (var row in model.Rows)
        {
            var cells = new[]
            {
                row.AnalysisId.ToString(),
                row.MedicalCaseId.ToString(),
                row.MedicalImageId.ToString(),
                row.AnalysisTime.ToString("yyyy-MM-dd HH:mm:ss",
                    CultureInfo.InvariantCulture),
                row.FractureDetected ? "1" : "0",
                Number(row.Probability),
                Number(row.Threshold),
                Number(row.Margin),
                Number(row.Disagreement),
                Boolean(row.LocalizationAvailable),
                Number(row.DetectionConfidence),
                row.CandidateCount?.ToString() ?? "",
                Number(row.DetectorSupport),
                Number(row.DetectorIoU),
                Boolean(row.AnatomyAvailable),
                row.Zone ?? "",
                Number(row.ZoneConfidence),
                Boolean(row.GradCamAvailable),
                Number(row.CamEnergy),
                Number(row.InferenceMs),
                row.ModelVersion
            };

            csv.AppendLine(string.Join(";", cells.Select(EscapeCsv)));
        }

        var encoding = new UTF8Encoding(true);
        var bytes = encoding.GetPreamble()
            .Concat(encoding.GetBytes(csv.ToString()))
            .ToArray();

        return File(
            bytes,
            "text/csv; charset=utf-8",
            $"fusion_v6_statistics_{model.Scope}_{DateTime.UtcNow:yyyyMMdd_HHmmss}.csv");
    }

    private async Task<FusionStatisticsViewModel> LoadStatisticsAsync(
        string? scope)
    {
        var normalizedScope = string.Equals(
            scope, "all", StringComparison.OrdinalIgnoreCase)
            ? "all"
            : "latest";

        var completed = _context.AIAnalyses
            .AsNoTracking()
            .Where(a => a.Status == "Completed");

        var fusion = completed.Where(a =>
            a.ModelVersion != null &&
            a.ModelVersion.StartsWith("Full Fusion V6"));

        var excluded = await completed.CountAsync() -
                       await fusion.CountAsync();

        var rows = await fusion
            .Select(a => new FusionStatisticsRow
            {
                AnalysisId = a.Id,
                MedicalCaseId = a.MedicalCaseId,
                MedicalImageId = a.MedicalImageId,
                AnalysisTime = a.CompletedAt ?? a.StartedAt,
                FractureDetected = a.FractureDetected,
                Probability = a.FractureProbability,
                Threshold = a.ClassificationThreshold,
                Margin = a.ClassificationMargin,
                Disagreement = a.ModelDisagreementScore,
                LocalizationAvailable = a.LocalizationAvailable,
                DetectionConfidence = a.DetectionConfidence,
                CandidateCount = a.DetectorCandidateCount,
                AnatomyAvailable = a.AnatomyAvailable,
                Zone = a.DetectedZone,
                ZoneConfidence = a.ZoneConfidence,
                GradCamAvailable = a.GradCamAvailable,
                InferenceMs = a.TotalInferenceMs,
                ModelVersion = a.ModelVersion,
                DetailsJson = a.FusionDetailsJson
            })
            .ToListAsync();

        rows = rows
            .OrderByDescending(x => x.AnalysisTime)
            .ThenByDescending(x => x.AnalysisId)
            .ToList();

        if (normalizedScope == "latest")
        {
            rows = rows
                .GroupBy(x => x.MedicalCaseId)
                .Select(g => g.First())
                .ToList();
        }

        foreach (var row in rows)
            row.ReadDetails();

        return new FusionStatisticsViewModel
        {
            Scope = normalizedScope,
            Rows = rows,
            ExcludedLegacyAnalyses = excluded
        };
    }

    private static string Number(double? value) =>
        value?.ToString("0.0000",
            CultureInfo.InvariantCulture) ?? "";

    private static string Boolean(bool? value) =>
        value.HasValue
            ? (value.Value ? "1" : "0")
            : "";

    private static string EscapeCsv(string value)
    {
        value = value.Replace("\0", string.Empty);

        if (value.Length > 0 &&
            "=+-@\t\r\n".Contains(value[0]))
        {
            value = "'" + value;
        }

        return "\"" + value.Replace("\"", "\"\"") + "\"";
    }
}
