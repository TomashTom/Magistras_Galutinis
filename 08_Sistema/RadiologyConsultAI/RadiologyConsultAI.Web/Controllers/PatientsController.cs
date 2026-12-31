using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;
using RadiologyConsultAI.Domain.Entities;
using RadiologyConsultAI.Infrastructure.Data;
using RadiologyConsultAI.Web.ViewModels.Cases;
using RadiologyConsultAI.Web.ViewModels.Patients;

namespace RadiologyConsultAI.Web.Controllers;

public class PatientsController : Controller
{

    private Microsoft.Extensions.Localization.IStringLocalizer<
        global::RadiologyConsultAI.Web.SharedResource> PatientLocalizer =>
        Microsoft.Extensions.DependencyInjection.ServiceProviderServiceExtensions
            .GetRequiredService<
                Microsoft.Extensions.Localization.IStringLocalizer<
                    global::RadiologyConsultAI.Web.SharedResource>>(
                        HttpContext.RequestServices);

    private readonly ApplicationDbContext _context;

    public PatientsController(ApplicationDbContext context)
    {
        _context = context;
    }

    // Pacientai rodomi pagal Patient.Id / MedicalCase.PatientId, o ne pagal seno teksto sutapima.
    [HttpGet]
    public async Task<IActionResult> Index(string? search, string? filter)
    {
        var query = _context.Patients.AsNoTracking().AsQueryable();
        if (!string.IsNullOrWhiteSpace(search))
        {
            string code = search.Trim();
            query = query.Where(p => p.PatientCode.Contains(code));
        }

        var patients = await query
            .OrderBy(p => p.PatientCode)
            .Select(p => new PatientListItemViewModel
            {
                Id = p.Id,
                PatientCode = p.PatientCode,
                CreatedAt = p.CreatedAt,
                CaseCount = p.MedicalCases.Count,
                LastCaseId = p.MedicalCases
                    .OrderByDescending(c => c.CreatedAt)
                    .ThenByDescending(c => c.Id)
                    .Select(c => (int?)c.Id)
                    .FirstOrDefault(),
                LastCaseTitle = p.MedicalCases
                    .OrderByDescending(c => c.CreatedAt)
                    .ThenByDescending(c => c.Id)
                    .Select(c => c.Title)
                    .FirstOrDefault(),
                LastCaseAt = p.MedicalCases
                    .OrderByDescending(c => c.CreatedAt)
                    .ThenByDescending(c => c.Id)
                    .Select(c => (DateTime?)c.CreatedAt)
                    .FirstOrDefault()
            })
            .ToListAsync();

        // Viena susijusiu atveju suvestine: tikslios PatientId jungtys,
        // ne pacientu tekstiniu kodu ar failu pavadinimu atitikmenys.
        var patientIds = patients.Select(p => p.Id).ToList();
        var caseIds = await _context.MedicalCases.AsNoTracking()
            .Where(c => c.PatientId.HasValue && patientIds.Contains(c.PatientId.Value))
            .Select(c => c.Id)
            .ToListAsync();
        var summaries = await GetCaseSummariesAsync(caseIds);
        var grouped = summaries.Values
            .Where(c => c.PatientId.HasValue)
            .GroupBy(c => c.PatientId!.Value)
            .ToDictionary(g => g.Key, g => g.ToList());

        foreach (var patient in patients)
        {
            if (!grouped.TryGetValue(patient.Id, out var items)) continue;
            patient.NeedsReviewCount = items.Count(x => x.NeedsDoctorReview);
            patient.DisagreementCount = items.Count(x => x.ModelsDisagree);
            if (patient.LastCaseId.HasValue &&
                summaries.TryGetValue(patient.LastCaseId.Value, out var latest))
            {
                patient.LastCaseStatus = latest.WorkflowStatusText;
                patient.LastCaseStatusClass = latest.WorkflowStatusClass;
            }
        }

        ViewData["WaitingReviewCount"] = patients.Sum(x => x.NeedsReviewCount);
        ViewData["DisagreementCount"] = patients.Sum(x => x.DisagreementCount);

        string selectedFilter = (filter ?? "").Trim().ToLowerInvariant();
        patients = selectedFilter switch
        {
            "with-cases" => patients.Where(p => p.CaseCount > 0).ToList(),
            "needs-review" => patients.Where(p => p.NeedsReviewCount > 0).ToList(),
            "disagreement" => patients.Where(p => p.DisagreementCount > 0).ToList(),
            "without-cases" => patients.Where(p => p.CaseCount == 0).ToList(),
            _ => patients
        };
        ViewData["Filter"] = selectedFilter;

        ViewData["Search"] = search?.Trim();
        ViewData["PatientCount"] = await _context.Patients.CountAsync();
        ViewData["TotalCaseCount"] = await _context.MedicalCases.CountAsync();
        ViewData["UnassignedCount"] = await _context.MedicalCases
            .CountAsync(c => c.PatientId == null);
        ViewData["AnalyzedCount"] = await _context.AIAnalyses
            .Select(a => a.MedicalCaseId)
            .Distinct()
            .CountAsync();

        return View(patients);
    }

    [HttpGet]
    public async Task<IActionResult> Details(int id)
    {
        var patient = await _context.Patients.AsNoTracking()
            .Where(p => p.Id == id)
            .Select(p => new { p.Id, p.PatientCode, p.CreatedAt })
            .FirstOrDefaultAsync();
        if (patient == null) return NotFound();

        // Tik realiai PatientId susieti atvejai sudaro paciento istorija.
        var ids = await _context.MedicalCases.AsNoTracking()
            .Where(c => c.PatientId == id)
            .Select(c => c.Id)
            .ToListAsync();
        var summaries = await GetCaseSummariesAsync(ids);

        var unassigned = await _context.MedicalCases.AsNoTracking()
            .Where(c => c.PatientId == null)
            .OrderByDescending(c => c.CreatedAt)
            .ThenByDescending(c => c.Id)
            .Take(100)
            .Select(c => new UnassignedCaseOptionViewModel
            {
                Id = c.Id, Title = c.Title,
                OldPatientCode = c.PatientCode, CreatedAt = c.CreatedAt
            })
            .ToListAsync();

        var model = new PatientDetailsViewModel
        {
            Id = patient.Id,
            PatientCode = patient.PatientCode,
            CreatedAt = patient.CreatedAt,
            UnassignedCases = unassigned,
            Cases = summaries.Values
                .OrderByDescending(c => c.CreatedAt)
                .ThenByDescending(c => c.Id)
                .ToList()
        };

        return View(model);
    }

    // Vienodas statuso apskaiciavimas kaip Cases/Index: naudojamas tas pats
    // CaseListItemViewModel.WorkflowStatusText ir WorkflowStatusClass.
    private async Task<Dictionary<int, PatientCaseSummaryViewModel>> GetCaseSummariesAsync(
        IReadOnlyCollection<int> caseIds)
    {
        var result = new Dictionary<int, PatientCaseSummaryViewModel>();
        if (caseIds.Count == 0) return result;

        var ids = caseIds.Distinct().ToList();
        var cases = await _context.MedicalCases.AsNoTracking()
            .Where(c => ids.Contains(c.Id))
            .Select(c => new
            {
                c.Id, c.PatientId,
                PatientCode = c.Patient != null ? c.Patient.PatientCode : c.PatientCode,
                c.Title, c.CreatedAt, c.StudyType, c.Status
            })
            .ToListAsync();

        var aiRows = await _context.AIAnalyses.AsNoTracking()
            .Where(a => ids.Contains(a.MedicalCaseId))
            .Select(a => new
            {
                a.MedicalCaseId, a.FractureDetected,
                a.ClassificationFractureDetected, a.DetectorFractureDetected,
                a.ModelDisagreement, a.ModelDisagreementScore, a.ModelVersion, a.FusionDetailsJson,
                a.DetectedZone, a.DetectionConfidence, a.StartedAt, a.CompletedAt
            })
            .ToListAsync();
        var latestAI = aiRows
            .GroupBy(a => a.MedicalCaseId)
            .ToDictionary(g => g.Key, g => g
                .OrderByDescending(a => a.CompletedAt ?? a.StartedAt)
                .First());

        var consultationRows = await _context.MedicalConsultations.AsNoTracking()
            .Where(c => ids.Contains(c.MedicalCaseId))
            .Select(c => new { c.MedicalCaseId, c.Status })
            .ToListAsync();
        var consultations = consultationRows
            .GroupBy(c => c.MedicalCaseId)
            .ToDictionary(g => g.Key, g => g.Count());
        var pending = consultationRows
            .Where(c => string.Equals(c.Status, "Pending", StringComparison.OrdinalIgnoreCase))
            .GroupBy(c => c.MedicalCaseId)
            .ToDictionary(g => g.Key, g => g.Count());

        var reports = await _context.FinalReports.AsNoTracking()
            .Where(r => ids.Contains(r.MedicalCaseId))
            .Select(r => new
            {
                r.MedicalCaseId, r.ReportText, r.ReviewedByDoctor,
                r.ApprovedByDoctor, r.SubmittedToESveikata,
                r.SubmittedToESveikataAt
            })
            .ToListAsync();
        var reportsByCase = reports.ToDictionary(r => r.MedicalCaseId);

        foreach (var c in cases)
        {
            latestAI.TryGetValue(c.Id, out var ai);
            reportsByCase.TryGetValue(c.Id, out var report);
            consultations.TryGetValue(c.Id, out int consultationCount);
            pending.TryGetValue(c.Id, out int pendingCount);

            result[c.Id] = new PatientCaseSummaryViewModel
            {
                Id = c.Id,
                PatientId = c.PatientId,
                PatientCode = c.PatientCode,
                Title = c.Title,
                CreatedAt = c.CreatedAt,
                StudyType = c.StudyType,
                Status = c.Status,
                HasAIAnalysis = ai != null,
                    IsIntegratedFusionAnalysis = ai != null &&
                        ai.ModelVersion != null &&
                        global::RadiologyConsultAI.Application.AI.FusionModelVersion.HasFinalDecision(ai.ModelVersion),
                    IsFusionV7Analysis = global::RadiologyConsultAI.Application.AI.FusionModelVersion.IsV7(ai?.ModelVersion),
                    PatientFusionDetailsJson = ai?.FusionDetailsJson,
                    LegacyDecisionConflict = ai != null &&
                        ai.ClassificationFractureDetected.HasValue &&
                        ai.DetectorFractureDetected.HasValue &&
                        ai.ClassificationFractureDetected.Value !=
                        ai.DetectorFractureDetected.Value,
                    ModelsDisagree = ai != null &&
                    (ai.ModelVersion != null &&
                     global::RadiologyConsultAI.Application.AI.FusionModelVersion.HasFinalDecision(ai.ModelVersion)
                        ? ai.ModelDisagreementScore > 0
                        : (ai.ModelDisagreement == true ||
                           (ai.ClassificationFractureDetected.HasValue &&
                            ai.DetectorFractureDetected.HasValue &&
                            ai.ClassificationFractureDetected.Value !=
                            ai.DetectorFractureDetected.Value))),
                FractureDetected = ai == null
                    ? null
                    : (ai.ModelVersion != null &&
                       global::RadiologyConsultAI.Application.AI.FusionModelVersion.HasFinalDecision(ai.ModelVersion)
                        ? ai.FractureDetected
                        : RadiologyConsultAI.Application.AI.IntegratedFractureDecision.Calculate(
                            ai.ClassificationFractureDetected ?? ai.FractureDetected,
                            ai.DetectorFractureDetected)),
                DetectedZone = ai?.DetectedZone,
                DetectionConfidence = ai?.DetectionConfidence,
                ConsultationCount = consultationCount,
                OpenConsultationCount = pendingCount,
                HasFinalReport = report != null && !string.IsNullOrWhiteSpace(report.ReportText),
                ReviewedByDoctor = report?.ReviewedByDoctor ?? false,
                ApprovedByDoctor = report?.ApprovedByDoctor ?? false,
                SubmittedToESveikata = report?.SubmittedToESveikata ?? false,
                SubmittedToESveikataAt = report?.SubmittedToESveikataAt
            };
        }

        return result;
    }

    // Tik palyginimo perziura; neteigiama, kad luzis gereja ar blogeja.
    [HttpGet]
    public async Task<IActionResult> Compare(int id, int leftCaseId, int rightCaseId)
    {
        if (leftCaseId <= 0 || rightCaseId <= 0 || leftCaseId == rightCaseId)
        {
            return BadRequest(PatientLocalizer["Patients.SelectDifferentStudies"].Value);
        }

        var patient = await _context.Patients.AsNoTracking()
            .Where(p => p.Id == id)
            .Select(p => new { p.Id, p.PatientCode })
            .FirstOrDefaultAsync();
        if (patient == null) return NotFound();

        var ids = new[] { leftCaseId, rightCaseId };
        var ownedIds = await _context.MedicalCases.AsNoTracking()
            .Where(c => c.PatientId == id && ids.Contains(c.Id))
            .Select(c => c.Id).ToListAsync();
        if (ownedIds.Count != 2) return NotFound();

        var summaries = await GetCaseSummariesAsync(ownedIds);
        var imageRows = await _context.MedicalImages.AsNoTracking()
            .Where(i => ownedIds.Contains(i.MedicalCaseId) && i.IsPrimaryForAI)
            .Select(i => new { i.MedicalCaseId, i.FilePath, i.UploadedAt })
            .ToListAsync();
        var images = imageRows
            .GroupBy(i => i.MedicalCaseId)
            .ToDictionary(g => g.Key, g => g.OrderByDescending(i => i.UploadedAt)
                .Select(i => i.FilePath).FirstOrDefault());

        var analyses = await _context.AIAnalyses.AsNoTracking()
            .Where(a => ownedIds.Contains(a.MedicalCaseId))
            .Select(a => new { a.Id, a.MedicalCaseId, a.StartedAt, a.CompletedAt })
            .ToListAsync();
        var latestAiIds = analyses
            .GroupBy(a => a.MedicalCaseId)
            .ToDictionary(g => g.Key, g => g.OrderByDescending(a => a.CompletedAt ?? a.StartedAt)
                .ThenByDescending(a => a.Id).First().Id);
        var aiIds = latestAiIds.Values.ToList();
        var artifacts = await _context.AIAnalysisArtifacts.AsNoTracking()
            .Where(a => aiIds.Contains(a.AIAnalysisId))
            .Select(a => new { a.AIAnalysisId, a.ArtifactType, a.FilePath })
            .ToListAsync();

        PatientComparisonCaseViewModel Build(int caseId)
        {
            images.TryGetValue(caseId, out var originalPath);
            latestAiIds.TryGetValue(caseId, out int aiId);
            string? Artifact(string type) => artifacts
                .FirstOrDefault(a => a.AIAnalysisId == aiId && a.ArtifactType == type)?.FilePath;

            return new PatientComparisonCaseViewModel
            {
                Case = summaries[caseId],
                OriginalImagePath = originalPath,
                GradCamPath = Artifact("GradCam"),
                BoundingBoxPath = Artifact("BoundingBox"),
                AnatomyMaskPath = Artifact("AnatomyMask"),
                CombinedResultPath = Artifact("CombinedResult")
            };
        }

        return View(new PatientComparisonViewModel
        {
            PatientId = patient.Id,
            PatientCode = patient.PatientCode,
            Left = Build(leftCaseId), Right = Build(rightCaseId)
        });
    }

    [HttpGet]
    public IActionResult Create(bool forNewCase = false)
    {
        ViewBag.ForNewCase = forNewCase;
        return View();
    }

    [HttpPost]
    [ValidateAntiForgeryToken]
    public async Task<IActionResult> CreateConfirmed(bool forNewCase = false)
    {
        await using var transaction = await _context.Database.BeginTransactionAsync();
        var patient = new Patient
        {
            PatientCode = "TMP-" + Guid.NewGuid().ToString("N"),
            CreatedAt = DateTime.UtcNow
        };
        _context.Patients.Add(patient);
        await _context.SaveChangesAsync();
        patient.PatientCode = $"PAT-{patient.Id:D6}";
        await _context.SaveChangesAsync();
        await transaction.CommitAsync();

        TempData["SuccessMessage"] = PatientLocalizer["Patients.CreatedMessage", patient.PatientCode].Value;
        if (forNewCase)
        {
            return RedirectToAction("Create", "Cases", new { patientId = patient.Id });
        }
        return RedirectToAction(nameof(Details), new { id = patient.Id });
    }

    // Senu atveju priskyrimas tik patvirtinus paciento tapatybe.
    [HttpPost]
    [ValidateAntiForgeryToken]
    public async Task<IActionResult> AssignExistingCase(int id, int caseId)
    {
        var patient = await _context.Patients
            .FirstOrDefaultAsync(p => p.Id == id);
        if (patient == null) return NotFound();

        var medicalCase = await _context.MedicalCases
            .FirstOrDefaultAsync(c => c.Id == caseId);
        if (medicalCase == null)
        {
            TempData["ErrorMessage"] = PatientLocalizer["Patients.CaseNotFound"].Value;
            return RedirectToAction(nameof(Details), new { id });
        }
        if (medicalCase.PatientId.HasValue)
        {
            TempData["ErrorMessage"] = PatientLocalizer["Patients.AlreadyAssigned"].Value;
            return RedirectToAction(nameof(Details), new { id });
        }

        var oldCode = medicalCase.PatientCode;
        medicalCase.PatientId = patient.Id;
        medicalCase.PatientCode = patient.PatientCode;
        medicalCase.UpdatedAt = DateTime.UtcNow;
        _context.CaseAuditEvents.Add(new CaseAuditEvent
        {
            MedicalCaseId = medicalCase.Id,
            EventType = "PatientLinked",
            Source = "System",
            ActorName = "Demo gydytojas",
            Summary = "Medicininis atvejis susietas su paciento registru.",
            Details = $"Senas kodas: {oldCode}; naujas paciento kodas: {patient.PatientCode}.",
            CreatedAt = DateTime.UtcNow
        });

        await _context.SaveChangesAsync();
        TempData["SuccessMessage"] = PatientLocalizer["Patients.AssignedMessage", caseId, patient.PatientCode].Value;
        return RedirectToAction(nameof(Details), new { id });
    }
}

