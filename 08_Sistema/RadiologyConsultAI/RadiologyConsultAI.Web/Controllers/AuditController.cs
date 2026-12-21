using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;
using RadiologyConsultAI.Infrastructure.Data;
using RadiologyConsultAI.Web.ViewModels.Audit;

namespace RadiologyConsultAI.Web.Controllers;

public class AuditController : Controller
{
    private readonly ApplicationDbContext _context;

    public AuditController(
        ApplicationDbContext context
    )
    {
        _context = context;
    }


    // ============================================================
    // DASHBOARD
    // ============================================================

    [HttpGet]
    public async Task<IActionResult> Index(
        DateTime? dateFrom,
        DateTime? dateTo,
        string? doctorName,
        string? zone,
        string? matchStatus,
        bool? fractureDetected,
        string? patientCode,
        int? caseId,
        int auditPage = 1,
        int auditPageSize = 10,
        string? auditSearch = null,
        string? auditSource = null
    )
    {
        // ========================================================
        // 1. ATVEJAI
        // ========================================================

        var cases = await _context.MedicalCases
            .AsNoTracking()
            .Select(c => new CaseData
            {
                Id = c.Id,
                PatientId = c.PatientId,
                PatientCode = c.Patient != null ? c.Patient.PatientCode : c.PatientCode,
                Title = c.Title,
                CreatedAt = c.CreatedAt
            })
            .ToListAsync();


        // ========================================================
        // 2. GALUTINIAI GYDYTOJŲ APRAŠAI
        // ========================================================

        var reports = await _context.FinalReports
            .AsNoTracking()
            .Select(r => new ReportData
            {
                Id = r.Id,
                MedicalCaseId = r.MedicalCaseId,

                AuthorName = r.AuthorName,

                DoctorFractureDetected =
                    r.DoctorFractureDetected,

                DoctorDetectedZone =
                    r.DoctorDetectedZone,

                ReviewedByDoctor =
                    r.ReviewedByDoctor,

                ApprovedByDoctor =
                    r.ApprovedByDoctor,

                SubmittedToESveikata =
                    r.SubmittedToESveikata,

                CreatedAt =
                    r.CreatedAt,

                UpdatedAt =
                    r.UpdatedAt
            })
            .ToListAsync();


        // ================================================
        // CURRENT PRIMARY IMAGES
        // ================================================

        var primaryImageIds = await _context.MedicalImages
            .AsNoTracking()
            .Where(i => i.IsPrimaryForAI)
            .Select(i => i.Id)
            .ToListAsync();
        // // ========================================================
        // // 3. DI ANALIZĖS
        // // ========================================================

        // var aiAnalyses = await _context.AIAnalyses
        //     .AsNoTracking()
        //     .Select(a => new AIData
        //     {
        //         Id = a.Id,
        //         MedicalCaseId = a.MedicalCaseId,

        //         FractureDetected =
        //             a.FractureDetected,

        //         FractureProbability =
        //             a.FractureProbability,

        //         DetectedZone =
        //             a.DetectedZone,

        //         DetectionConfidence =
        //             a.DetectionConfidence,

        //         FusionScore =
        //             a.FusionScore,

        //         StartedAt =
        //             a.StartedAt,

        //         CompletedAt =
        //             a.CompletedAt
        //     })
        //     .ToListAsync();
        // ================================================
        // CURRENT IMAGE AI ANALYSES
        // ================================================

        var aiAnalyses = await _context.AIAnalyses
            .AsNoTracking()
            .Where(a =>
                primaryImageIds.Contains(a.MedicalImageId) && a.Status == "Completed"
            )
            .Select(a => new AIData
            {
                Id = a.Id,

                MedicalCaseId =
                    a.MedicalCaseId,

                FractureDetected =
                    a.FractureDetected,

                ClassificationFractureDetected =
                    a.ClassificationFractureDetected,
                DetectorFractureDetected =
                    a.DetectorFractureDetected,

                ModelVersion =
                    a.ModelVersion,

                ModelDisagreementScore =
                    a.ModelDisagreementScore,

                FractureProbability =
                    a.FractureProbability,

                DetectedZone =
                    a.DetectedZone,

                DetectionConfidence =
                    a.DetectionConfidence,

                FusionScore =
                    a.FusionScore,

                StartedAt =
                    a.StartedAt,

                CompletedAt =
                    a.CompletedAt
            })
            .ToListAsync();


        // Kiekvienam atvejui naudojame naujausią DI analizę.
        var latestAIByCase = aiAnalyses
            .GroupBy(a => a.MedicalCaseId)
            .ToDictionary(
                g => g.Key,
                g => g
                    .OrderByDescending(
                        a => a.CompletedAt ?? a.StartedAt
                    ).ThenByDescending(a => a.Id)
                    .First()
            );


        // ========================================================
        // 4. PRADINIS ATVEJŲ FILTRAVIMAS PAGAL DATĄ
        // ========================================================

        IEnumerable<CaseData> filteredCases =
            cases;

        // Paciento kodas: visi tikrai susieti šio paciento atvejai.
        if (!string.IsNullOrWhiteSpace(patientCode))
        {
            var requestedCode = patientCode.Trim();
            filteredCases = filteredCases.Where(c =>
                c.PatientId.HasValue &&
                string.Equals(c.PatientCode, requestedCode,
                    StringComparison.OrdinalIgnoreCase));
        }

        // Vieno atvejo ID (skiriasi nuo paciento kodo).
        if (caseId.HasValue)
        {
            filteredCases = filteredCases.Where(c => c.Id == caseId.Value);
        }


        if (dateFrom.HasValue)
        {
            var from =
                dateFrom.Value.Date;

            filteredCases =
                filteredCases.Where(
                    c => c.CreatedAt >= from
                );
        }


        if (dateTo.HasValue)
        {
            var until =
                dateTo.Value.Date
                    .AddDays(1);

            filteredCases =
                filteredCases.Where(
                    c => c.CreatedAt < until
                );
        }


        var filteredCaseIds =
            filteredCases
                .Select(c => c.Id)
                .ToHashSet();


        // ========================================================
        // 5. GALUTINIŲ APRAŠŲ FILTRAI
        // ========================================================

        IEnumerable<ReportData> filteredReports =
            reports.Where(
                r => filteredCaseIds.Contains(
                    r.MedicalCaseId
                )
            );


        if (!string.IsNullOrWhiteSpace(
            doctorName
        ))
        {
            filteredReports =
                filteredReports.Where(
                    r => string.Equals(
                        r.AuthorName,
                        doctorName,
                        StringComparison.OrdinalIgnoreCase
                    )
                );
        }


        if (!string.IsNullOrWhiteSpace(
            zone
        ))
        {
            var normalizedFilterZone =
                NormalizeZone(zone);

            filteredReports =
                filteredReports.Where(
                    r => NormalizeZone(
                        r.DoctorDetectedZone
                    ) == normalizedFilterZone
                );
        }


        if (fractureDetected.HasValue)
        {
            filteredReports =
                filteredReports.Where(
                    r =>
                        r.DoctorFractureDetected ==
                        fractureDetected.Value
                );
        }


        var reportList =
            filteredReports.ToList();


        // Jei naudojamas gydytojo / zonos / lūžio filtras,
        // dashboarde paliekame tik tuos atvejus,
        // kurie atitinka galutinio aprašo filtrą.
        var hasReportFilter =
            !string.IsNullOrWhiteSpace(
                doctorName
            ) ||
            !string.IsNullOrWhiteSpace(
                zone
            ) ||
            fractureDetected.HasValue;


        if (hasReportFilter)
        {
            var reportCaseIds =
                reportList
                    .Select(r => r.MedicalCaseId)
                    .ToHashSet();

            filteredCases =
                filteredCases.Where(
                    c => reportCaseIds.Contains(c.Id)
                );

            filteredCaseIds =
                filteredCases
                    .Select(c => c.Id)
                    .ToHashSet();
        }


        // ========================================================
        // 6. DI VS GYDYTOJAS PALYGINIMAS
        // ========================================================

        var comparisons =
            new List<ComparisonData>();


        foreach (var report in reportList)
        {
            if (!report.ApprovedByDoctor || !report.DoctorFractureDetected.HasValue)
            {
                continue;
            }


            if (!latestAIByCase.TryGetValue(
                report.MedicalCaseId,
                out var ai
            ))
            {
                continue;
            }


            // Integruotas DenseNet161 ir Faster R-CNN sprendimas.
            if (ai.ModelVersion?.StartsWith("Full Fusion V6") != true)
            {
                continue;
            }

            bool? integratedDecision = ai.FractureDetected;

            // Neapibrėžtų DI rezultatų neįtraukiame
            // į gydytojo ir DI sprendimų statistiką.
            if (!integratedDecision.HasValue)
            {
                continue;
            }

            var fractureMatch =
                integratedDecision.Value ==
                report.DoctorFractureDetected.Value;


            bool? zoneMatch = null;


            // Zoną lyginame tik tada,
            // kai ir DI, ir gydytojas nurodo lūžį.
            if (integratedDecision.Value &&
                report.DoctorFractureDetected == true)
            {
                var aiZone =
                    NormalizeZone(ai.DetectedZone);

                var doctorZone =
                    NormalizeZone(report.DoctorDetectedZone);

                if (!string.IsNullOrWhiteSpace(aiZone) &&
                    !string.IsNullOrWhiteSpace(doctorZone))
                {
                    zoneMatch =
                        !string.Equals(
                            aiZone,
                            "undetermined",
                            StringComparison.OrdinalIgnoreCase
                        ) &&
                        !string.Equals(
                            doctorZone,
                            "undetermined",
                            StringComparison.OrdinalIgnoreCase
                        ) &&
                        string.Equals(
                            aiZone,
                            doctorZone,
                            StringComparison.OrdinalIgnoreCase
                        );
                }
            }


            // Jei abu nustato lūžį, turi sutapti ir zona.
            // Jei abu lūžio nenustato, zonos lyginti nereikia.
            var overallMatch =
                fractureMatch &&
                (
                    !integratedDecision.Value ||
                    zoneMatch == true
                );


            comparisons.Add(
                new ComparisonData
                {
                    MedicalCaseId =
                        report.MedicalCaseId,

                    DoctorFractureDetected =
                        report.DoctorFractureDetected.Value,

                    DoctorZone =
                        report.DoctorDetectedZone,

                    AIFractureDetected =
                        integratedDecision.Value,

                    AIZone =
                        ai.DetectedZone,

                    FractureMatch =
                        fractureMatch,

                    ZoneMatch =
                        zoneMatch,

                    OverallMatch =
                        overallMatch
                }
            );
        }


        // ========================================================
        // 7. MATCH / MISMATCH FILTRAS
        // ========================================================

        if (!string.IsNullOrWhiteSpace(
            matchStatus
        ))
        {
            bool? expectedMatch =
                matchStatus.Trim()
                    .ToLowerInvariant() switch
                {
                    "match" => true,
                    "sutampa" => true,

                    "mismatch" => false,
                    "nesutampa" => false,

                    _ => null
                };


            if (expectedMatch.HasValue)
            {
                var matchingCaseIds =
                    comparisons
                        .Where(
                            c =>
                                c.OverallMatch ==
                                expectedMatch.Value
                        )
                        .Select(
                            c => c.MedicalCaseId
                        )
                        .ToHashSet();


                comparisons =
                    comparisons
                        .Where(
                            c =>
                                matchingCaseIds.Contains(
                                    c.MedicalCaseId
                                )
                        )
                        .ToList();


                filteredCases =
                    filteredCases.Where(
                        c =>
                            matchingCaseIds.Contains(
                                c.Id
                            )
                    );


                filteredCaseIds =
                    filteredCases
                        .Select(c => c.Id)
                        .ToHashSet();


                reportList =
                    reportList
                        .Where(
                            r =>
                                matchingCaseIds.Contains(
                                    r.MedicalCaseId
                                )
                        )
                        .ToList();
            }
        }


        // ========================================================
        // 8. CONFUSION MATRIX
        //
        // Gydytojo struktūrizuota galutinė išvada
        // naudojama kaip palyginimo referencija.
        // ========================================================

        var truePositive =
            comparisons.Count(
                c =>
                    c.DoctorFractureDetected &&
                    c.AIFractureDetected
            );


        var trueNegative =
            comparisons.Count(
                c =>
                    !c.DoctorFractureDetected &&
                    !c.AIFractureDetected
            );


        var falsePositive =
            comparisons.Count(
                c =>
                    !c.DoctorFractureDetected &&
                    c.AIFractureDetected
            );


        var falseNegative =
            comparisons.Count(
                c =>
                    c.DoctorFractureDetected &&
                    !c.AIFractureDetected
            );


        // ========================================================
        // 9. ZONŲ STATISTIKA
        // ========================================================

        var zoneNames = new[]
        {
            "Proximal",
            "Shaft",
            "Distal",
            "Undetermined"
        };


        var zoneStatistics =
            new List<ZoneStatisticsViewModel>();


        foreach (var zoneName in zoneNames)
        {
            var normalizedZone =
                NormalizeZone(zoneName);


            var zoneComparisons =
                comparisons
                    .Where(
                        c =>
                            c.DoctorFractureDetected &&
                            c.AIFractureDetected &&
                            NormalizeZone(
                                c.DoctorZone
                            ) == normalizedZone
                    )
                    .ToList();


            var total =
                zoneComparisons.Count;


            var matches =
                zoneComparisons.Count(
                    c => c.ZoneMatch == true
                );


            var mismatches =
                zoneComparisons.Count(
                    c => c.ZoneMatch == false
                );


            zoneStatistics.Add(
                new ZoneStatisticsViewModel
                {
                    Zone =
                        zoneName,

                    Total =
                        total,

                    Matches =
                        matches,

                    Mismatches =
                        mismatches
                }
            );
        }


        // ========================================================
        // 10. AUDITO ĮVYKIAI
        // ========================================================

        var casesById = cases.ToDictionary(c => c.Id);

        var auditCaseIds = filteredCaseIds.ToList();

        auditPageSize = auditPageSize is 10 or 25 or 50
            ? auditPageSize
            : 10;

        var auditQuery = _context.CaseAuditEvents
            .AsNoTracking()
            .Where(a => auditCaseIds.Contains(a.MedicalCaseId));

        if (dateFrom.HasValue)
        {
            var from = dateFrom.Value.Date;
            auditQuery = auditQuery.Where(a => a.CreatedAt >= from);
        }

        if (dateTo.HasValue)
        {
            var until = dateTo.Value.Date.AddDays(1);
            auditQuery = auditQuery.Where(a => a.CreatedAt < until);
        }

        if (!string.IsNullOrWhiteSpace(doctorName))
        {
            var doctor = doctorName.Trim().ToLower();

            auditQuery = auditQuery.Where(a =>
                a.Source != "Doctor" ||
                (a.ActorName != null &&
                 a.ActorName.ToLower() == doctor));
        }

        if (!string.IsNullOrWhiteSpace(auditSource))
        {
            auditQuery = auditQuery.Where(a => a.Source == auditSource);
        }

        if (!string.IsNullOrWhiteSpace(auditSearch))
        {
            var term = auditSearch.Trim().ToLower();

            var matchingCaseIds = cases
                .Where(c =>
                    (c.PatientCode ?? "").ToLower().Contains(term) ||
                    (c.Title ?? "").ToLower().Contains(term) ||
                    c.Id.ToString() == term)
                .Select(c => c.Id)
                .ToList();

            auditQuery = auditQuery.Where(a =>
                matchingCaseIds.Contains(a.MedicalCaseId) ||
                (a.Summary != null && a.Summary.ToLower().Contains(term)) ||
                (a.Details != null && a.Details.ToLower().Contains(term)) ||
                (a.EventType != null && a.EventType.ToLower().Contains(term)) ||
                (a.ActorName != null && a.ActorName.ToLower().Contains(term)));
        }

        var auditTotal = await auditQuery.CountAsync();

        var auditTotalPages = Math.Max(
            1,
            (int)Math.Ceiling((double)auditTotal / auditPageSize));

        auditPage = Math.Clamp(auditPage, 1, auditTotalPages);

        var filteredAudit = await auditQuery
            .OrderByDescending(a => a.CreatedAt)
            .ThenByDescending(a => a.Id)
            .Skip((auditPage - 1) * auditPageSize)
            .Take(auditPageSize)
            .Select(a => new AuditRawData
            {
                Id = a.Id,
                MedicalCaseId = a.MedicalCaseId,
                EventType = a.EventType,
                Source = a.Source,
                ActorName = a.ActorName,
                Summary = a.Summary,
                Details = a.Details,
                FractureDetected = a.FractureDetected,
                DetectedZone = a.DetectedZone,
                Confidence = a.Confidence,
                CreatedAt = a.CreatedAt
            })
            .ToListAsync();

        ViewData["AuditPage"] = auditPage;
        ViewData["AuditPageSize"] = auditPageSize;
        ViewData["AuditTotal"] = auditTotal;
        ViewData["AuditTotalPages"] = auditTotalPages;
        ViewData["AuditSearch"] = auditSearch;
        ViewData["AuditSource"] = auditSource;

        var auditEvents =
            filteredAudit
                .OrderByDescending(
                    a => a.CreatedAt
                )
                
                .Select(a =>
                {
                    casesById.TryGetValue(
                        a.MedicalCaseId,
                        out var medicalCase
                    );


                    return new AuditEventListItemViewModel
                    {
                        Id =
                            a.Id,

                        MedicalCaseId =
                            a.MedicalCaseId,

                        PatientCode =
                            medicalCase?.PatientCode
                            ?? $"Atvejis #{a.MedicalCaseId}",

                        CaseTitle =
                            medicalCase?.Title
                            ?? string.Empty,

                        EventType =
                            a.EventType,

                        Source =
                            a.Source,

                        ActorName =
                            a.ActorName,

                        Summary =
                            a.Summary,

                        Details =
                            a.Details,

                        FractureDetected =
                            a.FractureDetected,

                        DetectedZone =
                            a.DetectedZone,

                        Confidence =
                            a.Confidence,

                        CreatedAt =
                            a.CreatedAt
                    };
                })
                .ToList();


        // ========================================================
        // 11. GYDYTOJŲ FILTRO PASIRINKIMAI
        // ========================================================

        var doctorOptions =
            reports
                .Where(
                    r =>
                        !string.IsNullOrWhiteSpace(
                            r.AuthorName
                        )
                )
                .Select(
                    r => r.AuthorName
                )
                .Distinct(
                    StringComparer.OrdinalIgnoreCase
                )
                .OrderBy(
                    n => n
                )
                .ToList();


        // ========================================================
        // 12. VIEW MODEL
        // ========================================================

        var filteredCaseList =
            filteredCases.ToList();


        var approvedCount =
            reportList.Count(
                r => r.ApprovedByDoctor
            );


        var submittedCount =
            reportList.Count(
                r => r.SubmittedToESveikata
            );


        var matchCount =
            comparisons.Count(
                c => c.OverallMatch
            );


        var mismatchCount =
            comparisons.Count(
                c => !c.OverallMatch
            );


        var vm =
            new AuditDashboardViewModel
            {
                // FILTERS
                DateFrom =
                    dateFrom,

                DateTo =
                    dateTo,

                DoctorName =
                    doctorName,

                Zone =
                    zone,

                MatchStatus =
                    matchStatus,

                FractureDetected =
                    fractureDetected,


                // COUNTS
                TotalCases =
                    filteredCaseList.Count,

                // Čia skaičiuojame tik tuos atvejus,
                // kuriems turime ir gydytojo galutinę išvadą,
                // ir DI rezultatą.
                TotalWithDoctorConclusion =
                    comparisons.Count,

                TotalApproved =
                    approvedCount,

                TotalSubmittedToESveikata =
                    submittedCount,


                // AI VS DOCTOR
                AIMatches =
                    matchCount,

                AIMismatches =
                    mismatchCount,


                // CONFUSION MATRIX
                TruePositive =
                    truePositive,

                TrueNegative =
                    trueNegative,

                FalsePositive =
                    falsePositive,

                FalseNegative =
                    falseNegative,


                // ZONES
                ZoneStatistics =
                    zoneStatistics,


                // AUDIT
                AuditEvents =
                    auditEvents,


                // OPTIONS
                DoctorOptions =
                    doctorOptions
            };


        return View(vm);
    }


    // ============================================================
    // HELPERS
    // ============================================================

    private static string? NormalizeZone(
        string? zone
    )
    {
        if (string.IsNullOrWhiteSpace(
            zone
        ))
        {
            return null;
        }


        return zone.Trim()
            .ToLowerInvariant() switch
        {
            "proximal" =>
                "proximal",

            "proksimalinė" =>
                "proximal",

            "proksimaline" =>
                "proximal",


            "shaft" =>
                "shaft",

            "diafizė" =>
                "shaft",

            "diafize" =>
                "shaft",


            "distal" =>
                "distal",

            "distalinė" =>
                "distal",

            "distaline" =>
                "distal",


            "undetermined" =>
                "undetermined",

            "nenustatyta" =>
                "undetermined",


            _ =>
                zone.Trim()
                    .ToLowerInvariant()
        };
    }


    // ============================================================
    // INTERNAL DATA TYPES
    // ============================================================

    private sealed class CaseData
    {
        public int Id { get; set; }

        public int? PatientId { get; set; }

        public string PatientCode { get; set; }
            = string.Empty;

        public string Title { get; set; }
            = string.Empty;

        public DateTime CreatedAt { get; set; }
    }


    private sealed class ReportData
    {
        public int Id { get; set; }

        public int MedicalCaseId { get; set; }

        public string AuthorName { get; set; }
            = string.Empty;

        public bool? DoctorFractureDetected { get; set; }

        public string? DoctorDetectedZone { get; set; }

        public bool ReviewedByDoctor { get; set; }

        public bool ApprovedByDoctor { get; set; }

        public bool SubmittedToESveikata { get; set; }

        public DateTime CreatedAt { get; set; }

        public DateTime? UpdatedAt { get; set; }
    }


    private sealed class AIData
    {
        public int Id { get; set; }

        public int MedicalCaseId { get; set; }

        public bool FractureDetected { get; set; }
        public bool? ClassificationFractureDetected { get; set; }
        public bool? DetectorFractureDetected { get; set; }

        public string? ModelVersion { get; set; }

        public double? ModelDisagreementScore { get; set; }

        public double FractureProbability { get; set; }

        public string? DetectedZone { get; set; }

        public double? DetectionConfidence { get; set; }

        public double? FusionScore { get; set; }

        public DateTime StartedAt { get; set; }

        public DateTime? CompletedAt { get; set; }
    }


    private sealed class ComparisonData
    {
        public int MedicalCaseId { get; set; }

        public bool DoctorFractureDetected { get; set; }

        public string? DoctorZone { get; set; }

        public bool AIFractureDetected { get; set; }

        public string? AIZone { get; set; }

        public bool FractureMatch { get; set; }

        public bool? ZoneMatch { get; set; }

        public bool OverallMatch { get; set; }
    }


    private sealed class AuditRawData
    {
        public int Id { get; set; }

        public int MedicalCaseId { get; set; }

        public string EventType { get; set; }
            = string.Empty;

        public string Source { get; set; }
            = string.Empty;

        public string? ActorName { get; set; }

        public string Summary { get; set; }
            = string.Empty;

        public string? Details { get; set; }

        public bool? FractureDetected { get; set; }

        public string? DetectedZone { get; set; }

        public double? Confidence { get; set; }

        public DateTime CreatedAt { get; set; }
    }
}

