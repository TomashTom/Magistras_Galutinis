// using Microsoft.AspNetCore.Mvc;
// using Microsoft.EntityFrameworkCore;
// using RadiologyConsultAI.Domain.Entities;
// using RadiologyConsultAI.Infrastructure.Data;
// using RadiologyConsultAI.Web.Services;
// using RadiologyConsultAI.Web.ViewModels.FinalReports;

// namespace RadiologyConsultAI.Web.Controllers;

// public class FinalReportsController : Controller
// {
//     private readonly ApplicationDbContext _context;
//     private readonly CaseAuditService _auditService;
//     private readonly FinalReportPdfService _pdfService;

//     public FinalReportsController(
//         ApplicationDbContext context,
//         CaseAuditService auditService,
//         FinalReportPdfService pdfService
//     )
//     {
//         _context = context;
//         _auditService = auditService;
//         _pdfService = pdfService;
//     }


//     // ============================================================
//     // EDIT - GET
//     // ============================================================

//     [HttpGet]
//     public async Task<IActionResult> Edit(
//         int medicalCaseId
//     )
//     {
//         var medicalCase = await _context.MedicalCases
//             .AsNoTracking()
//             .Where(c => c.Id == medicalCaseId)
//             .Select(c => new
//             {
//                 c.Id,
//                 c.PatientCode,
//                 c.Title,
//                 c.StudyType,
//                 c.CreatedAt
//             })
//             .FirstOrDefaultAsync();

//         if (medicalCase == null)
//         {
//             return NotFound();
//         }


//         var finalReport = await _context.FinalReports
//             .AsNoTracking()
//             .FirstOrDefaultAsync(
//                 r => r.MedicalCaseId == medicalCaseId
//             );


//         // var latestAI = await _context.AIAnalyses
//         //     .AsNoTracking()
//         //     .Where(a => a.MedicalCaseId == medicalCaseId)
//         //     .OrderByDescending(
//         //         a => a.CompletedAt ?? a.StartedAt
//         //     )
//         //     .FirstOrDefaultAsync();

//         // ================================================
//         // CURRENT PRIMARY IMAGE
//         // ================================================

//         var primaryImageId = await _context.MedicalImages
//             .AsNoTracking()
//             .Where(i =>
//                 i.MedicalCaseId == medicalCaseId &&
//                 i.IsPrimaryForAI
//             )
//             .Select(i => (int?)i.Id)
//             .FirstOrDefaultAsync();


//         // ================================================
//         // AI ANALYSIS FOR CURRENT IMAGE
//         // ================================================

//         var latestAI = await _context.AIAnalyses
//             .AsNoTracking()
//             .Where(a =>
//                 a.MedicalCaseId == medicalCaseId &&
//                 primaryImageId.HasValue &&
//                 a.MedicalImageId == primaryImageId.Value
//             )
//             .OrderByDescending(
//                 a => a.CompletedAt ?? a.StartedAt
//             )
//             .FirstOrDefaultAsync();

//         var vm = new FinalReportViewModel
//         {
//             // CASE
//             MedicalCaseId =
//                 medicalCase.Id,

//             FinalReportId =
//                 finalReport?.Id,

//             PatientCode =
//                 medicalCase.PatientCode,

//             CaseTitle =
//                 medicalCase.Title,

//             StudyType =
//                 medicalCase.StudyType,

//             CaseCreatedAt =
//                 medicalCase.CreatedAt,


//             // REPORT
//             AuthorName =
//                 finalReport?.AuthorName
//                 ?? "Demo gydytojas",

//             ReportText =
//                 finalReport?.ReportText
//                 ?? string.Empty,

//             ReportCreatedAt =
//                 finalReport?.CreatedAt,

//             ReportUpdatedAt =
//                 finalReport?.UpdatedAt,


//             // DOCTOR
//             DoctorFractureDetected =
//                 finalReport?.DoctorFractureDetected,

//             DoctorDetectedZone =
//                 finalReport?.DoctorDetectedZone,


//             // AI
//             HasAIAnalysis =
//                 latestAI != null,

//             AIFractureDetected =
//                 latestAI?.FractureDetected,

//             AIFractureProbability =
//                 latestAI?.FractureProbability,

//             AIDetectedZone =
//                 latestAI?.DetectedZone,

//             AIDetectionConfidence =
//                 latestAI?.DetectionConfidence,

//             AIFusionScore =
//                 latestAI?.FusionScore,


//             // REVIEW
//             ReviewedByDoctor =
//                 finalReport?.ReviewedByDoctor
//                 ?? false,

//             ReviewedByDoctorAt =
//                 finalReport?.ReviewedByDoctorAt,

//             ApprovedByDoctor =
//                 finalReport?.ApprovedByDoctor
//                 ?? false,

//             ApprovedByDoctorAt =
//                 finalReport?.ApprovedByDoctorAt,


//             // E. SVEIKATA
//             SubmittedToESveikata =
//                 finalReport?.SubmittedToESveikata
//                 ?? false,

//             SubmittedToESveikataAt =
//                 finalReport?.SubmittedToESveikataAt,

//             ESveikataReferenceNumber =
//                 finalReport?.ESveikataReferenceNumber
//         };


//         return View(vm);
//     }


//     // ============================================================
//     // EDIT - POST
//     // ============================================================

//     [HttpPost]
//     [ValidateAntiForgeryToken]
//     public async Task<IActionResult> Edit(
//         FinalReportViewModel vm
//     )
//     {
//         if (!ModelState.IsValid)
//         {
//             await ReloadSupportingData(vm);

//             return View(vm);
//         }


//         var existingReport = await _context.FinalReports
//             .FirstOrDefaultAsync(
//                 r => r.MedicalCaseId == vm.MedicalCaseId
//             );


//         if (existingReport == null)
//         {
//             var report = new FinalReport
//             {
//                 MedicalCaseId =
//                     vm.MedicalCaseId,

//                 AuthorName =
//                     vm.AuthorName.Trim(),

//                 ReportText =
//                     vm.ReportText.Trim(),

//                 DoctorFractureDetected =
//                     vm.DoctorFractureDetected,

//                 DoctorDetectedZone =
//                     vm.DoctorDetectedZone,

//                 CreatedAt =
//                     DateTime.UtcNow,

//                 ReviewedByDoctor =
//                     false,

//                 ApprovedByDoctor =
//                     false,

//                 SubmittedToESveikata =
//                     false
//             };


//             _context.FinalReports.Add(
//                 report
//             );


//             await _context.SaveChangesAsync();


//             await _auditService.LogFinalReportSavedAsync(
//                 vm.MedicalCaseId,
//                 report.AuthorName,
//                 report.DoctorFractureDetected,
//                 report.DoctorDetectedZone
//             );
//         }
//         else
//         {
//             if (existingReport.SubmittedToESveikata)
//             {
//                 TempData["ErrorMessage"] =
//                     "Dokumentas jau pažymėtas kaip pateiktas į e. sveikatą, todėl jo redaguoti nebegalima.";

//                 return RedirectToAction(
//                     "Edit",
//                     new
//                     {
//                         medicalCaseId = vm.MedicalCaseId
//                     }
//                 );
//             }


//             var newAuthor =
//                 vm.AuthorName.Trim();

//             var newText =
//                 vm.ReportText.Trim();

//             var newZone =
//                 vm.DoctorDetectedZone;


//             var reportChanged =
//                 existingReport.AuthorName != newAuthor ||
//                 existingReport.ReportText != newText ||
//                 existingReport.DoctorFractureDetected
//                     != vm.DoctorFractureDetected ||
//                 existingReport.DoctorDetectedZone
//                     != newZone;


//             existingReport.AuthorName =
//                 newAuthor;

//             existingReport.ReportText =
//                 newText;

//             existingReport.DoctorFractureDetected =
//                 vm.DoctorFractureDetected;

//             existingReport.DoctorDetectedZone =
//                 newZone;

//             existingReport.UpdatedAt =
//                 DateTime.UtcNow;


//             // Jei gydytojas pakeičia jau peržiūrėtą /
//             // patvirtintą dokumentą, ankstesnis patvirtinimas
//             // nebegali būti laikomas galiojančiu.
//             if (reportChanged)
//             {
//                 existingReport.ReviewedByDoctor =
//                     false;

//                 existingReport.ReviewedByDoctorAt =
//                     null;

//                 existingReport.ApprovedByDoctor =
//                     false;

//                 existingReport.ApprovedByDoctorAt =
//                     null;
//             }


//             await _context.SaveChangesAsync();


//             await _auditService.LogFinalReportSavedAsync(
//                 vm.MedicalCaseId,
//                 existingReport.AuthorName,
//                 existingReport.DoctorFractureDetected,
//                 existingReport.DoctorDetectedZone
//             );
//         }


//         TempData["SuccessMessage"] =
//             "Galutinis tyrimo aprašas išsaugotas.";


//         return RedirectToAction(
//             "Edit",
//             new
//             {
//                 medicalCaseId = vm.MedicalCaseId
//             }
//         );
//     }


//     // ============================================================
//     // MARK REVIEWED
//     // ============================================================

//     [HttpPost]
//     [ValidateAntiForgeryToken]
//     public async Task<IActionResult> MarkReviewed(
//         int medicalCaseId
//     )
//     {
//         var finalReport = await _context.FinalReports
//             .FirstOrDefaultAsync(
//                 r => r.MedicalCaseId == medicalCaseId
//             );


//         if (finalReport == null)
//         {
//             TempData["ErrorMessage"] =
//                 "Pirmiausia reikia išsaugoti galutinį aprašą.";

//             return RedirectToAction(
//                 "Edit",
//                 new
//                 {
//                     medicalCaseId
//                 }
//             );
//         }


//         if (finalReport.SubmittedToESveikata)
//         {
//             TempData["ErrorMessage"] =
//                 "Dokumentas jau pateiktas į e. sveikatą.";

//             return RedirectToAction(
//                 "Edit",
//                 new
//                 {
//                     medicalCaseId
//                 }
//             );
//         }


//         if (finalReport.ReviewedByDoctor)
//         {
//             TempData["SuccessMessage"] =
//                 "Aprašas jau pažymėtas kaip peržiūrėtas gydytojo.";

//             return RedirectToAction(
//                 "Edit",
//                 new
//                 {
//                     medicalCaseId
//                 }
//             );
//         }


//         finalReport.ReviewedByDoctor =
//             true;

//         finalReport.ReviewedByDoctorAt =
//             DateTime.UtcNow;


//         await _context.SaveChangesAsync();


//         await _auditService.LogDoctorReviewedAsync(
//             medicalCaseId,
//             finalReport.AuthorName,
//             finalReport.DoctorFractureDetected,
//             finalReport.DoctorDetectedZone
//         );


//         TempData["SuccessMessage"] =
//             "Aprašas pažymėtas kaip peržiūrėtas gydytojo.";


//         return RedirectToAction(
//             "Edit",
//             new
//             {
//                 medicalCaseId
//             }
//         );
//     }


//     // ============================================================
//     // APPROVE
//     // ============================================================

//     [HttpPost]
//     [ValidateAntiForgeryToken]
//     public async Task<IActionResult> Approve(
//         int medicalCaseId
//     )
//     {
//         var finalReport = await _context.FinalReports
//             .FirstOrDefaultAsync(
//                 r => r.MedicalCaseId == medicalCaseId
//             );


//         if (finalReport == null)
//         {
//             TempData["ErrorMessage"] =
//                 "Pirmiausia reikia išsaugoti galutinį aprašą.";

//             return RedirectToAction(
//                 "Edit",
//                 new
//                 {
//                     medicalCaseId
//                 }
//             );
//         }


//         if (finalReport.SubmittedToESveikata)
//         {
//             TempData["ErrorMessage"] =
//                 "Dokumentas jau pateiktas į e. sveikatą.";

//             return RedirectToAction(
//                 "Edit",
//                 new
//                 {
//                     medicalCaseId
//                 }
//             );
//         }


//         if (!finalReport.ReviewedByDoctor)
//         {
//             TempData["ErrorMessage"] =
//                 "Prieš patvirtinant aprašą jis turi būti pažymėtas kaip peržiūrėtas.";

//             return RedirectToAction(
//                 "Edit",
//                 new
//                 {
//                     medicalCaseId
//                 }
//             );
//         }


//         if (!finalReport.DoctorFractureDetected.HasValue)
//         {
//             TempData["ErrorMessage"] =
//                 "Nurodykite gydytojo išvadą dėl lūžio.";

//             return RedirectToAction(
//                 "Edit",
//                 new
//                 {
//                     medicalCaseId
//                 }
//             );
//         }


//         // Jeigu lūžio nėra, anatominės lūžio zonos reikalauti
//         // nėra logiška.
//         if (finalReport.DoctorFractureDetected == true &&
//             string.IsNullOrWhiteSpace(
//                 finalReport.DoctorDetectedZone
//             ))
//         {
//             TempData["ErrorMessage"] =
//                 "Kai nustatytas lūžis, nurodykite anatominę zoną.";

//             return RedirectToAction(
//                 "Edit",
//                 new
//                 {
//                     medicalCaseId
//                 }
//             );
//         }


//         if (finalReport.ApprovedByDoctor)
//         {
//             TempData["SuccessMessage"] =
//                 "Galutinis aprašas jau patvirtintas gydytojo.";

//             return RedirectToAction(
//                 "Edit",
//                 new
//                 {
//                     medicalCaseId
//                 }
//             );
//         }


//         finalReport.ApprovedByDoctor =
//             true;

//         finalReport.ApprovedByDoctorAt =
//             DateTime.UtcNow;


//         await _context.SaveChangesAsync();


//         await _auditService.LogDoctorApprovedAsync(
//             medicalCaseId,
//             finalReport.AuthorName,
//             finalReport.DoctorFractureDetected,
//             finalReport.DoctorDetectedZone
//         );


//         // ========================================================
//         // DI IR GYDYTOJO PALYGINIMO AUDITAS
//         // ========================================================

//         var latestAI = await _context.AIAnalyses
//             .AsNoTracking()
//             // .Where(
//             //     a => a.MedicalCaseId == medicalCaseId
//             // )
//             .Where(a =>
//                 a.MedicalCaseId == medicalCaseId &&
//                 primaryImageId.HasValue &&
//                 a.MedicalImageId == primaryImageId.Value
// )
//             .OrderByDescending(
//                 a => a.CompletedAt ?? a.StartedAt
//             )
//             .Select(a => new
//             {
//                 a.FractureDetected,
//                 a.DetectedZone,
//                 a.DetectionConfidence,
//                 a.FusionScore
//             })
//             .FirstOrDefaultAsync();


//         if (latestAI != null &&
//             finalReport.DoctorFractureDetected.HasValue)
//         {
//             var fractureMatch =
//                 latestAI.FractureDetected ==
//                 finalReport.DoctorFractureDetected.Value;


//             bool zoneMatch = true;

//             if (latestAI.FractureDetected &&
//                 finalReport.DoctorFractureDetected == true)
//             {
//                 zoneMatch =
//                     NormalizeZone(
//                         latestAI.DetectedZone
//                     ) ==
//                     NormalizeZone(
//                         finalReport.DoctorDetectedZone
//                     );
//             }


//             var overallMatch =
//                 fractureMatch &&
//                 zoneMatch;


//             var aiFractureText =
//                 latestAI.FractureDetected
//                     ? "taip"
//                     : "ne";


//             var doctorFractureText =
//                 finalReport.DoctorFractureDetected == true
//                     ? "taip"
//                     : "ne";


//             var details =
//                 $"DI lūžis: {aiFractureText}; " +
//                 $"gydytojo lūžis: {doctorFractureText}; " +
//                 $"DI zona: {TranslateZone(latestAI.DetectedZone)}; " +
//                 $"gydytojo zona: {TranslateZone(finalReport.DoctorDetectedZone)}.";


//             await _auditService.LogAIComparisonAsync(
//                 medicalCaseId,
//                 overallMatch,
//                 finalReport.DoctorFractureDetected,
//                 finalReport.DoctorDetectedZone,
//                 details
//             );
//         }


//         TempData["SuccessMessage"] =
//             "Galutinis aprašas patvirtintas gydytojo.";


//         return RedirectToAction(
//             "Edit",
//             new
//             {
//                 medicalCaseId
//             }
//         );
//     }


//     // ============================================================
//     // SUBMIT TO E. SVEIKATA
//     // ============================================================

//     [HttpPost]
//     [ValidateAntiForgeryToken]
//     public async Task<IActionResult> SubmitToESveikata(
//         int medicalCaseId
//     )
//     {
//         var finalReport = await _context.FinalReports
//             .FirstOrDefaultAsync(
//                 r => r.MedicalCaseId == medicalCaseId
//             );


//         if (finalReport == null)
//         {
//             TempData["ErrorMessage"] =
//                 "Pirmiausia reikia parengti galutinį tyrimo aprašą.";

//             return RedirectToAction(
//                 "Edit",
//                 new
//                 {
//                     medicalCaseId
//                 }
//             );
//         }


//         if (!finalReport.ApprovedByDoctor)
//         {
//             TempData["ErrorMessage"] =
//                 "Prieš pateikiant į e. sveikatą galutinis aprašas turi būti patvirtintas gydytojo.";

//             return RedirectToAction(
//                 "Edit",
//                 new
//                 {
//                     medicalCaseId
//                 }
//             );
//         }


//         if (finalReport.SubmittedToESveikata)
//         {
//             TempData["SuccessMessage"] =
//                 "Galutinis aprašas jau pateiktas į e. sveikatą.";

//             return RedirectToAction(
//                 "Edit",
//                 new
//                 {
//                     medicalCaseId
//                 }
//             );
//         }


//         finalReport.SubmittedToESveikata =
//             true;

//         finalReport.SubmittedToESveikataAt =
//             DateTime.UtcNow;

//         finalReport.ESveikataReferenceNumber =
//             GenerateDemoESveikataReference();


//         await _context.SaveChangesAsync();


//         await _auditService.LogSubmittedToESveikataAsync(
//             medicalCaseId,
//             finalReport.AuthorName,
//             finalReport.ESveikataReferenceNumber
//         );


//         TempData["SuccessMessage"] =
//             "Galutinis aprašas pateiktas į e. sveikatą (demonstracinė imitacija).";


//         return RedirectToAction(
//             "Edit",
//             new
//             {
//                 medicalCaseId
//             }
//         );
//     }


//     // ============================================================
//     // EXPORT PDF
//     // ============================================================

//     [HttpGet]
//     public async Task<IActionResult> ExportPdf(
//         int medicalCaseId
//     )
//     {
//         // --------------------------------------------------------
//         // CASE
//         // --------------------------------------------------------

//         var medicalCase = await _context.MedicalCases
//             .AsNoTracking()
//             .Where(
//                 c => c.Id == medicalCaseId
//             )
//             .Select(c => new
//             {
//                 c.Id,
//                 c.PatientCode,
//                 c.Title,
//                 c.StudyType,
//                 c.CreatedAt
//             })
//             .FirstOrDefaultAsync();


//         if (medicalCase == null)
//         {
//             return NotFound();
//         }


//         // --------------------------------------------------------
//         // FINAL REPORT
//         // --------------------------------------------------------

//         var finalReport = await _context.FinalReports
//             .AsNoTracking()
//             .FirstOrDefaultAsync(
//                 r => r.MedicalCaseId == medicalCaseId
//             );


//         if (finalReport == null)
//         {
//             TempData["ErrorMessage"] =
//                 "Pirmiausia reikia parengti galutinį tyrimo aprašą.";

//             return RedirectToAction(
//                 "Details",
//                 "Cases",
//                 new
//                 {
//                     id = medicalCaseId
//                 }
//             );
//         }


//         // --------------------------------------------------------
//         // LATEST AI ANALYSIS
//         // --------------------------------------------------------

//         var latestAI = await _context.AIAnalyses
//             .AsNoTracking()
//             .Where(
//                 a => a.MedicalCaseId == medicalCaseId
//             )
//             .OrderByDescending(
//                 a => a.CompletedAt ?? a.StartedAt
//             )
//             .Select(a => new
//             {
//                 a.FractureDetected,
//                 a.FractureProbability,
//                 a.DetectedZone,
//                 a.DetectionConfidence,
//                 a.FusionScore
//             })
//             .FirstOrDefaultAsync();


//         // --------------------------------------------------------
//         // CONSULTATIONS
//         // --------------------------------------------------------

//         var consultations = await _context.MedicalConsultations
//             .AsNoTracking()
//             .Where(
//                 c => c.MedicalCaseId == medicalCaseId
//             )
//             .OrderBy(
//                 c => c.RequestedAt
//             )
//             .Select(c => new FinalReportPdfConsultation
//             {
//                 ConsultantName =
//                     c.ConsultantName,

//                 ConsultantSpecialty =
//                     c.ConsultantSpecialty,

//                 Question =
//                     c.Question,

//                 Response =
//                     c.Response,

//                 Recommendation =
//                     c.Recommendation,

//                 RequestedAt =
//                     c.RequestedAt,

//                 RespondedAt =
//                     c.RespondedAt
//             })
//             .ToListAsync();


//         // --------------------------------------------------------
//         // PDF DATA
//         // --------------------------------------------------------

//         var pdfData =
//             new FinalReportPdfData
//             {
//                 // CASE
//                 MedicalCaseId =
//                     medicalCase.Id,

//                 PatientCode =
//                     medicalCase.PatientCode,

//                 CaseTitle =
//                     medicalCase.Title,

//                 StudyType =
//                     medicalCase.StudyType.ToString(),

//                 CaseCreatedAt =
//                     medicalCase.CreatedAt,


//                 // REPORT
//                 AuthorName =
//                     finalReport.AuthorName,

//                 ReportText =
//                     finalReport.ReportText,

//                 ReportCreatedAt =
//                     finalReport.CreatedAt,

//                 ReportUpdatedAt =
//                     finalReport.UpdatedAt,


//                 // DOCTOR
//                 DoctorFractureDetected =
//                     finalReport.DoctorFractureDetected,

//                 DoctorDetectedZone =
//                     finalReport.DoctorDetectedZone,


//                 // AI
//                 HasAIAnalysis =
//                     latestAI != null,

//                 AIFractureDetected =
//                     latestAI?.FractureDetected,

//                 AIFractureProbability =
//                     latestAI?.FractureProbability,

//                 AIDetectedZone =
//                     latestAI?.DetectedZone,

//                 AIDetectionConfidence =
//                     latestAI?.DetectionConfidence,

//                 AIFusionScore =
//                     latestAI?.FusionScore,


//                 // CONSULTATIONS
//                 Consultations =
//                     consultations,


//                 // REVIEW / APPROVAL
//                 ReviewedByDoctor =
//                     finalReport.ReviewedByDoctor,

//                 ReviewedByDoctorAt =
//                     finalReport.ReviewedByDoctorAt,

//                 ApprovedByDoctor =
//                     finalReport.ApprovedByDoctor,

//                 ApprovedByDoctorAt =
//                     finalReport.ApprovedByDoctorAt,


//                 // E. SVEIKATA
//                 SubmittedToESveikata =
//                     finalReport.SubmittedToESveikata,

//                 SubmittedToESveikataAt =
//                     finalReport.SubmittedToESveikataAt,

//                 ESveikataReferenceNumber =
//                     finalReport.ESveikataReferenceNumber
//             };


//         // --------------------------------------------------------
//         // GENERATE PDF
//         // --------------------------------------------------------

//         var pdfBytes =
//             _pdfService.Generate(
//                 pdfData
//             );


//         var safePatientCode =
//             MakeSafeFileNamePart(
//                 medicalCase.PatientCode
//             );


//         var fileName =
//             $"RadiologyConsultAI_{safePatientCode}_Atvejis_{medicalCase.Id}.pdf";


//         return File(
//             pdfBytes,
//             "application/pdf",
//             fileName
//         );
//     }


//     // ============================================================
//     // SUPPORTING DATA
//     // ============================================================

//     private async Task ReloadSupportingData(
//         FinalReportViewModel vm
//     )
//     {
//         var medicalCase = await _context.MedicalCases
//             .AsNoTracking()
//             .Where(
//                 c => c.Id == vm.MedicalCaseId
//             )
//             .Select(c => new
//             {
//                 c.PatientCode,
//                 c.Title,
//                 c.StudyType,
//                 c.CreatedAt
//             })
//             .FirstOrDefaultAsync();


//         if (medicalCase == null)
//         {
//             return;
//         }


//         vm.PatientCode =
//             medicalCase.PatientCode;

//         vm.CaseTitle =
//             medicalCase.Title;

//         vm.StudyType =
//             medicalCase.StudyType;

//         vm.CaseCreatedAt =
//             medicalCase.CreatedAt;


//         var finalReport = await _context.FinalReports
//             .AsNoTracking()
//             .FirstOrDefaultAsync(
//                 r => r.MedicalCaseId == vm.MedicalCaseId
//             );


//         if (finalReport != null)
//         {
//             vm.FinalReportId =
//                 finalReport.Id;

//             vm.ReportCreatedAt =
//                 finalReport.CreatedAt;

//             vm.ReportUpdatedAt =
//                 finalReport.UpdatedAt;

//             vm.ReviewedByDoctor =
//                 finalReport.ReviewedByDoctor;

//             vm.ReviewedByDoctorAt =
//                 finalReport.ReviewedByDoctorAt;

//             vm.ApprovedByDoctor =
//                 finalReport.ApprovedByDoctor;

//             vm.ApprovedByDoctorAt =
//                 finalReport.ApprovedByDoctorAt;

//             vm.SubmittedToESveikata =
//                 finalReport.SubmittedToESveikata;

//             vm.SubmittedToESveikataAt =
//                 finalReport.SubmittedToESveikataAt;

//             vm.ESveikataReferenceNumber =
//                 finalReport.ESveikataReferenceNumber;
//         }


//         var latestAI = await _context.AIAnalyses
//             .AsNoTracking()
//             .Where(
//                 a => a.MedicalCaseId == vm.MedicalCaseId
//             )
//             .OrderByDescending(
//                 a => a.CompletedAt ?? a.StartedAt
//             )
//             .FirstOrDefaultAsync();


//         vm.HasAIAnalysis =
//             latestAI != null;

//         vm.AIFractureDetected =
//             latestAI?.FractureDetected;

//         vm.AIFractureProbability =
//             latestAI?.FractureProbability;

//         vm.AIDetectedZone =
//             latestAI?.DetectedZone;

//         vm.AIDetectionConfidence =
//             latestAI?.DetectionConfidence;

//         vm.AIFusionScore =
//             latestAI?.FusionScore;
//     }


//     // ============================================================
//     // ZONE HELPERS
//     // ============================================================

//     private static string? NormalizeZone(
//         string? zone
//     )
//     {
//         if (string.IsNullOrWhiteSpace(zone))
//         {
//             return null;
//         }


//         return zone.Trim()
//             .ToLowerInvariant() switch
//         {
//             "proximal" => "proximal",
//             "proksimalinė" => "proximal",
//             "proksimaline" => "proximal",

//             "shaft" => "shaft",
//             "diafizė" => "shaft",
//             "diafize" => "shaft",

//             "distal" => "distal",
//             "distalinė" => "distal",
//             "distaline" => "distal",

//             "undetermined" => "undetermined",
//             "nenustatyta" => "undetermined",

//             _ => zone.Trim()
//                 .ToLowerInvariant()
//         };
//     }


//     private static string TranslateZone(
//         string? zone
//     )
//     {
//         return NormalizeZone(zone) switch
//         {
//             "proximal" => "proksimalinė",
//             "shaft" => "diafizė",
//             "distal" => "distalinė",
//             "undetermined" => "nenustatyta",
//             _ => "nenurodyta"
//         };
//     }


//     // ============================================================
//     // FILE NAME HELPER
//     // ============================================================

//     private static string MakeSafeFileNamePart(
//         string? value
//     )
//     {
//         if (string.IsNullOrWhiteSpace(value))
//         {
//             return "Atvejis";
//         }


//         var invalidCharacters =
//             Path.GetInvalidFileNameChars();


//         var safeCharacters =
//             value.Trim()
//                 .Select(
//                     character =>
//                         invalidCharacters.Contains(character)
//                             ? '_'
//                             : character
//                 )
//                 .ToArray();


//         return new string(
//             safeCharacters
//         );
//     }


//     // ============================================================
//     // DEMO E. SVEIKATA REFERENCE
//     // ============================================================

//     private static string GenerateDemoESveikataReference()
//     {
//         var shortId = Guid.NewGuid()
//             .ToString("N")[..8]
//             .ToUpperInvariant();


//         return
//             $"ESV-DEMO-{DateTime.UtcNow:yyyyMMdd}-{shortId}";
//     }
// }



using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;
using RadiologyConsultAI.Domain.Entities;
using RadiologyConsultAI.Infrastructure.Data;
using RadiologyConsultAI.Web.Services;
using RadiologyConsultAI.Web.ViewModels.FinalReports;

namespace RadiologyConsultAI.Web.Controllers;

public class FinalReportsController : Controller
{
    private readonly ApplicationDbContext _context;
    private readonly CaseAuditService _auditService;
    private readonly FinalReportPdfService _pdfService;

    public FinalReportsController(
        ApplicationDbContext context,
        CaseAuditService auditService,
        FinalReportPdfService pdfService)
    {
        _context = context;
        _auditService = auditService;
        _pdfService = pdfService;
    }

    // ============================================================
    // CURRENT PRIMARY IMAGE
    // ============================================================

    private async Task<int?> GetPrimaryImageIdAsync(int medicalCaseId)
    {
        return await _context.MedicalImages
            .AsNoTracking()
            .Where(i =>
                i.MedicalCaseId == medicalCaseId &&
                i.IsPrimaryForAI)
            .Select(i => (int?)i.Id)
            .FirstOrDefaultAsync();
    }

    // ============================================================
    // CURRENT IMAGE AI
    // ============================================================

    private async Task<AIAnalysis?> GetCurrentAIAsync(int medicalCaseId)
    {
        var primaryImageId =
            await GetPrimaryImageIdAsync(medicalCaseId);

        if (!primaryImageId.HasValue)
        {
            return null;
        }

        return await _context.AIAnalyses
            .AsNoTracking()
            .Where(a =>
                a.MedicalCaseId == medicalCaseId &&
                a.MedicalImageId == primaryImageId.Value)
            .OrderByDescending(a =>
                a.CompletedAt ?? a.StartedAt)
            .FirstOrDefaultAsync();
    }

    // ============================================================
    // EDIT - GET
    // ============================================================

    [HttpGet]
    public async Task<IActionResult> Edit(int medicalCaseId)
    {
        var medicalCase = await _context.MedicalCases
            .AsNoTracking()
            .Where(c => c.Id == medicalCaseId)
            .Select(c => new
            {
                c.Id,
                c.PatientId,
                PatientCode = c.Patient != null ? c.Patient.PatientCode : c.PatientCode,
                c.Title,
                c.StudyType,
                c.CreatedAt
            })
            .FirstOrDefaultAsync();

        if (medicalCase == null)
        {
            return NotFound();
        }

        var finalReport = await _context.FinalReports
            .AsNoTracking()
            .FirstOrDefaultAsync(
                r => r.MedicalCaseId == medicalCaseId);

        var latestAI =
            await GetCurrentAIAsync(medicalCaseId);

        var vm = new FinalReportViewModel
        {
            // CASE
            MedicalCaseId = medicalCase.Id,
            FinalReportId = finalReport?.Id,
            PatientCode = medicalCase.PatientCode,
            PatientId = medicalCase.PatientId,
            CaseTitle = medicalCase.Title,
            StudyType = medicalCase.StudyType,
            CaseCreatedAt = medicalCase.CreatedAt,

            // REPORT
            AuthorName = finalReport?.AuthorName ?? "Demo gydytojas",
            ReportText = finalReport?.ReportText ?? string.Empty,
            ReportCreatedAt = finalReport?.CreatedAt,
            ReportUpdatedAt = finalReport?.UpdatedAt,

            // DOCTOR
            DoctorFractureDetected = finalReport?.DoctorFractureDetected,
            DoctorDetectedZone = finalReport?.DoctorDetectedZone,

            // AI
            HasAIAnalysis = latestAI != null,
            AIFractureDetected = GetIntegratedAIFractureDecision(
                latestAI?.ClassificationFractureDetected,
                latestAI?.FractureDetected,
                latestAI?.DetectorFractureDetected,
                latestAI?.ModelVersion),
            AIFractureProbability = latestAI?.FractureProbability,
            AIDetectedZone = latestAI?.DetectedZone,
            AIDetectionConfidence = latestAI?.DetectionConfidence,
            AIFusionScore = latestAI?.FusionScore,
            AIModelVersion = latestAI?.ModelVersion,
            AIClassificationThreshold = latestAI?.ClassificationThreshold,
            AIClassificationMargin = latestAI?.ClassificationMargin,
            AIModelDisagreementScore = latestAI?.ModelDisagreementScore,
            AILocalizationAvailable = latestAI?.LocalizationAvailable,
            AILocalizationEvidenceStatus = latestAI?.LocalizationEvidenceStatus,
            AIDetectorCandidateCount = latestAI?.DetectorCandidateCount,
            AIAnatomyAvailable = latestAI?.AnatomyAvailable,
            AIGradCamAvailable = latestAI?.GradCamAvailable,
            AIZoneConfidence = latestAI?.ZoneConfidence,
            AIZoneMargin = latestAI?.ZoneMargin,
            AIZoneEvidence = latestAI?.ZoneEvidence,
            AITotalInferenceMs = latestAI?.TotalInferenceMs,
            AIClinicalValidationCompleted = latestAI?.ClinicalValidationCompleted,

            // REVIEW
            ReviewedByDoctor = finalReport?.ReviewedByDoctor ?? false,
            ReviewedByDoctorAt = finalReport?.ReviewedByDoctorAt,

            // APPROVAL
            ApprovedByDoctor = finalReport?.ApprovedByDoctor ?? false,
            ApprovedByDoctorAt = finalReport?.ApprovedByDoctorAt,

            // E. SVEIKATA
            SubmittedToESveikata =
                finalReport?.SubmittedToESveikata ?? false,

            SubmittedToESveikataAt =
                finalReport?.SubmittedToESveikataAt,

            ESveikataReferenceNumber =
                finalReport?.ESveikataReferenceNumber
        };

        return View(vm);
    }

    // ============================================================
    // EDIT - POST
    // ============================================================

    [HttpPost]
    [ValidateAntiForgeryToken]
    public async Task<IActionResult> Edit(FinalReportViewModel vm)
    {
        if (!ModelState.IsValid)
        {
            await ReloadSupportingData(vm);
            return View(vm);
        }

        var medicalCaseExists = await _context.MedicalCases
            .AnyAsync(c => c.Id == vm.MedicalCaseId);

        if (!medicalCaseExists)
        {
            return NotFound();
        }

        var existingReport = await _context.FinalReports
            .FirstOrDefaultAsync(
                r => r.MedicalCaseId == vm.MedicalCaseId);

        if (existingReport == null)
        {
            var report = new FinalReport
            {
                MedicalCaseId = vm.MedicalCaseId,
                AuthorName = vm.AuthorName.Trim(),
                ReportText = vm.ReportText.Trim(),
                DoctorFractureDetected = vm.DoctorFractureDetected,
                DoctorDetectedZone = vm.DoctorDetectedZone,
                CreatedAt = DateTime.UtcNow,
                ReviewedByDoctor = false,
                ApprovedByDoctor = false,
                SubmittedToESveikata = false
            };

            _context.FinalReports.Add(report);

            await _context.SaveChangesAsync();

            await _auditService.LogFinalReportSavedAsync(
                vm.MedicalCaseId,
                report.AuthorName,
                report.DoctorFractureDetected,
                report.DoctorDetectedZone);
        }
        else
        {
            if (existingReport.SubmittedToESveikata)
            {
                TempData["ErrorMessage"] =
                    global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Report.EditLocked", "Dokumentas jau pateiktas į e. sveikatą, todėl jo redaguoti nebegalima.");

                return RedirectToAction(
                    nameof(Edit),
                    new { medicalCaseId = vm.MedicalCaseId });
            }

            var newAuthor = vm.AuthorName.Trim();
            var newText = vm.ReportText.Trim();
            var newZone = vm.DoctorDetectedZone;

            var reportChanged =
                existingReport.AuthorName != newAuthor ||
                existingReport.ReportText != newText ||
                existingReport.DoctorFractureDetected !=
                    vm.DoctorFractureDetected ||
                existingReport.DoctorDetectedZone != newZone;

            existingReport.AuthorName = newAuthor;
            existingReport.ReportText = newText;
            existingReport.DoctorFractureDetected =
                vm.DoctorFractureDetected;
            existingReport.DoctorDetectedZone = newZone;
            existingReport.UpdatedAt = DateTime.UtcNow;

            if (reportChanged)
            {
                // Po pakeitimų būtina peržiūrėti ir patvirtinti iš naujo.
                existingReport.ReviewedByDoctor = false;
                existingReport.ReviewedByDoctorAt = null;
                existingReport.ApprovedByDoctor = false;
                existingReport.ApprovedByDoctorAt = null;
            }

            await _context.SaveChangesAsync();

            await _auditService.LogFinalReportSavedAsync(
                vm.MedicalCaseId,
                existingReport.AuthorName,
                existingReport.DoctorFractureDetected,
                existingReport.DoctorDetectedZone);
        }

        TempData["SuccessMessage"] =
            global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Report.Saved", "Galutinis tyrimo aprašas išsaugotas.");

        return RedirectToAction(
            nameof(Edit),
            new { medicalCaseId = vm.MedicalCaseId });
    }

    // ============================================================
    // MARK REVIEWED
    // ============================================================

    [HttpPost]
    [ValidateAntiForgeryToken]
    public async Task<IActionResult> MarkReviewed(int medicalCaseId)
    {
        var finalReport = await _context.FinalReports
            .FirstOrDefaultAsync(
                r => r.MedicalCaseId == medicalCaseId);

        if (finalReport == null)
        {
            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Report.SaveFirst", "Pirmiausia reikia išsaugoti galutinį aprašą.");

            return RedirectToAction(
                nameof(Edit), new { medicalCaseId });
        }

        if (finalReport.SubmittedToESveikata)
        {
            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Report.AlreadySubmitted", "Dokumentas jau pateiktas į e. sveikatą.");

            return RedirectToAction(
                nameof(Edit), new { medicalCaseId });
        }

        if (finalReport.ApprovedByDoctor)
        {
            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Report.ReviewLocked", "Patvirtinto aprašo peržiūros būsenos keisti negalima.");

            return RedirectToAction(
                nameof(Edit), new { medicalCaseId });
        }

        if (finalReport.ReviewedByDoctor)
        {
            TempData["SuccessMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Report.AlreadyReviewed", "Aprašas jau pažymėtas kaip peržiūrėtas gydytojo.");

            return RedirectToAction(
                nameof(Edit), new { medicalCaseId });
        }

        finalReport.ReviewedByDoctor = true;
        finalReport.ReviewedByDoctorAt = DateTime.UtcNow;

        await _context.SaveChangesAsync();

        await _auditService.LogDoctorReviewedAsync(
            medicalCaseId,
            finalReport.AuthorName,
            finalReport.DoctorFractureDetected,
            finalReport.DoctorDetectedZone);

        TempData["SuccessMessage"] =
            global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Report.Reviewed", "Aprašas pažymėtas kaip peržiūrėtas gydytojo.");

        return RedirectToAction(
            nameof(Edit), new { medicalCaseId });
    }

    // ============================================================
    // APPROVE
    // ============================================================

    [HttpPost]
    [ValidateAntiForgeryToken]
    public async Task<IActionResult> Approve(int medicalCaseId)
    {
        var finalReport = await _context.FinalReports
            .FirstOrDefaultAsync(
                r => r.MedicalCaseId == medicalCaseId);

        if (finalReport == null)
        {
            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Report.SaveFirst", "Pirmiausia reikia išsaugoti galutinį aprašą.");

            return RedirectToAction(
                nameof(Edit), new { medicalCaseId });
        }

        if (finalReport.SubmittedToESveikata)
        {
            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Report.AlreadySubmitted", "Dokumentas jau pateiktas į e. sveikatą.");

            return RedirectToAction(
                nameof(Edit), new { medicalCaseId });
        }

        if (finalReport.ApprovedByDoctor)
        {
            TempData["SuccessMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Report.AlreadyApproved", "Galutinis aprašas jau patvirtintas gydytojo.");

            return RedirectToAction(
                nameof(Edit), new { medicalCaseId });
        }

        if (!finalReport.ReviewedByDoctor)
        {
            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Report.ReviewRequired", "Prieš patvirtinant aprašą jis turi būti pažymėtas kaip peržiūrėtas.");

            return RedirectToAction(
                nameof(Edit), new { medicalCaseId });
        }

        if (!finalReport.DoctorFractureDetected.HasValue)
        {
            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Validation.PhysicianConclusion", "Nurodykite gydytojo išvadą dėl lūžio.");

            return RedirectToAction(
                nameof(Edit), new { medicalCaseId });
        }

        if (finalReport.DoctorFractureDetected == true &&
            string.IsNullOrWhiteSpace(finalReport.DoctorDetectedZone))
        {
            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Validation.AnatomicalZone", "Kai nustatytas lūžis, nurodykite anatominę zoną.");

            return RedirectToAction(
                nameof(Edit), new { medicalCaseId });
        }

        // Dabartinės rentgenogramos DI analizė.
        var latestAI =
            await GetCurrentAIAsync(medicalCaseId);

        // Gydytojo patvirtinimas yra atskiras klinikinis veiksmas.
        // Jis gali būti atliktas ir neturint DI rezultato.
        finalReport.ApprovedByDoctor = true;
        finalReport.ApprovedByDoctorAt = DateTime.UtcNow;

        await _context.SaveChangesAsync();

        await _auditService.LogDoctorApprovedAsync(
            medicalCaseId,
            finalReport.AuthorName,
            finalReport.DoctorFractureDetected,
            finalReport.DoctorDetectedZone);

        // ========================================================
        // AI VS DOCTOR AUDIT
        // ========================================================

        if (latestAI != null &&
            finalReport.DoctorFractureDetected.HasValue)
        {
            var denseNetFracture =
                latestAI.ClassificationFractureDetected ??
                latestAI.FractureDetected;

            var detectorFracture =
                latestAI.DetectorFractureDetected;

            // Palyginimą atliekame tik turėdami abu modelių sprendimus.
            if (detectorFracture.HasValue)
            {
                var integratedFractureDetected =
                    denseNetFracture || detectorFracture.Value;

                var fractureMatch =
                    integratedFractureDetected ==
                    finalReport.DoctorFractureDetected.Value;

                bool zoneMatch = true;

                if (integratedFractureDetected &&
                    finalReport.DoctorFractureDetected == true)
                {
                    // Zonų palyginimas atliekamas tik jei
                    // abi pusės pateikė nustatomą zoną.
                    var aiZone = NormalizeZone(latestAI.DetectedZone);
                    var doctorZone =
                        NormalizeZone(finalReport.DoctorDetectedZone);

                    zoneMatch =
                        aiZone != null &&
                        doctorZone != null &&
                        aiZone != "undetermined" &&
                        doctorZone != "undetermined" &&
                        aiZone == doctorZone;
                }

                var overallMatch =
                    fractureMatch && zoneMatch;

                var aiFractureText =
                    integratedFractureDetected ? "taip" : "ne";

                var doctorFractureText =
                    finalReport.DoctorFractureDetected == true
                        ? "taip"
                        : "ne";

                var details =
                    $"Integruotas DI lūžis: {aiFractureText}; " +
                    $"gydytojo lūžis: {doctorFractureText}; " +
                    $"DI zona: {TranslateZone(latestAI.DetectedZone)}; " +
                    $"gydytojo zona: {TranslateZone(finalReport.DoctorDetectedZone)}.";

                await _auditService.LogAIComparisonAsync(
                    medicalCaseId,
                    overallMatch,
                    finalReport.DoctorFractureDetected,
                    finalReport.DoctorDetectedZone,
                    details);
            }
        }

        TempData["SuccessMessage"] =
            global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Report.Approved", "Galutinis aprašas patvirtintas gydytojo.");

        return RedirectToAction(
            nameof(Edit), new { medicalCaseId });
    }

    // ============================================================
    // SUBMIT TO E. SVEIKATA
    // ============================================================

    [HttpPost]
    [ValidateAntiForgeryToken]
    public async Task<IActionResult> SubmitToESveikata(int medicalCaseId)
    {
        var finalReport = await _context.FinalReports
            .FirstOrDefaultAsync(
                r => r.MedicalCaseId == medicalCaseId);

        if (finalReport == null)
        {
            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Report.PrepareFirst", "Pirmiausia reikia parengti galutinį tyrimo aprašą.");

            return RedirectToAction(
                nameof(Edit), new { medicalCaseId });
        }

        if (!finalReport.ApprovedByDoctor)
        {
            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Report.ApprovalRequired", "Prieš pateikiant į e. sveikatą galutinis aprašas turi būti patvirtintas gydytojo.");

            return RedirectToAction(
                nameof(Edit), new { medicalCaseId });
        }

        if (finalReport.SubmittedToESveikata)
        {
            TempData["SuccessMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Report.SubmittedPreviously", "Galutinis aprašas jau pateiktas į e. sveikatą.");

            return RedirectToAction(
                nameof(Edit), new { medicalCaseId });
        }

        finalReport.SubmittedToESveikata = true;
        finalReport.SubmittedToESveikataAt = DateTime.UtcNow;
        finalReport.ESveikataReferenceNumber =
            GenerateDemoESveikataReference();

        await _context.SaveChangesAsync();

        await _auditService.LogSubmittedToESveikataAsync(
            medicalCaseId,
            finalReport.AuthorName,
            finalReport.ESveikataReferenceNumber);

        TempData["SuccessMessage"] =
            global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Report.SubmittedDemo", "Galutinis aprašas pateiktas į e. sveikatą (demonstracinė imitacija).");

        return RedirectToAction(
            nameof(Edit), new { medicalCaseId });
    }

    // ============================================================
    // EXPORT PDF
    // ============================================================

    [HttpGet]
    public async Task<IActionResult> ExportPdf(int medicalCaseId)
    {
        var medicalCase = await _context.MedicalCases
            .AsNoTracking()
            .Where(c => c.Id == medicalCaseId)
            .Select(c => new
            {
                c.Id,
                PatientCode = c.Patient != null ? c.Patient.PatientCode : c.PatientCode,
                c.Title,
                c.StudyType,
                c.CreatedAt
            })
            .FirstOrDefaultAsync();

        if (medicalCase == null)
        {
            return NotFound();
        }

        var finalReport = await _context.FinalReports
            .AsNoTracking()
            .FirstOrDefaultAsync(
                r => r.MedicalCaseId == medicalCaseId);

        if (finalReport == null)
        {
            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Report.PrepareFirst", "Pirmiausia reikia parengti galutinį tyrimo aprašą.");

            return RedirectToAction(
                "Details",
                "Cases",
                new { id = medicalCaseId });
        }

        // Tik dabartinės rentgenogramos analizė.
        var latestAI =
            await GetCurrentAIAsync(medicalCaseId);

        var consultations = await _context.MedicalConsultations
            .AsNoTracking()
            .Where(c => c.MedicalCaseId == medicalCaseId)
            .OrderBy(c => c.RequestedAt)
            .Select(c => new FinalReportPdfConsultation
            {
                ConsultantName = c.ConsultantName,
                ConsultantSpecialty = c.ConsultantSpecialty,
                Question = c.Question,
                Response = c.Response,
                Recommendation = c.Recommendation,
                RequestedAt = c.RequestedAt,
                RespondedAt = c.RespondedAt
            })
            .ToListAsync();

        var pdfData = new FinalReportPdfData
        {
            // CASE
            MedicalCaseId = medicalCase.Id,
            PatientCode = medicalCase.PatientCode,
            CaseTitle = medicalCase.Title,
            StudyType = medicalCase.StudyType.ToString(),
            CaseCreatedAt = medicalCase.CreatedAt,

            // REPORT
            AuthorName = finalReport.AuthorName,
            ReportText = finalReport.ReportText,
            ReportCreatedAt = finalReport.CreatedAt,
            ReportUpdatedAt = finalReport.UpdatedAt,

            // DOCTOR
            DoctorFractureDetected =
                finalReport.DoctorFractureDetected,

            DoctorDetectedZone =
                finalReport.DoctorDetectedZone,

            // AI
            HasAIAnalysis = latestAI != null,
            AIFractureDetected = GetIntegratedAIFractureDecision(
                latestAI?.ClassificationFractureDetected,
                latestAI?.FractureDetected,
                latestAI?.DetectorFractureDetected,
                latestAI?.ModelVersion),
            AIClassificationFractureDetected =
                latestAI == null
                    ? null
                    : (latestAI.ClassificationFractureDetected
                       ?? latestAI.FractureDetected),

            AIDetectorFractureDetected =
                latestAI?.DetectorFractureDetected,

            AIFractureProbability = latestAI?.FractureProbability,
            AIDetectedZone = latestAI?.DetectedZone,
            AIDetectionConfidence = latestAI?.DetectionConfidence,
            AIFusionScore = latestAI?.FusionScore,
            AIModelVersion = latestAI?.ModelVersion,
            AIClassificationThreshold = latestAI?.ClassificationThreshold,
            AIClassificationMargin = latestAI?.ClassificationMargin,
            AIModelDisagreementScore = latestAI?.ModelDisagreementScore,
            AILocalizationAvailable = latestAI?.LocalizationAvailable,
            AILocalizationEvidenceStatus = latestAI?.LocalizationEvidenceStatus,
            AIDetectorCandidateCount = latestAI?.DetectorCandidateCount,
            AIAnatomyAvailable = latestAI?.AnatomyAvailable,
            AIGradCamAvailable = latestAI?.GradCamAvailable,
            AIZoneConfidence = latestAI?.ZoneConfidence,
            AIZoneMargin = latestAI?.ZoneMargin,
            AIZoneEvidence = latestAI?.ZoneEvidence,
            AITotalInferenceMs = latestAI?.TotalInferenceMs,
            AIClinicalValidationCompleted = latestAI?.ClinicalValidationCompleted,

            // CONSULTATIONS
            Consultations = consultations,

            // REVIEW / APPROVAL
            ReviewedByDoctor = finalReport.ReviewedByDoctor,
            ReviewedByDoctorAt = finalReport.ReviewedByDoctorAt,
            ApprovedByDoctor = finalReport.ApprovedByDoctor,
            ApprovedByDoctorAt = finalReport.ApprovedByDoctorAt,

            // E. SVEIKATA
            SubmittedToESveikata =
                finalReport.SubmittedToESveikata,

            SubmittedToESveikataAt =
                finalReport.SubmittedToESveikataAt,

            ESveikataReferenceNumber =
                finalReport.ESveikataReferenceNumber
        };

        // Resolve images belonging to the same AI analysis.
        if (latestAI != null)
        {
            pdfData.AIAnalysisId = latestAI.Id;
            pdfData.AICompletedAt = latestAI.CompletedAt;

            var webEnvironment =
                HttpContext.RequestServices.GetRequiredService<
                    Microsoft.AspNetCore.Hosting.IWebHostEnvironment>();

            var webRoot = webEnvironment.WebRootPath;

            var aiOutputRoot = Path.GetFullPath(
                Path.Combine(
                    webEnvironment.ContentRootPath,
                    "..",
                    "ai-service",
                    "outputs_v6"));

            byte[]? ReadLocalImage(string root, string relativePath)
            {
                try
                {
                    var fullRoot = Path.GetFullPath(root)
                        .TrimEnd(Path.DirectorySeparatorChar)
                        + Path.DirectorySeparatorChar;

                    var fullPath = Path.GetFullPath(
                        Path.Combine(fullRoot, relativePath));

                    if (!fullPath.StartsWith(
                        fullRoot,
                        StringComparison.OrdinalIgnoreCase))
                    {
                        return null;
                    }

                    var extension = Path.GetExtension(fullPath)
                        .ToLowerInvariant();

                    if (extension != ".png" &&
                        extension != ".jpg" &&
                        extension != ".jpeg")
                    {
                        return null;
                    }

                    if (!System.IO.File.Exists(fullPath))
                        return null;

                    var info = new FileInfo(fullPath);

                    if (info.Length <= 0 ||
                        info.Length > 25 * 1024 * 1024)
                        return null;

                    return System.IO.File.ReadAllBytes(fullPath);
                }
                catch (IOException)
                {
                    return null;
                }
                catch (UnauthorizedAccessException)
                {
                    return null;
                }
                catch (ArgumentException)
                {
                    return null;
                }
            }

            byte[]? ReadArtifact(string? filePath)
            {
                if (string.IsNullOrWhiteSpace(filePath))
                    return null;

                if (!Uri.TryCreate(
                    filePath,
                    UriKind.Absolute,
                    out var uri))
                    return null;

                if (uri.Scheme != "http" ||
                    !uri.IsLoopback ||
                    uri.Port != 8000)
                    return null;

                const string prefix = "/outputs/";

                if (!uri.AbsolutePath.StartsWith(
                    prefix,
                    StringComparison.Ordinal))
                    return null;

                var relativePath = Uri.UnescapeDataString(
                    uri.AbsolutePath.Substring(prefix.Length));

                return ReadLocalImage(
                    aiOutputRoot,
                    relativePath);
            }

            var originalPath = await _context.MedicalImages
                .AsNoTracking()
                .Where(i =>
                    i.Id == latestAI.MedicalImageId &&
                    i.MedicalCaseId == medicalCaseId)
                .Select(i => i.FilePath)
                .FirstOrDefaultAsync();

            if (!string.IsNullOrWhiteSpace(originalPath) &&
                originalPath.StartsWith(
                    $"/uploads/cases/{medicalCaseId}/",
                    StringComparison.Ordinal))
            {
                pdfData.OriginalImageBytes = ReadLocalImage(
                    webRoot,
                    originalPath.TrimStart('/'));
            }

            var pdfArtifacts = await _context.AIAnalysisArtifacts
                .AsNoTracking()
                .Where(a => a.AIAnalysisId == latestAI.Id)
                .OrderByDescending(a => a.Id)
                .ToListAsync();

            string? ArtifactPath(string type) =>
                pdfArtifacts
                    .FirstOrDefault(a => a.ArtifactType == type)
                    ?.FilePath;

            pdfData.CombinedImageBytes =
                ReadArtifact(ArtifactPath("CombinedResult"));

            pdfData.GradCamImageBytes =
                ReadArtifact(ArtifactPath("GradCam"));

            pdfData.BoundingBoxImageBytes =
                ReadArtifact(ArtifactPath("BoundingBox"));

            pdfData.AnatomyImageBytes =
                ReadArtifact(ArtifactPath("AnatomyMask"));
        }

        var pdfBytes = _pdfService.Generate(pdfData);

        var safePatientCode =
            MakeSafeFileNamePart(medicalCase.PatientCode);

        var fileName =
            $"RadiologyConsultAI_{safePatientCode}_Atvejis_{medicalCase.Id}.pdf";

        return File(
            pdfBytes,
            "application/pdf",
            fileName);
    }

    // ============================================================
    // RELOAD SUPPORTING DATA
    // ============================================================

    private async Task ReloadSupportingData(FinalReportViewModel vm)
    {
        var medicalCase = await _context.MedicalCases
            .AsNoTracking()
            .Where(c => c.Id == vm.MedicalCaseId)
            .Select(c => new
            {
                c.PatientId,
                PatientCode = c.Patient != null ? c.Patient.PatientCode : c.PatientCode,
                c.Title,
                c.StudyType,
                c.CreatedAt
            })
            .FirstOrDefaultAsync();

        if (medicalCase == null)
        {
            return;
        }

        vm.PatientCode = medicalCase.PatientCode;
        vm.PatientId = medicalCase.PatientId;
        vm.CaseTitle = medicalCase.Title;
        vm.StudyType = medicalCase.StudyType;
        vm.CaseCreatedAt = medicalCase.CreatedAt;

        var finalReport = await _context.FinalReports
            .AsNoTracking()
            .FirstOrDefaultAsync(
                r => r.MedicalCaseId == vm.MedicalCaseId);

        if (finalReport != null)
        {
            vm.FinalReportId = finalReport.Id;
            vm.ReportCreatedAt = finalReport.CreatedAt;
            vm.ReportUpdatedAt = finalReport.UpdatedAt;

            vm.ReviewedByDoctor = finalReport.ReviewedByDoctor;
            vm.ReviewedByDoctorAt =
                finalReport.ReviewedByDoctorAt;

            vm.ApprovedByDoctor = finalReport.ApprovedByDoctor;
            vm.ApprovedByDoctorAt =
                finalReport.ApprovedByDoctorAt;

            vm.SubmittedToESveikata =
                finalReport.SubmittedToESveikata;

            vm.SubmittedToESveikataAt =
                finalReport.SubmittedToESveikataAt;

            vm.ESveikataReferenceNumber =
                finalReport.ESveikataReferenceNumber;
        }

        var latestAI =
            await GetCurrentAIAsync(vm.MedicalCaseId);

        vm.HasAIAnalysis = latestAI != null;
        vm.AIFractureDetected = GetIntegratedAIFractureDecision(
                latestAI?.ClassificationFractureDetected,
                latestAI?.FractureDetected,
                latestAI?.DetectorFractureDetected,
                latestAI?.ModelVersion);
        vm.AIFractureProbability = latestAI?.FractureProbability;
        vm.AIDetectedZone = latestAI?.DetectedZone;
        vm.AIDetectionConfidence = latestAI?.DetectionConfidence;
        vm.AIFusionScore = latestAI?.FusionScore;
        vm.AIModelVersion = latestAI?.ModelVersion;
        vm.AIClassificationThreshold = latestAI?.ClassificationThreshold;
        vm.AIClassificationMargin = latestAI?.ClassificationMargin;
        vm.AIModelDisagreementScore = latestAI?.ModelDisagreementScore;
        vm.AILocalizationAvailable = latestAI?.LocalizationAvailable;
        vm.AILocalizationEvidenceStatus = latestAI?.LocalizationEvidenceStatus;
        vm.AIDetectorCandidateCount = latestAI?.DetectorCandidateCount;
        vm.AIAnatomyAvailable = latestAI?.AnatomyAvailable;
        vm.AIGradCamAvailable = latestAI?.GradCamAvailable;
        vm.AIZoneConfidence = latestAI?.ZoneConfidence;
        vm.AIZoneMargin = latestAI?.ZoneMargin;
        vm.AIZoneEvidence = latestAI?.ZoneEvidence;
        vm.AITotalInferenceMs = latestAI?.TotalInferenceMs;
        vm.AIClinicalValidationCompleted = latestAI?.ClinicalValidationCompleted;
    }

    // ============================================================

    // Integruotas DenseNet161 ir Faster R-CNN sprendimas.
    // Jei vienas modelis teigiamas, rezultatas teigiamas.
    // Neigiamas rezultatas tik tada, kai abu neigiami.
    // Jei duomenu nepakanka, grazinama null.
    private static bool? GetIntegratedAIFractureDecision(
        bool? classificationFractureDetected,
        bool? originalFractureDetected,
        bool? detectorFractureDetected,
        string? modelVersion)
    {
        // Full Fusion V6 already provides the final decision.
        if (global::RadiologyConsultAI.Application.AI.FusionModelVersion.HasFinalDecision(modelVersion))
        {
            return originalFractureDetected;
        }

        // Preserve historical V2 decision logic.
        var denseNet =
            classificationFractureDetected ??
            originalFractureDetected;

        if (denseNet == true ||
            detectorFractureDetected == true)
        {
            return true;
        }

        if (denseNet == false &&
            detectorFractureDetected == false)
        {
            return false;
        }

        return null;
    }

    // ZONE HELPERS
    // ============================================================

    private static string? NormalizeZone(string? zone)
    {
        if (string.IsNullOrWhiteSpace(zone))
        {
            return null;
        }

        return zone.Trim().ToLowerInvariant() switch
        {
            "proximal" => "proximal",
            "proksimalinė" => "proximal",
            "proksimaline" => "proximal",

            "shaft" => "shaft",
            "diafizė" => "shaft",
            "diafize" => "shaft",

            "distal" => "distal",
            "distalinė" => "distal",
            "distaline" => "distal",

            "undetermined" => "undetermined",
            "nenustatyta" => "undetermined",

            _ => zone.Trim().ToLowerInvariant()
        };
    }

    private static string TranslateZone(string? zone)
    {
        return NormalizeZone(zone) switch
        {
            "proximal" => "proksimalinė",
            "shaft" => "diafizė",
            "distal" => "distalinė",
            "undetermined" => "nenustatyta",
            _ => "nenurodyta"
        };
    }

    // ============================================================
    // SAFE FILE NAME
    // ============================================================

    private static string MakeSafeFileNamePart(string? value)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            return "Atvejis";
        }

        var invalidCharacters =
            Path.GetInvalidFileNameChars();

        var safeCharacters = value.Trim()
            .Select(character =>
                invalidCharacters.Contains(character)
                    ? '_'
                    : character)
            .ToArray();

        return new string(safeCharacters);
    }

    // ============================================================
    // DEMO E. SVEIKATA REFERENCE
    // ============================================================

    private static string GenerateDemoESveikataReference()
    {
        var shortId = Guid.NewGuid()
            .ToString("N")[..8]
            .ToUpperInvariant();

        return
            $"ESV-DEMO-{DateTime.UtcNow:yyyyMMdd}-{shortId}";
    }
}

