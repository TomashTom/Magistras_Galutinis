// using Microsoft.AspNetCore.Mvc;
// using Microsoft.EntityFrameworkCore;
// using RadiologyConsultAI.Domain.Entities;
// using RadiologyConsultAI.Domain.Enums;
// using RadiologyConsultAI.Infrastructure.Data;
// using RadiologyConsultAI.Web.ViewModels.Cases;

// namespace RadiologyConsultAI.Web.Controllers;

// public class CasesController : Controller
// {
//     private readonly ApplicationDbContext _context;

//     public CasesController(
//         ApplicationDbContext context
//     )
//     {
//         _context = context;
//     }


//     // ============================================================
//     // INDEX
//     // ============================================================

//     public async Task<IActionResult> Index()
//     {
//         var medicalCases = await _context.MedicalCases
//             .AsNoTracking()
//             .OrderByDescending(c => c.CreatedAt)
//             .Select(c => new
//             {
//                 c.Id,
//                 c.PatientCode,
//                 c.Title,
//                 c.StudyType,
//                 c.Status,
//                 c.CreatedAt
//             })
//             .ToListAsync();


//         var caseIds = medicalCases
//             .Select(c => c.Id)
//             .ToList();


//         // --------------------------------------------------------
//         // AI
//         // --------------------------------------------------------

//         var aiRows = await _context.AIAnalyses
//             .AsNoTracking()
//             .Where(a =>
//                 caseIds.Contains(a.MedicalCaseId))
//             .Select(a => new
//             {
//                 a.Id,
//                 a.MedicalCaseId,
//                 a.FractureDetected,
//                 a.DetectedZone,
//                 a.DetectionConfidence,
//                 a.StartedAt,
//                 a.CompletedAt
//             })
//             .ToListAsync();


//         var latestAIByCase = aiRows
//             .GroupBy(a => a.MedicalCaseId)
//             .ToDictionary(
//                 g => g.Key,
//                 g => g
//                     .OrderByDescending(
//                         a =>
//                             a.CompletedAt
//                             ?? a.StartedAt
//                     )
//                     .First()
//             );


//         // --------------------------------------------------------
//         // CONSULTATIONS
//         // --------------------------------------------------------

//         var consultationRows =
//             await _context.MedicalConsultations
//                 .AsNoTracking()
//                 .Where(c =>
//                     caseIds.Contains(
//                         c.MedicalCaseId))
//                 .Select(c => new
//                 {
//                     c.MedicalCaseId,
//                     c.Status
//                 })
//                 .ToListAsync();


//         var consultationCountByCase =
//             consultationRows
//                 .GroupBy(c =>
//                     c.MedicalCaseId)
//                 .ToDictionary(
//                     g => g.Key,
//                     g => g.Count()
//                 );


//         var openConsultationCountByCase =
//             consultationRows
//                 .Where(c =>
//                     string.Equals(
//                         c.Status,
//                         "Pending",
//                         StringComparison.OrdinalIgnoreCase
//                     ))
//                 .GroupBy(c =>
//                     c.MedicalCaseId)
//                 .ToDictionary(
//                     g => g.Key,
//                     g => g.Count()
//                 );


//         // --------------------------------------------------------
//         // FINAL REPORTS
//         // --------------------------------------------------------

//         var reports =
//             await _context.FinalReports
//                 .AsNoTracking()
//                 .Where(r =>
//                     caseIds.Contains(
//                         r.MedicalCaseId))
//                 .Select(r => new
//                 {
//                     r.MedicalCaseId,
//                     r.ReportText,
//                     r.ReviewedByDoctor,
//                     r.ApprovedByDoctor,
//                     r.SubmittedToESveikata,
//                     r.SubmittedToESveikataAt
//                 })
//                 .ToListAsync();


//         var reportsByCase =
//             reports.ToDictionary(
//                 r => r.MedicalCaseId
//             );


//         // --------------------------------------------------------
//         // VIEW MODEL
//         // --------------------------------------------------------

//         var model =
//             medicalCases
//                 .Select(c =>
//                 {
//                     latestAIByCase.TryGetValue(
//                         c.Id,
//                         out var ai
//                     );

//                     reportsByCase.TryGetValue(
//                         c.Id,
//                         out var report
//                     );

//                     consultationCountByCase.TryGetValue(
//                         c.Id,
//                         out var consultationCount
//                     );

//                     openConsultationCountByCase.TryGetValue(
//                         c.Id,
//                         out var openConsultationCount
//                     );


//                     return new CaseListItemViewModel
//                     {
//                         Id =
//                             c.Id,

//                         PatientCode =
//                             c.PatientCode,

//                         Title =
//                             c.Title,

//                         StudyType =
//                             c.StudyType,

//                         Status =
//                             c.Status,

//                         CreatedAt =
//                             c.CreatedAt,


//                         HasAIAnalysis =
//                             ai != null,

//                         FractureDetected =
//                             ai?.FractureDetected,

//                         DetectedZone =
//                             ai?.DetectedZone,

//                         DetectionConfidence =
//                             ai?.DetectionConfidence,


//                         ConsultationCount =
//                             consultationCount,

//                         OpenConsultationCount =
//                             openConsultationCount,


//                         HasFinalReport =
//                             report != null &&
//                             !string.IsNullOrWhiteSpace(
//                                 report.ReportText
//                             ),

//                         ReviewedByDoctor =
//                             report?.ReviewedByDoctor
//                             ?? false,

//                         ApprovedByDoctor =
//                             report?.ApprovedByDoctor
//                             ?? false,

//                         SubmittedToESveikata =
//                             report?.SubmittedToESveikata
//                             ?? false,

//                         SubmittedToESveikataAt =
//                             report?.SubmittedToESveikataAt
//                     };
//                 })
//                 .ToList();


//         return View(model);
//     }


//     // ============================================================
//     // CREATE - GET
//     // ============================================================

//     [HttpGet]
//     public IActionResult Create()
//     {
//         return View(
//             new CreateMedicalCaseViewModel()
//         );
//     }


//     // ============================================================
//     // CREATE - POST
//     // ============================================================

//     [HttpPost]
//     [ValidateAntiForgeryToken]
//     public async Task<IActionResult> Create(
//         CreateMedicalCaseViewModel model
//     )
//     {
//         if (!ModelState.IsValid)
//         {
//             return View(model);
//         }


//         // --------------------------------------------------------
//         // IMAGE VALIDATION
//         // --------------------------------------------------------

//         if (model.ImageFile == null ||
//             model.ImageFile.Length == 0)
//         {
//             ModelState.AddModelError(
//                 nameof(model.ImageFile),
//                 "Pasirinkite tyrimo vaizdą."
//             );

//             return View(model);
//         }


//         var allowedExtensions = new[]
//         {
//             ".png",
//             ".jpg",
//             ".jpeg"
//         };


//         var extension =
//             Path
//                 .GetExtension(
//                     model.ImageFile.FileName
//                 )
//                 .ToLowerInvariant();


//         if (!allowedExtensions.Contains(extension))
//         {
//             ModelState.AddModelError(
//                 nameof(model.ImageFile),
//                 "Galima įkelti tik PNG, JPG arba JPEG failus."
//             );

//             return View(model);
//         }


//         // --------------------------------------------------------
//         // MEDICAL CASE
//         // --------------------------------------------------------

//         var medicalCase =
//             new MedicalCase
//             {
//                 PatientCode =
//                     model.PatientCode.Trim(),

//                 Title =
//                     model.Title.Trim(),

//                 Description =
//                     model.Description?.Trim(),

//                 StudyType =
//                     model.StudyType,

//                 Status =
//                     CaseStatus.Draft,

//                 CreatedAt =
//                     DateTime.UtcNow,

//                 CreatedByUserId =
//                     "demo-doctor"
//             };


//         _context.MedicalCases.Add(
//             medicalCase
//         );


//         await _context.SaveChangesAsync();


//         // --------------------------------------------------------
//         // IMAGE FILE
//         // --------------------------------------------------------

//         var storedFileName =
//             $"{Guid.NewGuid()}{extension}";


//         var uploadsFolder =
//             Path.Combine(
//                 Directory.GetCurrentDirectory(),
//                 "wwwroot",
//                 "uploads",
//                 "cases",
//                 medicalCase.Id.ToString()
//             );


//         Directory.CreateDirectory(
//             uploadsFolder
//         );


//         var physicalFilePath =
//             Path.Combine(
//                 uploadsFolder,
//                 storedFileName
//             );


//         await using (
//             var stream =
//                 new FileStream(
//                     physicalFilePath,
//                     FileMode.Create
//                 )
//         )
//         {
//             await model.ImageFile
//                 .CopyToAsync(stream);
//         }


//         // --------------------------------------------------------
//         // MEDICAL IMAGE
//         // --------------------------------------------------------

//         var medicalImage =
//             new MedicalImage
//             {
//                 MedicalCaseId =
//                     medicalCase.Id,

//                 OriginalFileName =
//                     Path.GetFileName(
//                         model.ImageFile.FileName
//                     ),

//                 StoredFileName =
//                     storedFileName,

//                 FilePath =
//                     $"/uploads/cases/{medicalCase.Id}/{storedFileName}",

//                 ContentType =
//                     model.ImageFile.ContentType,

//                 UploadedAt =
//                     DateTime.UtcNow,

//                 UploadedByUserId =
//                     "demo-doctor",

//                 IsPrimaryForAI =
//                     true
//             };


//         _context.MedicalImages.Add(
//             medicalImage
//         );


//         // --------------------------------------------------------
//         // INITIAL OPINION
//         // --------------------------------------------------------

//         if (!string.IsNullOrWhiteSpace(
//             model.InitialOpinion
//         ))
//         {
//             var doctorOpinion =
//                 new DoctorOpinion
//                 {
//                     MedicalCaseId =
//                         medicalCase.Id,

//                     DoctorUserId =
//                         "demo-doctor",

//                     OpinionText =
//                         model.InitialOpinion.Trim(),

//                     CreatedAt =
//                         DateTime.UtcNow
//                 };


//             _context.DoctorOpinions.Add(
//                 doctorOpinion
//             );
//         }


//         await _context.SaveChangesAsync();


//         TempData["SuccessMessage"] =
//             "Tyrimo atvejis sėkmingai sukurtas.";


//         return RedirectToAction(
//             nameof(Index)
//         );
//     }


//     // ============================================================
//     // DETAILS
//     // ============================================================

//     public async Task<IActionResult> Details(
//         int id
//     )
//     {
//         // --------------------------------------------------------
//         // CASE
//         // --------------------------------------------------------

//         var medicalCase =
//             await _context.MedicalCases
//                 .AsNoTracking()
//                 .Where(c =>
//                     c.Id == id)
//                 .Select(c => new
//                 {
//                     c.Id,
//                     c.PatientCode,
//                     c.Title,
//                     c.Description,
//                     c.StudyType,
//                     c.Status,
//                     c.CreatedAt
//                 })
//                 .FirstOrDefaultAsync();


//         if (medicalCase == null)
//         {
//             return NotFound();
//         }


//         // --------------------------------------------------------
//         // PRIMARY IMAGE
//         // --------------------------------------------------------

//         var primaryImage =
//             await _context.MedicalImages
//                 .AsNoTracking()
//                 .Where(i =>
//                     i.MedicalCaseId == id &&
//                     i.IsPrimaryForAI)
//                 .Select(i => new
//                 {
//                     i.FilePath,
//                     i.OriginalFileName
//                 })
//                 .FirstOrDefaultAsync();


//         // --------------------------------------------------------
//         // INITIAL OPINION
//         // --------------------------------------------------------

//         var initialOpinion =
//             await _context.DoctorOpinions
//                 .AsNoTracking()
//                 .Where(o =>
//                     o.MedicalCaseId == id)
//                 .OrderBy(o =>
//                     o.CreatedAt)
//                 .Select(o =>
//                     o.OpinionText)
//                 .FirstOrDefaultAsync();


//         // --------------------------------------------------------
//         // LATEST AI
//         // --------------------------------------------------------

//         var latestAnalysis =
//             await _context.AIAnalyses
//                 .AsNoTracking()
//                 .Where(a =>
//                     a.MedicalCaseId == id)
//                 .OrderByDescending(
//                     a =>
//                         a.CompletedAt
//                         ?? a.StartedAt
//                 )
//                 .FirstOrDefaultAsync();


//         // --------------------------------------------------------
//         // AI ARTIFACTS
//         // --------------------------------------------------------

//         var artifacts =
//             latestAnalysis == null
//                 ? new List<AIAnalysisArtifact>()
//                 : await _context.AIAnalysisArtifacts
//                     .AsNoTracking()
//                     .Where(a =>
//                         a.AIAnalysisId ==
//                         latestAnalysis.Id)
//                     .ToListAsync();


//         // --------------------------------------------------------
//         // CONSULTATIONS
//         // --------------------------------------------------------

//         var consultations =
//             await _context.MedicalConsultations
//                 .AsNoTracking()
//                 .Where(c =>
//                     c.MedicalCaseId == id)
//                 .OrderByDescending(c =>
//                     c.RequestedAt)
//                 .Select(c =>
//                     new ConsultationListItemViewModel
//                     {
//                         Id =
//                             c.Id,

//                         RequestedByName =
//                             c.RequestedByName,

//                         ConsultantName =
//                             c.ConsultantName,

//                         ConsultantSpecialty =
//                             c.ConsultantSpecialty,

//                         Question =
//                             c.Question,

//                         Response =
//                             c.Response,

//                         Recommendation =
//                             c.Recommendation,

//                         Status =
//                             c.Status,

//                         RequestedAt =
//                             c.RequestedAt,

//                         RespondedAt =
//                             c.RespondedAt,

//                         CompletedAt =
//                             c.CompletedAt
//                     })
//                 .ToListAsync();


//         // --------------------------------------------------------
//         // FINAL REPORT
//         // --------------------------------------------------------

//         var finalReport =
//             await _context.FinalReports
//                 .AsNoTracking()
//                 .Where(r =>
//                     r.MedicalCaseId == id)
//                 .Select(r => new
//                 {
//                     r.Id,

//                     r.ReportText,
//                     r.AuthorName,

//                     r.CreatedAt,
//                     r.UpdatedAt,

//                     r.DoctorFractureDetected,
//                     r.DoctorDetectedZone,

//                     r.ReviewedByDoctor,
//                     r.ReviewedByDoctorAt,

//                     r.ApprovedByDoctor,
//                     r.ApprovedByDoctorAt,

//                     r.SubmittedToESveikata,
//                     r.SubmittedToESveikataAt,

//                     r.ESveikataReferenceNumber
//                 })
//                 .FirstOrDefaultAsync();


//         // --------------------------------------------------------
//         // AUDIT HISTORY
//         // --------------------------------------------------------

//         var auditEvents =
//             await _context.CaseAuditEvents
//                 .AsNoTracking()
//                 .Where(e =>
//                     e.MedicalCaseId == id)
//                 .OrderBy(e =>
//                     e.CreatedAt)
//                 .Select(e =>
//                     new CaseAuditTimelineItemViewModel
//                     {
//                         Id =
//                             e.Id,

//                         EventType =
//                             e.EventType,

//                         Source =
//                             e.Source,

//                         ActorName =
//                             e.ActorName,

//                         Summary =
//                             e.Summary,

//                         Details =
//                             e.Details,

//                         FractureDetected =
//                             e.FractureDetected,

//                         DetectedZone =
//                             e.DetectedZone,

//                         Confidence =
//                             e.Confidence,

//                         CreatedAt =
//                             e.CreatedAt
//                     })
//                 .ToListAsync();


//         // --------------------------------------------------------
//         // CASE CREATED - FALLBACK TIMELINE EVENT
//         //
//         // Senesni atvejai buvo sukurti dar prieš auditavimo
//         // funkcionalumą, todėl jie neturi CaseCreated įrašo.
//         //
//         // Sukūrimo datą patikimai turime MedicalCase lentelėje,
//         // todėl timeline pradžioje ją parodome kaip sistemos įvykį.
//         // --------------------------------------------------------

//         var hasCaseCreatedEvent =
//             auditEvents.Any(e =>
//                 string.Equals(
//                     e.EventType,
//                     "CaseCreated",
//                     StringComparison.OrdinalIgnoreCase
//                 )
//             );


//         if (!hasCaseCreatedEvent)
//         {
//             auditEvents.Insert(
//                 0,
//                 new CaseAuditTimelineItemViewModel
//                 {
//                     Id =
//                         0,

//                     EventType =
//                         "CaseCreated",

//                     Source =
//                         "System",

//                     ActorName =
//                         "demo-doctor",

//                     Summary =
//                         "Tyrimo atvejis sukurtas.",

//                     Details =
//                         "Sukurtas naujas radiologinio tyrimo atvejis.",

//                     CreatedAt =
//                         medicalCase.CreatedAt
//                 }
//             );
//         }


//         // --------------------------------------------------------
//         // SORT AGAIN
//         // --------------------------------------------------------

//         auditEvents =
//             auditEvents
//                 .OrderBy(e =>
//                     e.CreatedAt)
//                 .ToList();


//         // --------------------------------------------------------
//         // VIEW MODEL
//         // --------------------------------------------------------

//         var model =
//             new CaseDetailsViewModel
//             {
//                 // CASE

//                 Id =
//                     medicalCase.Id,

//                 PatientCode =
//                     medicalCase.PatientCode,

//                 Title =
//                     medicalCase.Title,

//                 Description =
//                     medicalCase.Description,

//                 StudyType =
//                     medicalCase.StudyType,

//                 Status =
//                     medicalCase.Status,

//                 CreatedAt =
//                     medicalCase.CreatedAt,


//                 // IMAGE

//                 ImagePath =
//                     primaryImage?.FilePath,

//                 OriginalFileName =
//                     primaryImage?.OriginalFileName,


//                 // INITIAL OPINION

//                 InitialOpinion =
//                     initialOpinion,


//                 // AI

//                 HasAIAnalysis =
//                     latestAnalysis != null,

//                 FractureDetected =
//                     latestAnalysis?.FractureDetected,

//                 FractureProbability =
//                     latestAnalysis?.FractureProbability,

//                 ClassificationThreshold =
//                     latestAnalysis?.ClassificationThreshold,

//                 DetectedZone =
//                     latestAnalysis?.DetectedZone,

//                 DetectionConfidence =
//                     latestAnalysis?.DetectionConfidence,

//                 FusionScore =
//                     latestAnalysis?.FusionScore,

//                 AIModelVersion =
//                     latestAnalysis?.ModelVersion,

//                 AICompletedAt =
//                     latestAnalysis?.CompletedAt,


//                 // VISUALIZATIONS

//                 GradCamPath =
//                     artifacts
//                         .FirstOrDefault(a =>
//                             a.ArtifactType ==
//                             "GradCam")
//                         ?.FilePath,

//                 BoundingBoxPath =
//                     artifacts
//                         .FirstOrDefault(a =>
//                             a.ArtifactType ==
//                             "BoundingBox")
//                         ?.FilePath,

//                 AnatomyMaskPath =
//                     artifacts
//                         .FirstOrDefault(a =>
//                             a.ArtifactType ==
//                             "AnatomyMask")
//                         ?.FilePath,

//                 CombinedResultPath =
//                     artifacts
//                         .FirstOrDefault(a =>
//                             a.ArtifactType ==
//                             "CombinedResult")
//                         ?.FilePath,


//                 // CONSULTATIONS

//                 Consultations =
//                     consultations,


//                 // FINAL REPORT

//                 FinalReportId =
//                     finalReport?.Id,

//                 FinalReportText =
//                     finalReport?.ReportText,

//                 FinalReportAuthorName =
//                     finalReport?.AuthorName,

//                 FinalReportCreatedAt =
//                     finalReport?.CreatedAt,

//                 FinalReportUpdatedAt =
//                     finalReport?.UpdatedAt,


//                 // DOCTOR CONCLUSION

//                 DoctorFractureDetected =
//                     finalReport?.DoctorFractureDetected,

//                 DoctorDetectedZone =
//                     finalReport?.DoctorDetectedZone,


//                 // REVIEW

//                 FinalReportReviewedByDoctor =
//                     finalReport?.ReviewedByDoctor
//                     ?? false,

//                 FinalReportReviewedByDoctorAt =
//                     finalReport?.ReviewedByDoctorAt,


//                 // APPROVAL

//                 FinalReportApprovedByDoctor =
//                     finalReport?.ApprovedByDoctor
//                     ?? false,

//                 FinalReportApprovedByDoctorAt =
//                     finalReport?.ApprovedByDoctorAt,


//                 // E. SVEIKATA

//                 FinalReportSubmittedToESveikata =
//                     finalReport?.SubmittedToESveikata
//                     ?? false,

//                 FinalReportSubmittedToESveikataAt =
//                     finalReport?.SubmittedToESveikataAt,

//                 FinalReportESveikataReferenceNumber =
//                     finalReport?.ESveikataReferenceNumber,


//                 // AUDIT

//                 AuditEvents =
//                     auditEvents
//             };


//         return View(model);
//     }
// }


//v2

// using Microsoft.AspNetCore.Mvc;
// using Microsoft.EntityFrameworkCore;
// using RadiologyConsultAI.Domain.Entities;
// using RadiologyConsultAI.Domain.Enums;
// using RadiologyConsultAI.Infrastructure.Data;
// using RadiologyConsultAI.Web.ViewModels.Cases;

// namespace RadiologyConsultAI.Web.Controllers;

// public class CasesController : Controller
// {
//     private readonly ApplicationDbContext _context;

//     public CasesController(
//         ApplicationDbContext context
//     )
//     {
//         _context = context;
//     }


//     // ============================================================
//     // INDEX
//     // ============================================================

//     public async Task<IActionResult> Index()
//     {
//         var medicalCases = await _context.MedicalCases
//             .AsNoTracking()
//             .OrderByDescending(c => c.CreatedAt)
//             .Select(c => new
//             {
//                 c.Id,
//                 c.PatientCode,
//                 c.Title,
//                 c.StudyType,
//                 c.Status,
//                 c.CreatedAt
//             })
//             .ToListAsync();


//         var caseIds = medicalCases
//             .Select(c => c.Id)
//             .ToList();


//         // --------------------------------------------------------
//         // AI
//         // --------------------------------------------------------

//         var aiRows = await _context.AIAnalyses
//             .AsNoTracking()
//             .Where(a =>
//                 caseIds.Contains(a.MedicalCaseId))
//             .Select(a => new
//             {
//                 a.Id,
//                 a.MedicalCaseId,
//                 a.FractureDetected,
//                 a.DetectedZone,
//                 a.DetectionConfidence,
//                 a.StartedAt,
//                 a.CompletedAt
//             })
//             .ToListAsync();


//         var latestAIByCase = aiRows
//             .GroupBy(a => a.MedicalCaseId)
//             .ToDictionary(
//                 g => g.Key,
//                 g => g
//                     .OrderByDescending(
//                         a =>
//                             a.CompletedAt
//                             ?? a.StartedAt
//                     )
//                     .First()
//             );


//         // --------------------------------------------------------
//         // CONSULTATIONS
//         // --------------------------------------------------------

//         var consultationRows =
//             await _context.MedicalConsultations
//                 .AsNoTracking()
//                 .Where(c =>
//                     caseIds.Contains(
//                         c.MedicalCaseId))
//                 .Select(c => new
//                 {
//                     c.MedicalCaseId,
//                     c.Status
//                 })
//                 .ToListAsync();


//         var consultationCountByCase =
//             consultationRows
//                 .GroupBy(c =>
//                     c.MedicalCaseId)
//                 .ToDictionary(
//                     g => g.Key,
//                     g => g.Count()
//                 );


//         var openConsultationCountByCase =
//             consultationRows
//                 .Where(c =>
//                     string.Equals(
//                         c.Status,
//                         "Pending",
//                         StringComparison.OrdinalIgnoreCase
//                     ))
//                 .GroupBy(c =>
//                     c.MedicalCaseId)
//                 .ToDictionary(
//                     g => g.Key,
//                     g => g.Count()
//                 );


//         // --------------------------------------------------------
//         // FINAL REPORTS
//         // --------------------------------------------------------

//         var reports =
//             await _context.FinalReports
//                 .AsNoTracking()
//                 .Where(r =>
//                     caseIds.Contains(
//                         r.MedicalCaseId))
//                 .Select(r => new
//                 {
//                     r.MedicalCaseId,
//                     r.ReportText,
//                     r.ReviewedByDoctor,
//                     r.ApprovedByDoctor,
//                     r.SubmittedToESveikata,
//                     r.SubmittedToESveikataAt
//                 })
//                 .ToListAsync();


//         var reportsByCase =
//             reports.ToDictionary(
//                 r => r.MedicalCaseId
//             );


//         // --------------------------------------------------------
//         // VIEW MODEL
//         // --------------------------------------------------------

//         var model =
//             medicalCases
//                 .Select(c =>
//                 {
//                     latestAIByCase.TryGetValue(
//                         c.Id,
//                         out var ai
//                     );

//                     reportsByCase.TryGetValue(
//                         c.Id,
//                         out var report
//                     );

//                     consultationCountByCase.TryGetValue(
//                         c.Id,
//                         out var consultationCount
//                     );

//                     openConsultationCountByCase.TryGetValue(
//                         c.Id,
//                         out var openConsultationCount
//                     );


//                     return new CaseListItemViewModel
//                     {
//                         Id =
//                             c.Id,

//                         PatientCode =
//                             c.PatientCode,

//                         Title =
//                             c.Title,

//                         StudyType =
//                             c.StudyType,

//                         Status =
//                             c.Status,

//                         CreatedAt =
//                             c.CreatedAt,


//                         HasAIAnalysis =
//                             ai != null,

//                         FractureDetected =
//                             ai?.FractureDetected,

//                         DetectedZone =
//                             ai?.DetectedZone,

//                         DetectionConfidence =
//                             ai?.DetectionConfidence,


//                         ConsultationCount =
//                             consultationCount,

//                         OpenConsultationCount =
//                             openConsultationCount,


//                         HasFinalReport =
//                             report != null &&
//                             !string.IsNullOrWhiteSpace(
//                                 report.ReportText
//                             ),

//                         ReviewedByDoctor =
//                             report?.ReviewedByDoctor
//                             ?? false,

//                         ApprovedByDoctor =
//                             report?.ApprovedByDoctor
//                             ?? false,

//                         SubmittedToESveikata =
//                             report?.SubmittedToESveikata
//                             ?? false,

//                         SubmittedToESveikataAt =
//                             report?.SubmittedToESveikataAt
//                     };
//                 })
//                 .ToList();


//         return View(model);
//     }


//     // ============================================================
//     // CREATE - GET
//     // ============================================================

//     [HttpGet]
//     public IActionResult Create()
//     {
//         return View(
//             new CreateMedicalCaseViewModel()
//         );
//     }


//     // ============================================================
//     // CREATE - POST
//     // ============================================================

//     [HttpPost]
//     [ValidateAntiForgeryToken]
//     public async Task<IActionResult> Create(
//         CreateMedicalCaseViewModel model
//     )
//     {
//         if (!ModelState.IsValid)
//         {
//             return View(model);
//         }


//         // --------------------------------------------------------
//         // IMAGE VALIDATION
//         // --------------------------------------------------------

//         if (model.ImageFile == null ||
//             model.ImageFile.Length == 0)
//         {
//             ModelState.AddModelError(
//                 nameof(model.ImageFile),
//                 "Pasirinkite tyrimo vaizdą."
//             );

//             return View(model);
//         }


//         var allowedExtensions = new[]
//         {
//             ".png",
//             ".jpg",
//             ".jpeg"
//         };


//         var extension =
//             Path
//                 .GetExtension(
//                     model.ImageFile.FileName
//                 )
//                 .ToLowerInvariant();


//         if (!allowedExtensions.Contains(extension))
//         {
//             ModelState.AddModelError(
//                 nameof(model.ImageFile),
//                 "Galima įkelti tik PNG, JPG arba JPEG failus."
//             );

//             return View(model);
//         }


//         // --------------------------------------------------------
//         // MEDICAL CASE
//         // --------------------------------------------------------

//         var medicalCase =
//             new MedicalCase
//             {
//                 PatientCode =
//                     model.PatientCode.Trim(),

//                 Title =
//                     model.Title.Trim(),

//                 Description =
//                     model.Description?.Trim(),

//                 StudyType =
//                     model.StudyType,

//                 Status =
//                     CaseStatus.Draft,

//                 CreatedAt =
//                     DateTime.UtcNow,

//                 CreatedByUserId =
//                     "demo-doctor"
//             };


//         _context.MedicalCases.Add(
//             medicalCase
//         );


//         await _context.SaveChangesAsync();


//         // --------------------------------------------------------
//         // IMAGE FILE
//         // --------------------------------------------------------

//         var storedFileName =
//             $"{Guid.NewGuid()}{extension}";


//         var uploadsFolder =
//             Path.Combine(
//                 Directory.GetCurrentDirectory(),
//                 "wwwroot",
//                 "uploads",
//                 "cases",
//                 medicalCase.Id.ToString()
//             );


//         Directory.CreateDirectory(
//             uploadsFolder
//         );


//         var physicalFilePath =
//             Path.Combine(
//                 uploadsFolder,
//                 storedFileName
//             );


//         await using (
//             var stream =
//                 new FileStream(
//                     physicalFilePath,
//                     FileMode.Create
//                 )
//         )
//         {
//             await model.ImageFile
//                 .CopyToAsync(stream);
//         }


//         // --------------------------------------------------------
//         // MEDICAL IMAGE
//         // --------------------------------------------------------

//         var medicalImage =
//             new MedicalImage
//             {
//                 MedicalCaseId =
//                     medicalCase.Id,

//                 OriginalFileName =
//                     Path.GetFileName(
//                         model.ImageFile.FileName
//                     ),

//                 StoredFileName =
//                     storedFileName,

//                 FilePath =
//                     $"/uploads/cases/{medicalCase.Id}/{storedFileName}",

//                 ContentType =
//                     model.ImageFile.ContentType,

//                 UploadedAt =
//                     DateTime.UtcNow,

//                 UploadedByUserId =
//                     "demo-doctor",

//                 IsPrimaryForAI =
//                     true
//             };


//         _context.MedicalImages.Add(
//             medicalImage
//         );


//         // --------------------------------------------------------
//         // INITIAL OPINION
//         // --------------------------------------------------------

//         if (!string.IsNullOrWhiteSpace(
//             model.InitialOpinion
//         ))
//         {
//             var doctorOpinion =
//                 new DoctorOpinion
//                 {
//                     MedicalCaseId =
//                         medicalCase.Id,

//                     DoctorUserId =
//                         "demo-doctor",

//                     OpinionText =
//                         model.InitialOpinion.Trim(),

//                     CreatedAt =
//                         DateTime.UtcNow
//                 };


//             _context.DoctorOpinions.Add(
//                 doctorOpinion
//             );
//         }


//         await _context.SaveChangesAsync();


//         TempData["SuccessMessage"] =
//             "Tyrimo atvejis sėkmingai sukurtas.";


//         return RedirectToAction(
//             nameof(Index)
//         );
//     }


//     // ============================================================
//     // DETAILS
//     // ============================================================

//     public async Task<IActionResult> Details(
//         int id
//     )
//     {
//         // --------------------------------------------------------
//         // CASE
//         // --------------------------------------------------------

//         var medicalCase =
//             await _context.MedicalCases
//                 .AsNoTracking()
//                 .Where(c =>
//                     c.Id == id)
//                 .Select(c => new
//                 {
//                     c.Id,
//                     c.PatientCode,
//                     c.Title,
//                     c.Description,
//                     c.StudyType,
//                     c.Status,
//                     c.CreatedAt
//                 })
//                 .FirstOrDefaultAsync();


//         if (medicalCase == null)
//         {
//             return NotFound();
//         }


//         // --------------------------------------------------------
//         // PRIMARY IMAGE
//         // --------------------------------------------------------

//         var primaryImage =
//             await _context.MedicalImages
//                 .AsNoTracking()
//                 .Where(i =>
//                     i.MedicalCaseId == id &&
//                     i.IsPrimaryForAI)
//                 .Select(i => new
//                 {
//                     i.FilePath,
//                     i.OriginalFileName
//                 })
//                 .FirstOrDefaultAsync();


//         // --------------------------------------------------------
//         // INITIAL OPINION
//         // --------------------------------------------------------

//         var initialOpinion =
//             await _context.DoctorOpinions
//                 .AsNoTracking()
//                 .Where(o =>
//                     o.MedicalCaseId == id)
//                 .OrderBy(o =>
//                     o.CreatedAt)
//                 .Select(o =>
//                     o.OpinionText)
//                 .FirstOrDefaultAsync();


//         // --------------------------------------------------------
//         // LATEST AI
//         // --------------------------------------------------------

//         var latestAnalysis =
//             await _context.AIAnalyses
//                 .AsNoTracking()
//                 .Where(a =>
//                     a.MedicalCaseId == id)
//                 .OrderByDescending(
//                     a =>
//                         a.CompletedAt
//                         ?? a.StartedAt
//                 )
//                 .FirstOrDefaultAsync();


//         // --------------------------------------------------------
//         // AI ARTIFACTS
//         // --------------------------------------------------------

//         var artifacts =
//             latestAnalysis == null
//                 ? new List<AIAnalysisArtifact>()
//                 : await _context.AIAnalysisArtifacts
//                     .AsNoTracking()
//                     .Where(a =>
//                         a.AIAnalysisId ==
//                         latestAnalysis.Id)
//                     .ToListAsync();


//         // --------------------------------------------------------
//         // CONSULTATIONS
//         // --------------------------------------------------------

//         var consultations =
//             await _context.MedicalConsultations
//                 .AsNoTracking()
//                 .Where(c =>
//                     c.MedicalCaseId == id)
//                 .OrderByDescending(c =>
//                     c.RequestedAt)
//                 .Select(c =>
//                     new ConsultationListItemViewModel
//                     {
//                         Id =
//                             c.Id,

//                         RequestedByName =
//                             c.RequestedByName,

//                         ConsultantName =
//                             c.ConsultantName,

//                         ConsultantSpecialty =
//                             c.ConsultantSpecialty,

//                         Question =
//                             c.Question,

//                         Response =
//                             c.Response,

//                         Recommendation =
//                             c.Recommendation,

//                         Status =
//                             c.Status,

//                         RequestedAt =
//                             c.RequestedAt,

//                         RespondedAt =
//                             c.RespondedAt,

//                         CompletedAt =
//                             c.CompletedAt
//                     })
//                 .ToListAsync();


//         // --------------------------------------------------------
//         // FINAL REPORT
//         // --------------------------------------------------------

//         var finalReport =
//             await _context.FinalReports
//                 .AsNoTracking()
//                 .Where(r =>
//                     r.MedicalCaseId == id)
//                 .Select(r => new
//                 {
//                     r.Id,

//                     r.ReportText,
//                     r.AuthorName,

//                     r.CreatedAt,
//                     r.UpdatedAt,

//                     r.DoctorFractureDetected,
//                     r.DoctorDetectedZone,

//                     r.ReviewedByDoctor,
//                     r.ReviewedByDoctorAt,

//                     r.ApprovedByDoctor,
//                     r.ApprovedByDoctorAt,

//                     r.SubmittedToESveikata,
//                     r.SubmittedToESveikataAt,

//                     r.ESveikataReferenceNumber
//                 })
//                 .FirstOrDefaultAsync();


//         // --------------------------------------------------------
//         // AUDIT HISTORY
//         // --------------------------------------------------------

//         var auditEvents =
//             await _context.CaseAuditEvents
//                 .AsNoTracking()
//                 .Where(e =>
//                     e.MedicalCaseId == id)
//                 .OrderBy(e =>
//                     e.CreatedAt)
//                 .Select(e =>
//                     new CaseAuditTimelineItemViewModel
//                     {
//                         Id =
//                             e.Id,

//                         EventType =
//                             e.EventType,

//                         Source =
//                             e.Source,

//                         ActorName =
//                             e.ActorName,

//                         Summary =
//                             e.Summary,

//                         Details =
//                             e.Details,

//                         FractureDetected =
//                             e.FractureDetected,

//                         DetectedZone =
//                             e.DetectedZone,

//                         Confidence =
//                             e.Confidence,

//                         CreatedAt =
//                             e.CreatedAt
//                     })
//                 .ToListAsync();


//         // --------------------------------------------------------
//         // CASE CREATED - FALLBACK TIMELINE EVENT
//         //
//         // Senesni atvejai buvo sukurti dar prieš auditavimo
//         // funkcionalumą, todėl jie neturi CaseCreated įrašo.
//         //
//         // Sukūrimo datą patikimai turime MedicalCase lentelėje,
//         // todėl timeline pradžioje ją parodome kaip sistemos įvykį.
//         // --------------------------------------------------------

//         var hasCaseCreatedEvent =
//             auditEvents.Any(e =>
//                 string.Equals(
//                     e.EventType,
//                     "CaseCreated",
//                     StringComparison.OrdinalIgnoreCase
//                 )
//             );


//         if (!hasCaseCreatedEvent)
//         {
//             auditEvents.Insert(
//                 0,
//                 new CaseAuditTimelineItemViewModel
//                 {
//                     Id =
//                         0,

//                     EventType =
//                         "CaseCreated",

//                     Source =
//                         "System",

//                     ActorName =
//                         "demo-doctor",

//                     Summary =
//                         "Tyrimo atvejis sukurtas.",

//                     Details =
//                         "Sukurtas naujas radiologinio tyrimo atvejis.",

//                     CreatedAt =
//                         medicalCase.CreatedAt
//                 }
//             );
//         }


//         // --------------------------------------------------------
//         // SORT AGAIN
//         // --------------------------------------------------------

//         auditEvents =
//             auditEvents
//                 .OrderBy(e =>
//                     e.CreatedAt)
//                 .ToList();


//         // --------------------------------------------------------
//         // VIEW MODEL
//         // --------------------------------------------------------

//         var model =
//             new CaseDetailsViewModel
//             {
//                 // CASE

//                 Id =
//                     medicalCase.Id,

//                 PatientCode =
//                     medicalCase.PatientCode,

//                 Title =
//                     medicalCase.Title,

//                 Description =
//                     medicalCase.Description,

//                 StudyType =
//                     medicalCase.StudyType,

//                 Status =
//                     medicalCase.Status,

//                 CreatedAt =
//                     medicalCase.CreatedAt,


//                 // IMAGE

//                 ImagePath =
//                     primaryImage?.FilePath,

//                 OriginalFileName =
//                     primaryImage?.OriginalFileName,


//                 // INITIAL OPINION

//                 InitialOpinion =
//                     initialOpinion,


//                 // AI

//                 HasAIAnalysis =
//                     latestAnalysis != null,

//                 FractureDetected =
//                     latestAnalysis?.FractureDetected,

//                 FractureProbability =
//                     latestAnalysis?.FractureProbability,

//                 ClassificationThreshold =
//                     latestAnalysis?.ClassificationThreshold,

//                 // Atskirų modelių sprendimai (saugomi AIAnalyses)
//                 ClassificationFractureDetected =
//                     latestAnalysis?.ClassificationFractureDetected,

//                 DetectorFractureDetected =
//                     latestAnalysis?.DetectorFractureDetected,

//                 ModelDisagreement =
//                     latestAnalysis?.ModelDisagreement,

//                 DetectedZone =
//                     latestAnalysis?.DetectedZone,

//                 DetectionConfidence =
//                     latestAnalysis?.DetectionConfidence,

//                 FusionScore =
//                     latestAnalysis?.FusionScore,

//                 AIModelVersion =
//                     latestAnalysis?.ModelVersion,

//                 AICompletedAt =
//                     latestAnalysis?.CompletedAt,


//                 // VISUALIZATIONS

//                 GradCamPath =
//                     artifacts
//                         .FirstOrDefault(a =>
//                             a.ArtifactType ==
//                             "GradCam")
//                         ?.FilePath,

//                 BoundingBoxPath =
//                     artifacts
//                         .FirstOrDefault(a =>
//                             a.ArtifactType ==
//                             "BoundingBox")
//                         ?.FilePath,

//                 AnatomyMaskPath =
//                     artifacts
//                         .FirstOrDefault(a =>
//                             a.ArtifactType ==
//                             "AnatomyMask")
//                         ?.FilePath,

//                 CombinedResultPath =
//                     artifacts
//                         .FirstOrDefault(a =>
//                             a.ArtifactType ==
//                             "CombinedResult")
//                         ?.FilePath,


//                 // CONSULTATIONS

//                 Consultations =
//                     consultations,


//                 // FINAL REPORT

//                 FinalReportId =
//                     finalReport?.Id,

//                 FinalReportText =
//                     finalReport?.ReportText,

//                 FinalReportAuthorName =
//                     finalReport?.AuthorName,

//                 FinalReportCreatedAt =
//                     finalReport?.CreatedAt,

//                 FinalReportUpdatedAt =
//                     finalReport?.UpdatedAt,


//                 // DOCTOR CONCLUSION

//                 DoctorFractureDetected =
//                     finalReport?.DoctorFractureDetected,

//                 DoctorDetectedZone =
//                     finalReport?.DoctorDetectedZone,


//                 // REVIEW

//                 FinalReportReviewedByDoctor =
//                     finalReport?.ReviewedByDoctor
//                     ?? false,

//                 FinalReportReviewedByDoctorAt =
//                     finalReport?.ReviewedByDoctorAt,


//                 // APPROVAL

//                 FinalReportApprovedByDoctor =
//                     finalReport?.ApprovedByDoctor
//                     ?? false,

//                 FinalReportApprovedByDoctorAt =
//                     finalReport?.ApprovedByDoctorAt,


//                 // E. SVEIKATA

//                 FinalReportSubmittedToESveikata =
//                     finalReport?.SubmittedToESveikata
//                     ?? false,

//                 FinalReportSubmittedToESveikataAt =
//                     finalReport?.SubmittedToESveikataAt,

//                 FinalReportESveikataReferenceNumber =
//                     finalReport?.ESveikataReferenceNumber,


//                 // AUDIT

//                 AuditEvents =
//                     auditEvents
//             };


//         return View(model);
//     }
// }


//v3
using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;
using RadiologyConsultAI.Domain.Entities;
using RadiologyConsultAI.Domain.Enums;
using RadiologyConsultAI.Infrastructure.Data;
using RadiologyConsultAI.Web.ViewModels.Cases;

namespace RadiologyConsultAI.Web.Controllers;

public partial class CasesController : Controller
{
    private readonly ApplicationDbContext _context;

    public CasesController(
        ApplicationDbContext context
    )
    {
        _context = context;
    }


    // ============================================================
    // INDEX
    // ============================================================

    public async Task<IActionResult> Index(bool all = false, bool unassignedOnly = false)
    {
        if (!all && !unassignedOnly)
        {
            return RedirectToAction("Index", "Patients");
        }

        var medicalCases = await _context.MedicalCases
            .AsNoTracking()
            .Where(c => !unassignedOnly || c.PatientId == null)
            .OrderByDescending(c => c.CreatedAt)
            .Select(c => new
            {
                c.Id,
                c.PatientId,
                PatientCode = c.Patient != null ? c.Patient.PatientCode : c.PatientCode,
                c.Title,
                c.StudyType,
                c.Status,
                c.CreatedAt
            })
            .ToListAsync();


        var caseIds = medicalCases
            .Select(c => c.Id)
            .ToList();


        // --------------------------------------------------------
        // AI
        // --------------------------------------------------------

        var aiRows = await _context.AIAnalyses
            .AsNoTracking()
            .Where(a =>
                caseIds.Contains(a.MedicalCaseId))
            .Select(a => new
            {
                a.Id,
                a.MedicalCaseId,
                a.FractureDetected,
                a.ClassificationFractureDetected,
                a.DetectorFractureDetected,
                a.ModelVersion,
                a.DetectedZone,
                a.DetectionConfidence,
                a.StartedAt,
                a.CompletedAt
            })
            .ToListAsync();


        var latestAIByCase = aiRows
            .GroupBy(a => a.MedicalCaseId)
            .ToDictionary(
                g => g.Key,
                g => g
                    .OrderByDescending(
                        a =>
                            a.CompletedAt
                            ?? a.StartedAt
                    )
                    .First()
            );


        // --------------------------------------------------------
        // CONSULTATIONS
        // --------------------------------------------------------

        var consultationRows =
            await _context.MedicalConsultations
                .AsNoTracking()
                .Where(c =>
                    caseIds.Contains(
                        c.MedicalCaseId))
                .Select(c => new
                {
                    c.MedicalCaseId,
                    c.Status
                })
                .ToListAsync();


        var consultationCountByCase =
            consultationRows
                .GroupBy(c =>
                    c.MedicalCaseId)
                .ToDictionary(
                    g => g.Key,
                    g => g.Count()
                );


        var openConsultationCountByCase =
            consultationRows
                .Where(c =>
                    string.Equals(
                        c.Status,
                        "Pending",
                        StringComparison.OrdinalIgnoreCase
                    ))
                .GroupBy(c =>
                    c.MedicalCaseId)
                .ToDictionary(
                    g => g.Key,
                    g => g.Count()
                );


        // --------------------------------------------------------
        // FINAL REPORTS
        // --------------------------------------------------------

        var reports =
            await _context.FinalReports
                .AsNoTracking()
                .Where(r =>
                    caseIds.Contains(
                        r.MedicalCaseId))
                .Select(r => new
                {
                    r.MedicalCaseId,
                    r.ReportText,
                    r.ReviewedByDoctor,
                    r.ApprovedByDoctor,
                    r.SubmittedToESveikata,
                    r.SubmittedToESveikataAt
                })
                .ToListAsync();


        var reportsByCase =
            reports.ToDictionary(
                r => r.MedicalCaseId
            );


        // --------------------------------------------------------
        // VIEW MODEL
        // --------------------------------------------------------

        var model =
            medicalCases
                .Select(c =>
                {
                    latestAIByCase.TryGetValue(
                        c.Id,
                        out var ai
                    );

                    reportsByCase.TryGetValue(
                        c.Id,
                        out var report
                    );

                    consultationCountByCase.TryGetValue(
                        c.Id,
                        out var consultationCount
                    );

                    openConsultationCountByCase.TryGetValue(
                        c.Id,
                        out var openConsultationCount
                    );


                    return new CaseListItemViewModel
                    {
                        Id =
                            c.Id,

                        PatientCode =
                            c.PatientCode,

                        PatientId = c.PatientId,

                        Title =
                            c.Title,

                        StudyType =
                            c.StudyType,

                        Status =
                            c.Status,

                        CreatedAt =
                            c.CreatedAt,


                        HasAIAnalysis =
                            ai != null,

                        FractureDetected =
                            ai == null
                                ? null
                                : global::RadiologyConsultAI.Application.AI.FusionModelVersion.HasFinalDecision(ai.ModelVersion)
                                    ? ai.FractureDetected
                                    : RadiologyConsultAI.Application.AI.IntegratedFractureDecision.Calculate(
                                        ai.ClassificationFractureDetected ?? ai.FractureDetected,
                                        ai.DetectorFractureDetected),

                        DetectedZone =
                            ai?.DetectedZone,

                        DetectionConfidence =
                            ai?.DetectionConfidence,


                        ConsultationCount =
                            consultationCount,

                        OpenConsultationCount =
                            openConsultationCount,


                        HasFinalReport =
                            report != null &&
                            !string.IsNullOrWhiteSpace(
                                report.ReportText
                            ),

                        ReviewedByDoctor =
                            report?.ReviewedByDoctor
                            ?? false,

                        ApprovedByDoctor =
                            report?.ApprovedByDoctor
                            ?? false,

                        SubmittedToESveikata =
                            report?.SubmittedToESveikata
                            ?? false,

                        SubmittedToESveikataAt =
                            report?.SubmittedToESveikataAt
                    };
                })
                .ToList();


        ViewBag.OnlyUnassigned = unassignedOnly;
        return View(model);
    }


    // ============================================================
    // CREATE - GET
    // ============================================================

    [HttpGet]
    public async Task<IActionResult> Create(int? patientId)
    {
        var model = new CreateMedicalCaseViewModel
        {
            PatientId = patientId
        };
        await PopulatePatientOptionsAsync();
        return View(model);
    }


    // ============================================================
    // CREATE - POST
    // ============================================================

    [HttpPost]
    [ValidateAntiForgeryToken]
    public async Task<IActionResult> Create(
        CreateMedicalCaseViewModel model
    )
    {
        // Pacientą visada nustatome iš duomenų bazės, ne iš formos teksto.
        var selectedPatient = model.PatientId.HasValue
            ? await _context.Patients.AsNoTracking()
                .FirstOrDefaultAsync(p => p.Id == model.PatientId.Value)
            : null;

        if (selectedPatient == null)
        {
            ModelState.AddModelError(nameof(model.PatientId),
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Validation.Patient", "Pasirinkite egzistuojantį pacientą."));
        }

        if (!ModelState.IsValid)
        {
            await PopulatePatientOptionsAsync();
            return View(model);
        }


        // --------------------------------------------------------
        // IMAGE VALIDATION
        // --------------------------------------------------------

        if (model.ImageFile == null ||
            model.ImageFile.Length == 0)
        {
            ModelState.AddModelError(
                nameof(model.ImageFile),
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Validation.Image", "Pasirinkite tyrimo vaizdą.")
            );

            await PopulatePatientOptionsAsync();
            return View(model);
        }


        var allowedExtensions = new[]
        {
            ".png",
            ".jpg",
            ".jpeg"
        };


        var extension =
            Path
                .GetExtension(
                    model.ImageFile.FileName
                )
                .ToLowerInvariant();


        if (!allowedExtensions.Contains(extension))
        {
            ModelState.AddModelError(
                nameof(model.ImageFile),
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Validation.ImageFormats", "Galima įkelti tik PNG, JPG arba JPEG failus.")
            );

            await PopulatePatientOptionsAsync();
            return View(model);
        }


        // --------------------------------------------------------
        // MEDICAL CASE
        // --------------------------------------------------------

        var medicalCase =
            new MedicalCase
            {
                PatientId = selectedPatient!.Id,
                PatientCode = selectedPatient.PatientCode,

                Title =
                    model.Title.Trim(),

                Description =
                    model.Description?.Trim(),

                StudyType =
                    model.StudyType,

                Status =
                    CaseStatus.Draft,

                CreatedAt =
                    DateTime.UtcNow,

                CreatedByUserId =
                    "demo-doctor"
            };


        _context.MedicalCases.Add(
            medicalCase
        );


        await _context.SaveChangesAsync();


        // --------------------------------------------------------
        // IMAGE FILE
        // --------------------------------------------------------

        var storedFileName =
            $"{Guid.NewGuid()}{extension}";


        var uploadsFolder =
            Path.Combine(
                Directory.GetCurrentDirectory(),
                "wwwroot",
                "uploads",
                "cases",
                medicalCase.Id.ToString()
            );


        Directory.CreateDirectory(
            uploadsFolder
        );


        var physicalFilePath =
            Path.Combine(
                uploadsFolder,
                storedFileName
            );


        await using (
            var stream =
                new FileStream(
                    physicalFilePath,
                    FileMode.Create
                )
        )
        {
            await model.ImageFile
                .CopyToAsync(stream);
        }


        // --------------------------------------------------------
        // MEDICAL IMAGE
        // --------------------------------------------------------

        var medicalImage =
            new MedicalImage
            {
                MedicalCaseId =
                    medicalCase.Id,

                OriginalFileName =
                    Path.GetFileName(
                        model.ImageFile.FileName
                    ),

                StoredFileName =
                    storedFileName,

                FilePath =
                    $"/uploads/cases/{medicalCase.Id}/{storedFileName}",

                ContentType =
                    model.ImageFile.ContentType,

                UploadedAt =
                    DateTime.UtcNow,

                UploadedByUserId =
                    "demo-doctor",

                IsPrimaryForAI =
                    true
            };


        _context.MedicalImages.Add(
            medicalImage
        );


        // --------------------------------------------------------
        // INITIAL OPINION
        // --------------------------------------------------------

        if (!string.IsNullOrWhiteSpace(
            model.InitialOpinion
        ))
        {
            var doctorOpinion =
                new DoctorOpinion
                {
                    MedicalCaseId =
                        medicalCase.Id,

                    DoctorUserId =
                        "demo-doctor",

                    OpinionText =
                        model.InitialOpinion.Trim(),

                    CreatedAt =
                        DateTime.UtcNow
                };


            _context.DoctorOpinions.Add(
                doctorOpinion
            );
        }


        await _context.SaveChangesAsync();


        TempData["SuccessMessage"] =
            global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Case.Created", "Tyrimo atvejis sėkmingai sukurtas.");


        return RedirectToAction(
            nameof(Index)
        );
    }


    // ============================================================
    // DETAILS
    // ============================================================

    public async Task<IActionResult> Details(
        int id
    )
    {
        // --------------------------------------------------------
        // CASE
        // --------------------------------------------------------

        var medicalCase =
            await _context.MedicalCases
                .AsNoTracking()
                .Where(c =>
                    c.Id == id)
                .Select(c => new
                {
                    c.Id,
                    c.PatientId,
                    PatientCode = c.Patient != null ? c.Patient.PatientCode : c.PatientCode,
                    c.Title,
                    c.Description,
                    c.StudyType,
                    c.Status,
                    c.CreatedAt
                })
                .FirstOrDefaultAsync();


        if (medicalCase == null)
        {
            return NotFound();
        }


        // --------------------------------------------------------
        // PRIMARY IMAGE
        // --------------------------------------------------------

        var primaryImage =
            await _context.MedicalImages
                .AsNoTracking()
                .Where(i =>
                    i.MedicalCaseId == id &&
                    i.IsPrimaryForAI)
                .Select(i => new
                {
                    i.FilePath,
                    i.OriginalFileName
                })
                .FirstOrDefaultAsync();


        // --------------------------------------------------------
        // INITIAL OPINION
        // --------------------------------------------------------

        var initialOpinion =
            await _context.DoctorOpinions
                .AsNoTracking()
                .Where(o =>
                    o.MedicalCaseId == id)
                .OrderBy(o =>
                    o.CreatedAt)
                .Select(o =>
                    o.OpinionText)
                .FirstOrDefaultAsync();


        // --------------------------------------------------------
        // LATEST AI
        // --------------------------------------------------------

        var latestAnalysis =
            await _context.AIAnalyses
                .AsNoTracking()
                .Where(a =>
                    a.MedicalCaseId == id)
                .OrderByDescending(
                    a =>
                        a.CompletedAt
                        ?? a.StartedAt
                )
                .FirstOrDefaultAsync();


        // --------------------------------------------------------
        // AI ARTIFACTS
        // --------------------------------------------------------

        var artifacts =
            latestAnalysis == null
                ? new List<AIAnalysisArtifact>()
                : await _context.AIAnalysisArtifacts
                    .AsNoTracking()
                    .Where(a =>
                        a.AIAnalysisId ==
                        latestAnalysis.Id)
                    .ToListAsync();


        // --------------------------------------------------------
        // CONSULTATIONS
        // --------------------------------------------------------

        var consultations =
            await _context.MedicalConsultations
                .AsNoTracking()
                .Where(c =>
                    c.MedicalCaseId == id)
                .OrderByDescending(c =>
                    c.RequestedAt)
                .Select(c =>
                    new ConsultationListItemViewModel
                    {
                        Id =
                            c.Id,

                        RequestedByName =
                            c.RequestedByName,

                        ConsultantName =
                            c.ConsultantName,

                        ConsultantSpecialty =
                            c.ConsultantSpecialty,

                        Question =
                            c.Question,

                        Response =
                            c.Response,

                        Recommendation =
                            c.Recommendation,

                        Status =
                            c.Status,

                        RequestedAt =
                            c.RequestedAt,

                        RespondedAt =
                            c.RespondedAt,

                        CompletedAt =
                            c.CompletedAt
                    })
                .ToListAsync();


        // --------------------------------------------------------
        // FINAL REPORT
        // --------------------------------------------------------

        var finalReport =
            await _context.FinalReports
                .AsNoTracking()
                .Where(r =>
                    r.MedicalCaseId == id)
                .Select(r => new
                {
                    r.Id,

                    r.ReportText,
                    r.AuthorName,

                    r.CreatedAt,
                    r.UpdatedAt,

                    r.DoctorFractureDetected,
                    r.DoctorDetectedZone,

                    r.ReviewedByDoctor,
                    r.ReviewedByDoctorAt,

                    r.ApprovedByDoctor,
                    r.ApprovedByDoctorAt,

                    r.SubmittedToESveikata,
                    r.SubmittedToESveikataAt,

                    r.ESveikataReferenceNumber
                })
                .FirstOrDefaultAsync();


        // --------------------------------------------------------
        // AUDIT HISTORY
        // --------------------------------------------------------

        var auditEvents =
            await _context.CaseAuditEvents
                .AsNoTracking()
                .Where(e =>
                    e.MedicalCaseId == id)
                .OrderBy(e =>
                    e.CreatedAt)
                .Select(e =>
                    new CaseAuditTimelineItemViewModel
                    {
                        Id =
                            e.Id,

                        EventType =
                            e.EventType,

                        Source =
                            e.Source,

                        ActorName =
                            e.ActorName,

                        Summary =
                            e.Summary,

                        Details =
                            e.Details,

                        FractureDetected =
                            e.FractureDetected,

                        DetectedZone =
                            e.DetectedZone,

                        Confidence =
                            e.Confidence,

                        CreatedAt =
                            e.CreatedAt
                    })
                .ToListAsync();


        // --------------------------------------------------------
        // CASE CREATED - FALLBACK TIMELINE EVENT
        //
        // Senesni atvejai buvo sukurti dar prieš auditavimo
        // funkcionalumą, todėl jie neturi CaseCreated įrašo.
        //
        // Sukūrimo datą patikimai turime MedicalCase lentelėje,
        // todėl timeline pradžioje ją parodome kaip sistemos įvykį.
        // --------------------------------------------------------

        var hasCaseCreatedEvent =
            auditEvents.Any(e =>
                string.Equals(
                    e.EventType,
                    "CaseCreated",
                    StringComparison.OrdinalIgnoreCase
                )
            );


        if (!hasCaseCreatedEvent)
        {
            auditEvents.Insert(
                0,
                new CaseAuditTimelineItemViewModel
                {
                    Id =
                        0,

                    EventType =
                        "CaseCreated",

                    Source =
                        "System",

                    ActorName =
                        "demo-doctor",

                    Summary =
                        "Tyrimo atvejis sukurtas.",

                    Details =
                        "Sukurtas naujas radiologinio tyrimo atvejis.",

                    CreatedAt =
                        medicalCase.CreatedAt
                }
            );
        }


        // --------------------------------------------------------
        // SORT AGAIN
        // --------------------------------------------------------

        auditEvents =
            auditEvents
                .OrderBy(e =>
                    e.CreatedAt)
                .ToList();


        // --------------------------------------------------------
        // VIEW MODEL
        // --------------------------------------------------------

        var model =
            new CaseDetailsViewModel
            {
                // FULL FUSION V6
                ExternalAnalysisId = latestAnalysis?.ExternalAnalysisId,
                ModelVersion = latestAnalysis?.ModelVersion,
                ClassificationMargin = latestAnalysis?.ClassificationMargin,
                ModelDisagreementScore = latestAnalysis?.ModelDisagreementScore,
                LocalizationAvailable = latestAnalysis?.LocalizationAvailable,
                LocalizationEvidenceStatus = latestAnalysis?.LocalizationEvidenceStatus,
                DetectorCandidateCount = latestAnalysis?.DetectorCandidateCount,
                AnatomyAvailable = latestAnalysis?.AnatomyAvailable,
                ZoneEvidence = latestAnalysis?.ZoneEvidence,
                ZoneConfidence = latestAnalysis?.ZoneConfidence,
                ZoneMargin = latestAnalysis?.ZoneMargin,
                GradCamAvailable = latestAnalysis?.GradCamAvailable,
                ClassifierMethod = latestAnalysis?.ClassifierMethod,
                DetectorMethod = latestAnalysis?.DetectorMethod,
                AnatomyMethod = latestAnalysis?.AnatomyMethod,
                GradCamMethod = latestAnalysis?.GradCamMethod,
                ZoneMethod = latestAnalysis?.ZoneMethod,
                TotalInferenceMs = latestAnalysis?.TotalInferenceMs,
                AutomaticDiagnosticOverride = latestAnalysis?.AutomaticDiagnosticOverride,
                ClinicalValidationCompleted = latestAnalysis?.ClinicalValidationCompleted,
                FusionDetailsJson = latestAnalysis?.FusionDetailsJson,

                // CASE

                Id =
                    medicalCase.Id,

                PatientCode =
                    medicalCase.PatientCode,

                PatientId = medicalCase.PatientId,

                Title =
                    medicalCase.Title,

                Description =
                    medicalCase.Description,

                StudyType =
                    medicalCase.StudyType,

                Status =
                    medicalCase.Status,

                CreatedAt =
                    medicalCase.CreatedAt,


                // IMAGE

                ImagePath =
                    primaryImage?.FilePath,

                OriginalFileName =
                    primaryImage?.OriginalFileName,


                // INITIAL OPINION

                InitialOpinion =
                    initialOpinion,


                // AI

                HasAIAnalysis =
                    latestAnalysis != null,

                FractureDetected =
                    latestAnalysis?.FractureDetected,

                FractureProbability =
                    latestAnalysis?.FractureProbability,

                ClassificationThreshold =
                    latestAnalysis?.ClassificationThreshold,

                // Atskirų modelių sprendimai (saugomi AIAnalyses)
                ClassificationFractureDetected =
                    latestAnalysis?.ClassificationFractureDetected,

                DetectorFractureDetected =
                    latestAnalysis?.DetectorFractureDetected,

                ModelDisagreement =
                    latestAnalysis?.ModelDisagreement,

                DetectedZone =
                    latestAnalysis?.DetectedZone,

                DetectionConfidence =
                    latestAnalysis?.DetectionConfidence,

                FusionScore =
                    latestAnalysis?.FusionScore,

                AIModelVersion =
                    latestAnalysis?.ModelVersion,

                AICompletedAt =
                    latestAnalysis?.CompletedAt,


                // VISUALIZATIONS

                GradCamPath =
                    artifacts
                        .FirstOrDefault(a =>
                            a.ArtifactType ==
                            "GradCam")
                        ?.FilePath,

                BoundingBoxPath =
                    artifacts
                        .FirstOrDefault(a =>
                            a.ArtifactType ==
                            "BoundingBox")
                        ?.FilePath,

                AnatomyMaskPath =
                    artifacts
                        .FirstOrDefault(a =>
                            a.ArtifactType ==
                            "AnatomyMask")
                        ?.FilePath,

                CombinedResultPath =
                    artifacts
                        .FirstOrDefault(a =>
                            a.ArtifactType ==
                            "CombinedResult")
                        ?.FilePath,


                // CONSULTATIONS

                Consultations =
                    consultations,


                // FINAL REPORT

                FinalReportId =
                    finalReport?.Id,

                FinalReportText =
                    finalReport?.ReportText,

                FinalReportAuthorName =
                    finalReport?.AuthorName,

                FinalReportCreatedAt =
                    finalReport?.CreatedAt,

                FinalReportUpdatedAt =
                    finalReport?.UpdatedAt,


                // DOCTOR CONCLUSION

                DoctorFractureDetected =
                    finalReport?.DoctorFractureDetected,

                DoctorDetectedZone =
                    finalReport?.DoctorDetectedZone,


                // REVIEW

                FinalReportReviewedByDoctor =
                    finalReport?.ReviewedByDoctor
                    ?? false,

                FinalReportReviewedByDoctorAt =
                    finalReport?.ReviewedByDoctorAt,


                // APPROVAL

                FinalReportApprovedByDoctor =
                    finalReport?.ApprovedByDoctor
                    ?? false,

                FinalReportApprovedByDoctorAt =
                    finalReport?.ApprovedByDoctorAt,


                // E. SVEIKATA

                FinalReportSubmittedToESveikata =
                    finalReport?.SubmittedToESveikata
                    ?? false,

                FinalReportSubmittedToESveikataAt =
                    finalReport?.SubmittedToESveikataAt,

                FinalReportESveikataReferenceNumber =
                    finalReport?.ESveikataReferenceNumber,


                // AUDIT

                AuditEvents =
                    auditEvents
            };


        return View(model);
    }
}