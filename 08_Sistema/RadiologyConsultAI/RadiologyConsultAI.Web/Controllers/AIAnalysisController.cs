// using Microsoft.AspNetCore.Mvc;
// using Microsoft.EntityFrameworkCore;
// using RadiologyConsultAI.Application.AI;
// using RadiologyConsultAI.Domain.Entities;
// using RadiologyConsultAI.Infrastructure.Data;

// namespace RadiologyConsultAI.Web.Controllers;

// public class AIAnalysisController : Controller
// {
//     private readonly ApplicationDbContext _context;
//     private readonly IAIAnalysisService _aiAnalysisService;
//     private readonly IWebHostEnvironment _environment;


//     public AIAnalysisController(
//         ApplicationDbContext context,
//         IAIAnalysisService aiAnalysisService,
//         IWebHostEnvironment environment)
//     {
//         _context = context;
//         _aiAnalysisService = aiAnalysisService;
//         _environment = environment;
//     }


//     // ============================================================
//     // RUN AI ANALYSIS
//     // ============================================================

//     [HttpPost]
//     [ValidateAntiForgeryToken]
//     public async Task<IActionResult> Run(
//         int caseId
//     )
//     {
//         // --------------------------------------------------------
//         // MEDICAL CASE
//         // --------------------------------------------------------

//         var medicalCase =
//             await _context.MedicalCases
//                 .Include(c => c.Images)
//                 .FirstOrDefaultAsync(
//                     c => c.Id == caseId
//                 );


//         if (medicalCase == null)
//         {
//             return NotFound();
//         }


//         // --------------------------------------------------------
//         // PRIMARY IMAGE
//         // --------------------------------------------------------

//         var primaryImage =
//             medicalCase.Images
//                 .FirstOrDefault(
//                     i => i.IsPrimaryForAI
//                 );


//         if (primaryImage == null)
//         {
//             TempData["ErrorMessage"] =
//                 "Šiam atvejui nėra pasirinkto pagrindinio vaizdo DI analizei.";

//             return RedirectToAction(
//                 "Details",
//                 "Cases",
//                 new
//                 {
//                     id = caseId
//                 }
//             );
//         }


//         // --------------------------------------------------------
//         // PHYSICAL IMAGE PATH
//         // --------------------------------------------------------

//         var physicalImagePath =
//             Path.Combine(
//                 _environment.WebRootPath,
//                 primaryImage.FilePath
//                     .TrimStart('/')
//                     .Replace(
//                         '/',
//                         Path.DirectorySeparatorChar
//                     )
//             );


//         try
//         {
//             // ----------------------------------------------------
//             // START
//             // ----------------------------------------------------

//             var startedAt =
//                 DateTime.UtcNow;


//             // ----------------------------------------------------
//             // AI SERVICE
//             // ----------------------------------------------------

//             var result =
//                 await _aiAnalysisService
//                     .AnalyzeAsync(
//                         physicalImagePath
//                     );


//             var completedAt =
//                 DateTime.UtcNow;


//             // ----------------------------------------------------
//             // SAVE AI ANALYSIS
//             // ----------------------------------------------------

//             var analysis =
//                 new AIAnalysis
//                 {
//                     MedicalCaseId =
//                         medicalCase.Id,

//                     MedicalImageId =
//                         primaryImage.Id,

//                     FractureDetected =
//                         result.FractureDetected,

//                     FractureProbability =
//                         result.FractureProbability,

//                     ClassificationThreshold =
//                         result.ClassificationThreshold,

//                     DetectedZone =
//                         result.DetectedZone,

//                     DetectionConfidence =
//                         result.DetectionConfidence,

//                     FusionScore =
//                         result.FusionScore,

//                     ModelVersion =
//                         result.ModelVersion,

//                     StartedAt =
//                         startedAt,

//                     CompletedAt =
//                         completedAt,

//                     Status =
//                         "Completed"
//                 };


//             _context.AIAnalyses.Add(
//                 analysis
//             );


//             // Pirmiausia išsaugome analizę,
//             // kad gautume AIAnalysis.Id.
//             await _context.SaveChangesAsync();


//             // ----------------------------------------------------
//             // AI ARTIFACTS
//             // ----------------------------------------------------

//             AddArtifact(
//                 analysis.Id,
//                 "GradCam",
//                 result.GradCamPath
//             );

//             AddArtifact(
//                 analysis.Id,
//                 "BoundingBox",
//                 result.BoundingBoxPath
//             );

//             AddArtifact(
//                 analysis.Id,
//                 "AnatomyMask",
//                 result.AnatomyMaskPath
//             );

//             AddArtifact(
//                 analysis.Id,
//                 "CombinedResult",
//                 result.CombinedResultPath
//             );


//             await _context.SaveChangesAsync();


//             // ----------------------------------------------------
//             // INTEGRATED RESULT FOR UI / AUDIT
//             // ----------------------------------------------------

//             /*
//              * DenseNet gali pateikti neigiamą klasifikaciją,
//              * tačiau Faster R-CNN vis tiek gali lokalizuoti
//              * tikėtiną lūžio vietą.
//              *
//              * Todėl audito įraše išlaikome aiškiai atskirtus
//              * modelių rezultatus ir papildomai nurodome
//              * integruotą sistemos išvadą.
//              */

//             var detectorFoundFracture =
//                 result.DetectionConfidence.HasValue;


//             var integratedFractureDetected =
//                 result.FractureDetected ||
//                 detectorFoundFracture;


//             var modelsDisagree =
//                 result.FractureDetected !=
//                 detectorFoundFracture;


//             // ----------------------------------------------------
//             // TRANSLATED ZONE
//             // ----------------------------------------------------

//             var translatedZone =
//                 TranslateZone(
//                     result.DetectedZone
//                 );


//             // ----------------------------------------------------
//             // AUDIT DETAILS
//             // ----------------------------------------------------

//             var denseNetText =
//                 result.FractureDetected
//                     ? "lūžio požymiai aptikti"
//                     : "lūžio požymių neaptikta";


//             var denseNetProbabilityText =
//                 result.FractureProbability
//                     .ToString("P1");


//             var detectorText =
//                 detectorFoundFracture
//                     ? $"tikėtina lūžio vieta aptikta ({result.DetectionConfidence!.Value:P1})"
//                     : "lūžio vietos neaptikta";


//             var fusionText =
//                 result.FusionScore.HasValue
//                     ? $"{translatedZone}, sutapimas {result.FusionScore.Value:P1}"
//                     : translatedZone;


//             var disagreementText =
//                 modelsDisagree
//                     ? " Modelių rezultatai nesutampa."
//                     : string.Empty;


//             var details =
//                 $"DenseNet161: {denseNetText} ({denseNetProbabilityText}). " +
//                 $"Faster R-CNN: {detectorText}. " +
//                 $"Fusion V2: {fusionText}." +
//                 disagreementText;


//             // ----------------------------------------------------
//             // AUDIT EVENT
//             // ----------------------------------------------------

//             var auditEvent =
//                 new CaseAuditEvent
//                 {
//                     MedicalCaseId =
//                         medicalCase.Id,

//                     EventType =
//                         "AIAnalysisCompleted",

//                     Source =
//                         "AI",

//                     ActorName =
//                         "RadiologyConsultAI",

//                     Summary =
//                         integratedFractureDetected
//                             ? "DI analizė atlikta – lūžio požymiai aptikti."
//                             : "DI analizė atlikta – lūžio požymių neaptikta.",

//                     Details =
//                         details,

//                     /*
//                      * Čia saugome integruotą sistemos rezultatą,
//                      * o ne vien DenseNet rezultatą.
//                      */
//                     FractureDetected =
//                         integratedFractureDetected,

//                     DetectedZone =
//                         result.DetectedZone,

//                     /*
//                      * Timeline'e pagrindinis lokalizacijos
//                      * patikimumas yra Faster R-CNN confidence.
//                      * Jei jo nėra – naudojame DenseNet tikimybę.
//                      */
//                     Confidence =
//                         result.DetectionConfidence
//                         ?? result.FractureProbability,

//                     CreatedAt =
//                         completedAt
//                 };


//             _context.CaseAuditEvents.Add(
//                 auditEvent
//             );


//             await _context.SaveChangesAsync();


//             // ----------------------------------------------------
//             // SUCCESS MESSAGE
//             // ----------------------------------------------------

//             TempData["SuccessMessage"] =
//                 modelsDisagree
//                     ? "DI analizė sėkmingai atlikta. Modelių rezultatai nesutampa – rekomenduojama gydytojo peržiūra."
//                     : "DI analizė sėkmingai atlikta.";
//         }
//         catch (Exception ex)
//         {
//             // ----------------------------------------------------
//             // ERROR
//             // ----------------------------------------------------

//             TempData["ErrorMessage"] =
//                 $"DI analizės atlikti nepavyko: {ex.Message}";
//         }


//         return RedirectToAction(
//             "Details",
//             "Cases",
//             new
//             {
//                 id = caseId
//             }
//         );
//     }


//     // ============================================================
//     // ADD AI ARTIFACT
//     // ============================================================

//     private void AddArtifact(
//         int analysisId,
//         string artifactType,
//         string? filePath
//     )
//     {
//         if (string.IsNullOrWhiteSpace(
//             filePath
//         ))
//         {
//             return;
//         }


//         _context.AIAnalysisArtifacts.Add(
//             new AIAnalysisArtifact
//             {
//                 AIAnalysisId =
//                     analysisId,

//                 ArtifactType =
//                     artifactType,

//                 FilePath =
//                     filePath,

//                 CreatedAt =
//                     DateTime.UtcNow
//             }
//         );
//     }


//     // ============================================================
//     // TRANSLATE ZONE
//     // ============================================================

//     private static string TranslateZone(
//         string? zone
//     )
//     {
//         if (string.IsNullOrWhiteSpace(
//             zone
//         ))
//         {
//             return "nenustatyta";
//         }


//         return zone
//             .Trim()
//             .ToLowerInvariant()
//             switch
//         {
//             "proximal" =>
//                 "proksimalinė",

//             "shaft" =>
//                 "diafizė",

//             "distal" =>
//                 "distalinė",

//             "undetermined" =>
//                 "nenustatyta",

//             _ =>
//                 zone
//         };
//     }
// }

//v2
using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;
using RadiologyConsultAI.Application.AI;
using RadiologyConsultAI.Domain.Entities;
using RadiologyConsultAI.Infrastructure.Data;

namespace RadiologyConsultAI.Web.Controllers;

public class AIAnalysisController : Controller
{
    private readonly ApplicationDbContext _context;
    private readonly IAIAnalysisService _aiAnalysisService;
    private readonly IWebHostEnvironment _environment;


    public AIAnalysisController(
        ApplicationDbContext context,
        IAIAnalysisService aiAnalysisService,
        IWebHostEnvironment environment)
    {
        _context = context;
        _aiAnalysisService = aiAnalysisService;
        _environment = environment;
    }


    // ============================================================
    // RUN AI ANALYSIS
    // ============================================================

    [HttpPost]
    [ValidateAntiForgeryToken]
    public async Task<IActionResult> Run(
        int caseId
    )
    {
        // --------------------------------------------------------
        // MEDICAL CASE
        // --------------------------------------------------------

        var medicalCase =
            await _context.MedicalCases
                .Include(c => c.Images)
                .FirstOrDefaultAsync(
                    c => c.Id == caseId
                );


        if (medicalCase == null)
        {
            return NotFound();
        }


        // --------------------------------------------------------
        // PRIMARY IMAGE
        // --------------------------------------------------------

        var primaryImage =
            medicalCase.Images
                .FirstOrDefault(
                    i => i.IsPrimaryForAI
                );


        if (primaryImage == null)
        {
            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.AI.NoPrimaryImage", "Šiam atvejui nėra pasirinkto pagrindinio vaizdo DI analizei.");

            return RedirectToAction(
                "Details",
                "Cases",
                new
                {
                    id = caseId
                }
            );
        }


        // --------------------------------------------------------
        // PHYSICAL IMAGE PATH
        // --------------------------------------------------------

        var physicalImagePath =
            Path.Combine(
                _environment.WebRootPath,
                primaryImage.FilePath
                    .TrimStart('/')
                    .Replace(
                        '/',
                        Path.DirectorySeparatorChar
                    )
            );


        try
        {
            // ----------------------------------------------------
            // START
            // ----------------------------------------------------

            var startedAt =
                DateTime.UtcNow;


            // ----------------------------------------------------
            // AI SERVICE
            // ----------------------------------------------------

            var result =
                await _aiAnalysisService
                    .AnalyzeAsync(
                        physicalImagePath
                    );


            var completedAt =
                DateTime.UtcNow;

            var hasFinalDecision = global::RadiologyConsultAI.Application.AI.FusionModelVersion.HasFinalDecision(result.ModelVersion);
            var isFusionV7 = global::RadiologyConsultAI.Application.AI.FusionModelVersion.IsV7(result.ModelVersion);

            if (isFusionV7 &&
                (result.DiagnosticMethod != "V7_K5_ABCD_HGB" ||
                 result.DiagnosticScore is not double score ||
                 !double.IsFinite(score) ||
                 score < 0 || score > 1 ||
                 result.DiagnosticThreshold != 0.30 ||
                 result.ClassificationThreshold != 0.30 ||
                 result.FeatureCount != 84 ||
                 result.ResearchOnly != true ||
                 result.ScoreIsCalibrated != false ||
                 result.ClinicalValidationCompleted != false ||
                 System.Math.Abs(score - result.FractureProbability) > 1e-10 ||
                 result.FractureDetected != (score >= 0.30)))
            {
                throw new System.InvalidOperationException(
                    "Invalid Full Fusion V7 response.");
            }

            // ====================================================
            // MODEL COMPARISON
            // ====================================================

            // DenseNet161 sprendimas
            var classificationFractureDetected =
                result.ClassificationFractureDetected
                ?? result.FractureDetected;

            // Faster R-CNN sprendimas
            // null reiškia, kad rezultatas nežinomas
            var detectorFractureDetected =
                result.DetectorFractureDetected;

            // Modelių nesutapimas skaičiuojamas tik tada,
            // kai turime abiejų modelių rezultatus
            bool? modelDisagreement =
                detectorFractureDetected.HasValue
                    ? classificationFractureDetected !=
                      detectorFractureDetected.Value
                    : null;
            // ----------------------------------------------------
            // SAVE AI ANALYSIS
            // ----------------------------------------------------

            var analysis =
                new AIAnalysis
                {
                    MedicalCaseId =
                        medicalCase.Id,

                    MedicalImageId =
                        primaryImage.Id,

                    FractureDetected =
                        result.FractureDetected,

                    FractureProbability =
                        result.FractureProbability,

                    ClassificationThreshold =
    result.ClassificationThreshold,

                    // ================================================
                    // ATSKIRŲ MODELIŲ REZULTATAI
                    // ================================================

                    ClassificationFractureDetected = hasFinalDecision
                        ? result.ClassificationFractureDetected
                        : classificationFractureDetected,

                    DetectorFractureDetected = hasFinalDecision
                        ? result.DetectorFractureDetected
                        : detectorFractureDetected,

                    ModelDisagreement = hasFinalDecision
                        ? result.ModelDisagreement
                        : modelDisagreement,

                    // ================================================
                    // LOCALIZATION
                    // ================================================

                    DetectedZone =
    result.DetectedZone,

                    DetectionConfidence =
                        result.DetectionConfidence,

                    FusionScore =
                        result.FusionScore,


                    // FULL FUSION V6

                    ExternalAnalysisId = result.AnalysisId,

                    ClassificationMargin = result.ClassificationMargin,

                    ModelDisagreementScore = result.ModelDisagreementScore,

                    LocalizationAvailable = result.LocalizationAvailable,

                    LocalizationEvidenceStatus = result.LocalizationEvidenceStatus,

                    DetectorCandidateCount = result.DetectorCandidateCount,

                    AnatomyAvailable = result.AnatomyAvailable,

                    ZoneEvidence = result.ZoneEvidence,

                    ZoneConfidence = result.ZoneConfidence,

                    ZoneMargin = result.ZoneMargin,

                    GradCamAvailable = result.GradCamAvailable,

                    ClassifierMethod = result.ClassifierMethod,

                    DetectorMethod = result.DetectorMethod,

                    AnatomyMethod = result.AnatomyMethod,

                    GradCamMethod = result.GradCamMethod,

                    ZoneMethod = result.ZoneMethod,

                    TotalInferenceMs =
                        result.Timing != null &&
                        result.Timing.TryGetValue("total_ms", out var totalMs)
                            ? totalMs
                            : null,

                    AutomaticDiagnosticOverride =
                        result.AutomaticDiagnosticOverride,

                    ClinicalValidationCompleted =
                        result.ClinicalValidationCompleted,

                    FusionDetailsJson =
                        System.Text.Json.JsonSerializer.Serialize(
                            result,
                            new System.Text.Json.JsonSerializerOptions
                            {
                                PropertyNamingPolicy =
                                    System.Text.Json.JsonNamingPolicy.CamelCase
                            }
                        ),

                    ModelVersion =
                        result.ModelVersion,

                    StartedAt =
                        startedAt,

                    CompletedAt =
                        completedAt,

                    Status =
                        "Completed"
                };


            _context.AIAnalyses.Add(
                analysis
            );


            // Pirmiausia išsaugome analizę,
            // kad gautume AIAnalysis.Id.
            await _context.SaveChangesAsync();


            // ----------------------------------------------------
            // AI ARTIFACTS
            // ----------------------------------------------------

            AddArtifact(
                analysis.Id,
                "GradCam",
                result.GradCamPath
            );

            AddArtifact(
                analysis.Id,
                "BoundingBox",
                result.BoundingBoxPath
            );

            AddArtifact(
                analysis.Id,
                "AnatomyMask",
                result.AnatomyMaskPath
            );

            AddArtifact(
                analysis.Id,
                "CombinedResult",
                result.CombinedResultPath
            );


            await _context.SaveChangesAsync();


            // ----------------------------------------------------
            // INTEGRATED RESULT FOR UI / AUDIT
            // ----------------------------------------------------

            /*
             * DenseNet gali pateikti neigiamą klasifikaciją,
             * tačiau Faster R-CNN vis tiek gali lokalizuoti
             * tikėtiną lūžio vietą.
             *
             * Todėl audito įraše išlaikome aiškiai atskirtus
             * modelių rezultatus ir papildomai nurodome
             * integruotą sistemos išvadą.
             */

            // ====================================================
            // MODEL DECISIONS FOR AUDIT
            // ====================================================

            // Ar Faster R-CNN rezultatas gautas?
            var detectorResultKnown =
                detectorFractureDetected.HasValue;

            // Ar Faster R-CNN aptiko lūžio požymius?
            var detectorFoundFracture =
                detectorFractureDetected == true;

            // Integruotas rezultatas:
            // teigiamas, jeigu bent vienas modelis teigiamas
            var integratedFractureDetected =
                RadiologyConsultAI.Application.AI.IntegratedFractureDecision.Calculate(
                    classificationFractureDetected,
                    detectorFractureDetected);

            // Ar modeliai nesutaria?
            var modelsDisagree =
                modelDisagreement == true;


            // ----------------------------------------------------
            // TRANSLATED ZONE
            // ----------------------------------------------------

            var translatedZone =
                TranslateZone(
                    result.DetectedZone
                );


            // ----------------------------------------------------
            // AUDIT DETAILS
            // ----------------------------------------------------

            var denseNetText =
                result.FractureDetected
                    ? "lūžio požymiai aptikti"
                    : "lūžio požymių neaptikta";


            var denseNetProbabilityText =
                result.FractureProbability
                    .ToString("P1");


            var detectorText =
                !detectorResultKnown
                    ? "modelio rezultatas negautas"
                    : detectorFoundFracture
                        ? result.DetectionConfidence.HasValue
                            ? $"tikėtina lūžio vieta aptikta ({result.DetectionConfidence.Value:P1})"
                            : "tikėtina lūžio vieta aptikta"
                        : "lūžio vietos neaptikta";


            var fusionText =
                result.FusionScore.HasValue
                    ? $"{translatedZone}, sutapimas {result.FusionScore.Value:P1}"
                    : translatedZone;


            var disagreementText =
                !detectorResultKnown
                    ? " Modelių sutapimo įvertinti negalima."
                    : modelsDisagree
                        ? " Modelių rezultatai nesutampa."
                        : string.Empty;


            var isFusionV6 = hasFinalDecision;

            bool? auditFractureDetected = isFusionV6
                ? result.FractureDetected
                : integratedFractureDetected;

            var details = isFusionV6
                ? $"{result.ModelVersion}. " +
                  $"{(isFusionV7 ? "K5 diagnostinis įvertis" : "Klasifikavimo įvertis")}: {(isFusionV7 ? result.FractureProbability.ToString("F6") : result.FractureProbability.ToString("P1"))}. " +
                  $"Sprendimo slenkstis: {result.ClassificationThreshold:P1}. " +
                  $"Modeliu nesutarimas: {(result.ModelDisagreementScore.HasValue ? result.ModelDisagreementScore.Value.ToString("P1") : "N/A")}. " +
                  $"Lokalizacija: {(result.LocalizationAvailable == true ? "prieinama" : "neprieinama")}. " +
                  $"Anatomine zona: {(result.FractureDetected ? translatedZone : "netaikoma")}. " +
                  "Reikalinga gydytojo perziura."
                : $"DenseNet161: {denseNetText} ({denseNetProbabilityText}). " +
                  $"Faster R-CNN: {detectorText}. " +
                  $"Fusion V2: {fusionText}." +
                  disagreementText;


            // ----------------------------------------------------
            // AUDIT EVENT
            // ----------------------------------------------------

            var auditEvent =
                new CaseAuditEvent
                {
                    MedicalCaseId =
                        medicalCase.Id,

                    EventType =
                        "AIAnalysisCompleted",

                    Source =
                        "AI",

                    ActorName =
                        "RadiologyConsultAI",

                    Summary =
                        auditFractureDetected switch
                        {
                            true => "DI analizė atlikta – lūžio požymiai aptikti.",
                            false => "DI analizė atlikta – lūžio požymių neaptikta.",
                            null => "DI analizė atlikta – integruoto rezultato nustatyti nepavyko."
                        },

                    Details =
                        details,

                    /*
                     * Čia saugome integruotą sistemos rezultatą,
                     * o ne vien DenseNet rezultatą.
                     */
                    FractureDetected = auditFractureDetected,

                    DetectedZone =
                        result.DetectedZone,

                    /*
                     * Timeline'e pagrindinis lokalizacijos
                     * patikimumas yra Faster R-CNN confidence.
                     * Jei jo nėra – naudojame DenseNet tikimybę.
                     */
                    Confidence =
                        result.DetectionConfidence
                        ?? result.FractureProbability,

                    CreatedAt =
                        completedAt
                };


            _context.CaseAuditEvents.Add(
                auditEvent
            );


            await _context.SaveChangesAsync();


            // ----------------------------------------------------
            // SUCCESS MESSAGE
            // ----------------------------------------------------

            TempData["SuccessMessage"] =
                modelsDisagree
                    ? global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.AI.CompletedDisagreement", "DI analizė sėkmingai atlikta. Modelių rezultatai nesutampa – rekomenduojama gydytojo peržiūra.")
                    : global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.AI.Completed", "DI analizė sėkmingai atlikta.");
        }
        catch (Exception ex)
        {
            // ----------------------------------------------------
            // ERROR
            // ----------------------------------------------------

            TempData["ErrorMessage"] =
                string.Format(System.Globalization.CultureInfo.CurrentCulture, global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.AI.Failed", "DI analizės atlikti nepavyko: {0}"), ex.Message);
        }


        return RedirectToAction(
            "Details",
            "Cases",
            new
            {
                id = caseId
            }
        );
    }


    // ============================================================
    // ADD AI ARTIFACT
    // ============================================================

    private void AddArtifact(
        int analysisId,
        string artifactType,
        string? filePath
    )
    {
        if (string.IsNullOrWhiteSpace(
            filePath
        ))
        {
            return;
        }


        _context.AIAnalysisArtifacts.Add(
            new AIAnalysisArtifact
            {
                AIAnalysisId =
                    analysisId,

                ArtifactType =
                    artifactType,

                FilePath =
                    filePath,

                CreatedAt =
                    DateTime.UtcNow
            }
        );
    }


    // ============================================================
    // TRANSLATE ZONE
    // ============================================================

    private static string TranslateZone(
        string? zone
    )
    {
        if (string.IsNullOrWhiteSpace(
            zone
        ))
        {
            return "nenustatyta";
        }


        return zone
            .Trim()
            .ToLowerInvariant()
            switch
        {
            "proximal" =>
                "proksimalinė",

            "shaft" =>
                "diafizė",

            "distal" =>
                "distalinė",

            "undetermined" =>
                "nenustatyta",

            _ =>
                zone
        };
    }
}


