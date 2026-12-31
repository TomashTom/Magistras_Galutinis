// using RadiologyConsultAI.Domain.Enums;

// namespace RadiologyConsultAI.Web.ViewModels.Cases;

// public class CaseDetailsViewModel
// {
//     // ============================================================
//     // CASE
//     // ============================================================

//     public int Id { get; set; }

//     public string PatientCode { get; set; } = string.Empty;

//     public string Title { get; set; } = string.Empty;

//     public string? Description { get; set; }

//     public StudyType StudyType { get; set; }

//     public CaseStatus Status { get; set; }

//     public DateTime CreatedAt { get; set; }


//     // ============================================================
//     // IMAGE
//     // ============================================================

//     public string? ImagePath { get; set; }

//     public string? OriginalFileName { get; set; }


//     // ============================================================
//     // INITIAL DOCTOR OPINION
//     // ============================================================

//     public string? InitialOpinion { get; set; }


//     // ============================================================
//     // AI
//     // ============================================================

//     public bool HasAIAnalysis { get; set; }

//     public bool? FractureDetected { get; set; }

//     public double? FractureProbability { get; set; }

//     public double? ClassificationThreshold { get; set; }

//     public string? DetectedZone { get; set; }

//     public double? DetectionConfidence { get; set; }

//     public double? FusionScore { get; set; }

//     public string? AIModelVersion { get; set; }

//     public DateTime? AICompletedAt { get; set; }


//     // ============================================================
//     // AI VISUALIZATIONS
//     // ============================================================

//     public string? GradCamPath { get; set; }

//     public string? BoundingBoxPath { get; set; }

//     public string? AnatomyMaskPath { get; set; }

//     public string? CombinedResultPath { get; set; }


//     // ============================================================
//     // CONSULTATIONS
//     // ============================================================

//     public List<ConsultationListItemViewModel> Consultations { get; set; }
//         = new();


//     // ============================================================
//     // FINAL REPORT
//     // ============================================================

//     public int? FinalReportId { get; set; }

//     public string? FinalReportText { get; set; }

//     public string? FinalReportAuthorName { get; set; }

//     public DateTime? FinalReportCreatedAt { get; set; }

//     public DateTime? FinalReportUpdatedAt { get; set; }


//     // ============================================================
//     // STRUCTURED DOCTOR CONCLUSION
//     // ============================================================

//     public bool? DoctorFractureDetected { get; set; }

//     public string? DoctorDetectedZone { get; set; }


//     // ============================================================
//     // REVIEW / APPROVAL
//     // ============================================================

//     public bool FinalReportReviewedByDoctor { get; set; }

//     public DateTime? FinalReportReviewedByDoctorAt { get; set; }

//     public bool FinalReportApprovedByDoctor { get; set; }

//     public DateTime? FinalReportApprovedByDoctorAt { get; set; }


//     // ============================================================
//     // E. SVEIKATA
//     // ============================================================

//     public bool FinalReportSubmittedToESveikata { get; set; }

//     public DateTime? FinalReportSubmittedToESveikataAt { get; set; }

//     public string? FinalReportESveikataReferenceNumber { get; set; }


//     // ============================================================
//     // AUDIT / CASE HISTORY
//     // ============================================================

//     public List<CaseAuditTimelineItemViewModel> AuditEvents { get; set; }
//         = new();


//     // ============================================================
//     // DERIVED - REPORT
//     // ============================================================

//     public bool HasFinalReport =>
//         FinalReportId.HasValue &&
//         !string.IsNullOrWhiteSpace(FinalReportText);


//     // ============================================================
//     // DERIVED - CONSULTATIONS
//     // ============================================================

//     public int ConsultationCount =>
//         Consultations?.Count ?? 0;


//     public int CompletedConsultationCount =>
//         Consultations?.Count(c =>
//             string.Equals(
//                 c.Status,
//                 "Completed",
//                 StringComparison.OrdinalIgnoreCase
//             ) ||
//             string.Equals(
//                 c.Status,
//                 "Responded",
//                 StringComparison.OrdinalIgnoreCase
//             )
//         ) ?? 0;


//     public int OpenConsultationCount =>
//         ConsultationCount -
//         CompletedConsultationCount;


//     // ============================================================
//     // DERIVED - AUDIT
//     // ============================================================

//     public bool HasAuditEvents =>
//         AuditEvents != null &&
//         AuditEvents.Count > 0;


//     // ============================================================
//     // DERIVED - INTEGRATED AI RESULT
//     // ============================================================

//     public bool DetectorFoundFracture =>
//         DetectionConfidence.HasValue;


//     public bool IntegratedFractureDetected =>
//         HasAIAnalysis &&
//         (
//             FractureDetected == true ||
//             DetectorFoundFracture
//         );


//     public bool ModelsDisagree =>
//         HasAIAnalysis &&
//         FractureDetected.HasValue &&
//         DetectorFoundFracture != FractureDetected.Value;


//     public string IntegratedAIResultText =>
//         !HasAIAnalysis
//             ? "DI analizė neatlikta"
//             : IntegratedFractureDetected
//                 ? "Lūžio požymiai aptikti"
//                 : "Lūžio požymių neaptikta";


//     public string DetectedZoneText =>
//         TranslateZone(DetectedZone);


//     public string DoctorDetectedZoneText =>
//         TranslateZone(DoctorDetectedZone);


//     // ============================================================
//     // AI VS DOCTOR
//     // ============================================================

//     public bool CanCompareDoctorAndAI =>
//         HasAIAnalysis &&
//         HasFinalReport &&
//         DoctorFractureDetected.HasValue;


//     public bool? DoctorAndAIFractureMatch
//     {
//         get
//         {
//             if (!CanCompareDoctorAndAI)
//             {
//                 return null;
//             }

//             return
//                 IntegratedFractureDetected ==
//                 DoctorFractureDetected!.Value;
//         }
//     }


//     public bool? DoctorAndAIZoneMatch
//     {
//         get
//         {
//             if (!CanCompareDoctorAndAI)
//             {
//                 return null;
//             }

//             if (DoctorFractureDetected != true ||
//                 !IntegratedFractureDetected)
//             {
//                 return null;
//             }

//             if (string.IsNullOrWhiteSpace(DoctorDetectedZone) ||
//                 string.IsNullOrWhiteSpace(DetectedZone))
//             {
//                 return null;
//             }

//             return string.Equals(
//                 NormalizeZone(DoctorDetectedZone),
//                 NormalizeZone(DetectedZone),
//                 StringComparison.OrdinalIgnoreCase
//             );
//         }
//     }


//     public bool? DoctorAndAIOverallMatch
//     {
//         get
//         {
//             if (DoctorAndAIFractureMatch == null)
//             {
//                 return null;
//             }

//             if (DoctorAndAIFractureMatch == false)
//             {
//                 return false;
//             }

//             if (DoctorFractureDetected == false)
//             {
//                 return true;
//             }

//             return DoctorAndAIZoneMatch != false;
//         }
//     }


//     public string DoctorAndAIComparisonText
//     {
//         get
//         {
//             if (!CanCompareDoctorAndAI)
//             {
//                 return "Gydytojo galutinė struktūrizuota išvada dar nepateikta.";
//             }

//             if (DoctorAndAIFractureMatch == false)
//             {
//                 return "DI ir gydytojo išvada dėl lūžio nesutampa.";
//             }

//             if (DoctorFractureDetected == false)
//             {
//                 return "DI ir gydytojo išvada dėl lūžio sutampa.";
//             }

//             if (DoctorAndAIZoneMatch == true)
//             {
//                 return "DI ir gydytojo išvada dėl lūžio bei anatominės zonos sutampa.";
//             }

//             if (DoctorAndAIZoneMatch == false)
//             {
//                 return "DI ir gydytojo išvada dėl lūžio sutampa, tačiau anatominė zona nesutampa.";
//             }

//             return "DI ir gydytojo išvada dėl lūžio sutampa.";
//         }
//     }


//     // ============================================================
//     // WORKFLOW
//     // ============================================================

//     public string WorkflowStatusText
//     {
//         get
//         {
//             if (FinalReportSubmittedToESveikata)
//             {
//                 return "Pateikta į e. sveikatą";
//             }

//             if (FinalReportApprovedByDoctor)
//             {
//                 return "Patvirtinta gydytojo";
//             }

//             if (FinalReportReviewedByDoctor)
//             {
//                 return "Peržiūrėta gydytojo";
//             }

//             if (HasFinalReport)
//             {
//                 return "Aprašas parengtas";
//             }

//             if (OpenConsultationCount > 0)
//             {
//                 return "Laukiama konsultacijos";
//             }

//             if (ConsultationCount > 0)
//             {
//                 return "Konsultacija atlikta";
//             }

//             if (HasAIAnalysis)
//             {
//                 return "DI analizė atlikta";
//             }

//             return "Naujas atvejis";
//         }
//     }


//     // ============================================================
//     // HELPERS
//     // ============================================================

//     private static string? NormalizeZone(
//         string? zone
//     )
//     {
//         if (string.IsNullOrWhiteSpace(zone))
//         {
//             return null;
//         }

//         return zone.Trim().ToLowerInvariant() switch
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

//             _ => zone.Trim().ToLowerInvariant()
//         };
//     }


//     private static string TranslateZone(
//         string? zone
//     )
//     {
//         return NormalizeZone(zone) switch
//         {
//             "proximal" => "Proksimalinė",
//             "shaft" => "Diafizė",
//             "distal" => "Distalinė",
//             "undetermined" => "Nenustatyta",
//             _ => "Nenustatyta"
//         };
//     }
// }


// // ============================================================
// // CONSULTATION ITEM
// // ============================================================

// public class ConsultationListItemViewModel
// {
//     public int Id { get; set; }

//     public string RequestedByName { get; set; } = string.Empty;

//     public string? ConsultantName { get; set; }

//     public string? ConsultantSpecialty { get; set; }

//     public string Question { get; set; } = string.Empty;

//     public string? Response { get; set; }

//     public string? Recommendation { get; set; }

//     public string Status { get; set; } = string.Empty;

//     public DateTime RequestedAt { get; set; }

//     public DateTime? RespondedAt { get; set; }

//     public DateTime? CompletedAt { get; set; }
// }


// // ============================================================
// // AUDIT TIMELINE ITEM
// // ============================================================

// public class CaseAuditTimelineItemViewModel
// {
//     public int Id { get; set; }

//     public string EventType { get; set; } = string.Empty;

//     public string Source { get; set; } = string.Empty;

//     public string? ActorName { get; set; }

//     public string Summary { get; set; } = string.Empty;

//     public string? Details { get; set; }

//     public bool? FractureDetected { get; set; }

//     public string? DetectedZone { get; set; }

//     public double? Confidence { get; set; }

//     public DateTime CreatedAt { get; set; }


//     // ============================================================
//     // DISPLAY HELPERS
//     // ============================================================

//     public string DisplayTitle
//     {
//         get
//         {
//             return EventType switch
//             {
//                 "AIAnalysisCompleted" =>
//                     "DI analizė atlikta",

//                 "FinalReportSaved" =>
//                     "Galutinis aprašas išsaugotas",

//                 "DoctorReviewed" =>
//                     "Aprašas peržiūrėtas",

//                 "DoctorApproved" =>
//                     "Aprašas patvirtintas",

//                 "SubmittedToESveikata" =>
//                     "Pateikta į e. sveikatą",

//                 "AIAndDoctorMatch" =>
//                     "DI ir gydytojo išvada sutapo",

//                 "AIAndDoctorMismatch" =>
//                     "DI ir gydytojo išvada nesutapo",

//                 "ConsultationCreated" =>
//                     "Sukurta konsultacija",

//                 "ConsultationCompleted" =>
//                     "Konsultacija užbaigta",

//                 "CaseCreated" =>
//                     "Atvejis sukurtas",

//                 _ =>
//                     string.IsNullOrWhiteSpace(Summary)
//                         ? EventType
//                         : Summary
//             };
//         }
//     }


//     public string Icon
//     {
//         get
//         {
//             return EventType switch
//             {
//                 "CaseCreated" => "＋",

//                 "AIAnalysisCompleted" => "✦",

//                 "ConsultationCreated" => "💬",

//                 "ConsultationCompleted" => "✓",

//                 "FinalReportSaved" => "▤",

//                 "DoctorReviewed" => "◉",

//                 "DoctorApproved" => "✓",

//                 "SubmittedToESveikata" => "↗",

//                 "AIAndDoctorMatch" => "✓",

//                 "AIAndDoctorMismatch" => "!",

//                 _ => "•"
//             };
//         }
//     }


//     public string CssClass
//     {
//         get
//         {
//             return EventType switch
//             {
//                 "SubmittedToESveikata" =>
//                     "audit-success",

//                 "DoctorApproved" =>
//                     "audit-success",

//                 "AIAndDoctorMatch" =>
//                     "audit-success",

//                 "AIAndDoctorMismatch" =>
//                     "audit-warning",

//                 "AIAnalysisCompleted" =>
//                     "audit-ai",

//                 "ConsultationCreated" =>
//                     "audit-consultation",

//                 "ConsultationCompleted" =>
//                     "audit-consultation",

//                 "FinalReportSaved" =>
//                     "audit-report",

//                 "DoctorReviewed" =>
//                     "audit-report",

//                 _ =>
//                     "audit-neutral"
//             };
//         }
//     }
// }





//v2



using RadiologyConsultAI.Domain.Enums;

namespace RadiologyConsultAI.Web.ViewModels.Cases;

public class CaseDetailsViewModel
{

    // FULL FUSION V6

    public string? ExternalAnalysisId { get; set; }

    public string? ModelVersion { get; set; }

    public bool IsFusionV7 =>
        global::RadiologyConsultAI.Application.AI.FusionModelVersion.IsV7(ModelVersion);

    public bool HasFusionDecision =>
        global::RadiologyConsultAI.Application.AI.FusionModelVersion.HasFinalDecision(ModelVersion);

    public double? ClassificationMargin { get; set; }

    public double? ModelDisagreementScore { get; set; }

    public bool? LocalizationAvailable { get; set; }

    public string? LocalizationEvidenceStatus { get; set; }

    public int? DetectorCandidateCount { get; set; }

    public bool? AnatomyAvailable { get; set; }

    public string? ZoneEvidence { get; set; }

    public double? ZoneConfidence { get; set; }

    public double? ZoneMargin { get; set; }

    public bool? GradCamAvailable { get; set; }

    public string? ClassifierMethod { get; set; }

    public string? DetectorMethod { get; set; }

    public string? AnatomyMethod { get; set; }

    public string? GradCamMethod { get; set; }

    public string? ZoneMethod { get; set; }

    public double? TotalInferenceMs { get; set; }

    public bool? AutomaticDiagnosticOverride { get; set; }

    public bool? ClinicalValidationCompleted { get; set; }

    public string? FusionDetailsJson { get; set; }

    // ============================================================
    // CASE
    // ============================================================

    public int Id { get; set; }

    public string PatientCode { get; set; } = string.Empty;

    public int? PatientId { get; set; }

    public string Title { get; set; } = string.Empty;

    public string? Description { get; set; }

    public StudyType StudyType { get; set; }

    public CaseStatus Status { get; set; }

    public DateTime CreatedAt { get; set; }


    // ============================================================
    // IMAGE
    // ============================================================

    public string? ImagePath { get; set; }

    public string? OriginalFileName { get; set; }


    // ============================================================
    // INITIAL DOCTOR OPINION
    // ============================================================

    public string? InitialOpinion { get; set; }


    // ============================================================
    // AI
    // ============================================================

    public bool HasAIAnalysis { get; set; }

    public bool? FractureDetected { get; set; }

    public double? FractureProbability { get; set; }

    public double? ClassificationThreshold { get; set; }

    // ============================================================
    // MODEL COMPARISON
    // ============================================================

    // DenseNet161 sprendimas (naujausioje analizėje)
    public bool? ClassificationFractureDetected { get; set; }

    // Faster R-CNN aptikimo rezultatas: null – nežinoma
    public bool? DetectorFractureDetected { get; set; }

    // Išsaugota modelių nesutapimo reikšmė (null – nežinoma)
    public bool? ModelDisagreement { get; set; }

    public string? DetectedZone { get; set; }

    public double? DetectionConfidence { get; set; }

    public double? FusionScore { get; set; }

    public string? AIModelVersion { get; set; }

    public DateTime? AICompletedAt { get; set; }


    // ============================================================
    // AI VISUALIZATIONS
    // ============================================================

    public string? GradCamPath { get; set; }

    public string? BoundingBoxPath { get; set; }

    public string? AnatomyMaskPath { get; set; }

    public string? CombinedResultPath { get; set; }


    // ============================================================
    // CONSULTATIONS
    // ============================================================

    public List<ConsultationListItemViewModel> Consultations { get; set; }
        = new();


    // ============================================================
    // FINAL REPORT
    // ============================================================

    public int? FinalReportId { get; set; }

    public string? FinalReportText { get; set; }

    public string? FinalReportAuthorName { get; set; }

    public DateTime? FinalReportCreatedAt { get; set; }

    public DateTime? FinalReportUpdatedAt { get; set; }


    // ============================================================
    // STRUCTURED DOCTOR CONCLUSION
    // ============================================================

    public bool? DoctorFractureDetected { get; set; }

    public string? DoctorDetectedZone { get; set; }


    // ============================================================
    // REVIEW / APPROVAL
    // ============================================================

    public bool FinalReportReviewedByDoctor { get; set; }

    public DateTime? FinalReportReviewedByDoctorAt { get; set; }

    public bool FinalReportApprovedByDoctor { get; set; }

    public DateTime? FinalReportApprovedByDoctorAt { get; set; }


    // ============================================================
    // E. SVEIKATA
    // ============================================================

    public bool FinalReportSubmittedToESveikata { get; set; }

    public DateTime? FinalReportSubmittedToESveikataAt { get; set; }

    public string? FinalReportESveikataReferenceNumber { get; set; }


    // ============================================================
    // AUDIT / CASE HISTORY
    // ============================================================

    public List<CaseAuditTimelineItemViewModel> AuditEvents { get; set; }
        = new();


    // ============================================================
    // DERIVED - REPORT
    // ============================================================

    public bool HasFinalReport =>
        FinalReportId.HasValue &&
        !string.IsNullOrWhiteSpace(FinalReportText);


    // ============================================================
    // DERIVED - CONSULTATIONS
    // ============================================================

    public int ConsultationCount =>
        Consultations?.Count ?? 0;


    public int CompletedConsultationCount =>
        Consultations?.Count(c =>
            string.Equals(
                c.Status,
                "Completed",
                StringComparison.OrdinalIgnoreCase
            ) ||
            string.Equals(
                c.Status,
                "Responded",
                StringComparison.OrdinalIgnoreCase
            )
        ) ?? 0;


    public int OpenConsultationCount =>
        ConsultationCount -
        CompletedConsultationCount;


    // ============================================================
    // DERIVED - AUDIT
    // ============================================================

    public bool HasAuditEvents =>
        AuditEvents != null &&
        AuditEvents.Count > 0;


    // ============================================================
    // DERIVED - INTEGRATED AI RESULT
    // ============================================================

    // Seni įrašai turi FractureDetected, tačiau neturi atskiro
    // ClassificationFractureDetected stulpelio reikšmės.
    public bool? DenseNetFractureDecision =>
        HasAIAnalysis
            ? ClassificationFractureDetected ?? FractureDetected
            : null;


    public bool HasModelComparisonData =>
        DenseNetFractureDecision.HasValue &&
        DetectorFractureDetected.HasValue;


    public bool DetectorFoundFracture =>
        DetectorFractureDetected == true;


    // OR taisyklė: teigiama, jei bent vienas modelis aptiko požymius.
    // false reikšmė nėra laikoma patvirtintu neigiamu rezultatu,
    // jei detektoriaus rezultatas nežinomas.
    public bool IntegratedFractureDetected =>
        HasAIAnalysis &&
        (
            HasFusionDecision
                ? FractureDetected == true
                : DenseNetFractureDecision == true || DetectorFoundFracture
        );


    // Aiškiai atskiriame patvirtintą neigiamą rezultatą
    // nuo atvejo, kai trūksta vieno modelio duomenų.
    public bool HasDefinitiveIntegratedAIResult =>
        HasAIAnalysis &&
        (
            HasFusionDecision
                ? FractureDetected.HasValue
                : IntegratedFractureDetected ||
                  (DenseNetFractureDecision == false &&
                   DetectorFractureDetected == false)
        );


    // Sprendžiame iš abiejų saugomų modelių atsakymų,
    // o ne pagal DetectionConfidence.HasValue.
    public bool ModelsDisagree =>
        HasModelComparisonData &&
        DenseNetFractureDecision != DetectorFractureDetected;


    public string ModelComparisonText =>
        !HasAIAnalysis
            ? "DI analizė neatlikta"
            : !HasModelComparisonData
                ? "Modelių palyginimui trūksta duomenų"
                : ModelsDisagree
                    ? "Modeliai nesutampa"
                    : "Modeliai sutampa";


    public string IntegratedAIResultText =>
        !HasAIAnalysis
            ? "DI analizė neatlikta"
            : IntegratedFractureDetected
                ? "Lūžio požymiai aptikti"
                : !HasDefinitiveIntegratedAIResult
                    ? "DenseNet161 lūžio požymių neaptiko; Faster R-CNN rezultatas nežinomas"
                    : "Lūžio požymių neaptikta";


    public string DetectedZoneText =>
        TranslateZone(DetectedZone);


    public string DoctorDetectedZoneText =>
        TranslateZone(DoctorDetectedZone);


    // ============================================================
    // AI VS DOCTOR
    // ============================================================

    public bool CanCompareDoctorAndAI =>
        HasDefinitiveIntegratedAIResult &&
        HasFinalReport &&
        DoctorFractureDetected.HasValue;


    public bool? DoctorAndAIFractureMatch
    {
        get
        {
            if (!CanCompareDoctorAndAI)
            {
                return null;
            }

            return
                IntegratedFractureDetected ==
                DoctorFractureDetected!.Value;
        }
    }


    public bool? DoctorAndAIZoneMatch
    {
        get
        {
            if (!CanCompareDoctorAndAI)
            {
                return null;
            }

            if (DoctorFractureDetected != true ||
                !IntegratedFractureDetected)
            {
                return null;
            }

            if (string.IsNullOrWhiteSpace(DoctorDetectedZone) ||
                string.IsNullOrWhiteSpace(DetectedZone))
            {
                return null;
            }

            return string.Equals(
                NormalizeZone(DoctorDetectedZone),
                NormalizeZone(DetectedZone),
                StringComparison.OrdinalIgnoreCase
            );
        }
    }


    public bool? DoctorAndAIOverallMatch
    {
        get
        {
            if (DoctorAndAIFractureMatch == null)
            {
                return null;
            }

            if (DoctorAndAIFractureMatch == false)
            {
                return false;
            }

            if (DoctorFractureDetected == false)
            {
                return true;
            }

            return DoctorAndAIZoneMatch != false;
        }
    }


    public string DoctorAndAIComparisonText
    {
        get
        {
            if (!HasFinalReport || !DoctorFractureDetected.HasValue)
            {
                return "Gydytojo galutinė struktūrizuota išvada dar nepateikta.";
            }

            if (!HasDefinitiveIntegratedAIResult)
            {
                return "DI rezultatų nepakanka palyginimui su gydytojo išvada.";
            }

            if (DoctorAndAIFractureMatch == false)
            {
                return "DI ir gydytojo išvada dėl lūžio nesutampa.";
            }

            if (DoctorFractureDetected == false)
            {
                return "DI ir gydytojo išvada dėl lūžio sutampa.";
            }

            if (DoctorAndAIZoneMatch == true)
            {
                return "DI ir gydytojo išvada dėl lūžio bei anatominės zonos sutampa.";
            }

            if (DoctorAndAIZoneMatch == false)
            {
                return "DI ir gydytojo išvada dėl lūžio sutampa, tačiau anatominė zona nesutampa.";
            }

            return "DI ir gydytojo išvada dėl lūžio sutampa.";
        }
    }


    // ============================================================
    // WORKFLOW
    // ============================================================

    public string WorkflowStatusText
    {
        get
        {
            if (FinalReportSubmittedToESveikata)
            {
                return global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Workflow.Submitted", "Pateikta į e. sveikatą");
            }

            if (FinalReportApprovedByDoctor)
            {
                return global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Workflow.Approved", "Patvirtinta gydytojo");
            }

            if (FinalReportReviewedByDoctor)
            {
                return global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Workflow.Reviewed", "Peržiūrėta gydytojo");
            }

            if (HasFinalReport)
            {
                return global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Workflow.ReportPrepared", "Aprašas parengtas");
            }

            if (OpenConsultationCount > 0)
            {
                return global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Workflow.AwaitingConsultation", "Laukiama konsultacijos");
            }

            if (ConsultationCount > 0)
            {
                return global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Workflow.ConsultationCompleted", "Konsultacija atlikta");
            }

            if (HasAIAnalysis)
            {
                return global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Workflow.AICompleted", "DI analizė atlikta");
            }

            return global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Workflow.NewCase", "Naujas atvejis");
        }
    }


    // ============================================================
    // HELPERS
    // ============================================================

    private static string? NormalizeZone(
        string? zone
    )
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


    private static string TranslateZone(
        string? zone
    )
    {
        return NormalizeZone(zone) switch
        {
            "proximal" => "Proksimalinė",
            "shaft" => "Diafizė",
            "distal" => "Distalinė",
            "undetermined" => "Nenustatyta",
            _ => "Nenustatyta"
        };
    }
}


// ============================================================
// CONSULTATION ITEM
// ============================================================

public class ConsultationListItemViewModel
{
    public int Id { get; set; }

    public string RequestedByName { get; set; } = string.Empty;

    public string? ConsultantName { get; set; }

    public string? ConsultantSpecialty { get; set; }

    public string Question { get; set; } = string.Empty;

    public string? Response { get; set; }

    public string? Recommendation { get; set; }

    public string Status { get; set; } = string.Empty;

    public DateTime RequestedAt { get; set; }

    public DateTime? RespondedAt { get; set; }

    public DateTime? CompletedAt { get; set; }
}


// ============================================================
// AUDIT TIMELINE ITEM
// ============================================================

public class CaseAuditTimelineItemViewModel
{
    public int Id { get; set; }

    public string EventType { get; set; } = string.Empty;

    public string Source { get; set; } = string.Empty;

    public string? ActorName { get; set; }

    public string Summary { get; set; } = string.Empty;

    public string? Details { get; set; }

    public bool? FractureDetected { get; set; }

    public string? DetectedZone { get; set; }

    public double? Confidence { get; set; }

    public DateTime CreatedAt { get; set; }


    // ============================================================
    // DISPLAY HELPERS
    // ============================================================

    public string DisplayTitle
    {
        get
        {
            return EventType switch
            {
                "AIAnalysisCompleted" =>
                    "DI analizė atlikta",

                "FinalReportSaved" =>
                    "Galutinis aprašas išsaugotas",

                "DoctorReviewed" =>
                    "Aprašas peržiūrėtas",

                "DoctorApproved" =>
                    "Aprašas patvirtintas",

                "SubmittedToESveikata" =>
                    "Pateikta į e. sveikatą",

                "AIAndDoctorMatch" =>
                    "DI ir gydytojo išvada sutapo",

                "AIAndDoctorMismatch" =>
                    "DI ir gydytojo išvada nesutapo",

                "ConsultationCreated" =>
                    "Sukurta konsultacija",

                "ConsultationCompleted" =>
                    "Konsultacija užbaigta",

                "CaseCreated" =>
                    "Atvejis sukurtas",

                _ =>
                    string.IsNullOrWhiteSpace(Summary)
                        ? EventType
                        : Summary
            };
        }
    }


    public string Icon
    {
        get
        {
            return EventType switch
            {
                "CaseCreated" => "＋",

                "AIAnalysisCompleted" => "✦",

                "ConsultationCreated" => "💬",

                "ConsultationCompleted" => "✓",

                "FinalReportSaved" => "▤",

                "DoctorReviewed" => "◉",

                "DoctorApproved" => "✓",

                "SubmittedToESveikata" => "↗",

                "AIAndDoctorMatch" => "✓",

                "AIAndDoctorMismatch" => "!",

                _ => "•"
            };
        }
    }


    public string CssClass
    {
        get
        {
            return EventType switch
            {
                "SubmittedToESveikata" =>
                    "audit-success",

                "DoctorApproved" =>
                    "audit-success",

                "AIAndDoctorMatch" =>
                    "audit-success",

                "AIAndDoctorMismatch" =>
                    "audit-warning",

                "AIAnalysisCompleted" =>
                    "audit-ai",

                "ConsultationCreated" =>
                    "audit-consultation",

                "ConsultationCompleted" =>
                    "audit-consultation",

                "FinalReportSaved" =>
                    "audit-report",

                "DoctorReviewed" =>
                    "audit-report",

                _ =>
                    "audit-neutral"
            };
        }
    }
}