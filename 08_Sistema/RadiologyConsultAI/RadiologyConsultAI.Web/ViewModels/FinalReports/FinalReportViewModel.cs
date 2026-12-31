using System.ComponentModel.DataAnnotations;
using RadiologyConsultAI.Domain.Enums;

namespace RadiologyConsultAI.Web.ViewModels.FinalReports;

public class FinalReportViewModel
{
    // =====================================================
    // TYRIMO ATVEJIS
    // =====================================================

    public int MedicalCaseId { get; set; }

    public int? FinalReportId { get; set; }

    public string PatientCode { get; set; } = string.Empty;

    public int? PatientId { get; set; }

    public string CaseTitle { get; set; } = string.Empty;

    public StudyType StudyType { get; set; }

    public DateTime CaseCreatedAt { get; set; }


    // =====================================================
    // GALUTINIS APRAŠAS
    // =====================================================

    [Display(Name = "Aprašą parengė")]
    [Required(ErrorMessage = "Nurodykite gydytoją.")]
    [StringLength(150)]
    public string AuthorName { get; set; } = "Demo gydytojas";


    [Display(Name = "Galutinis tyrimo aprašas")]
    [Required(ErrorMessage = "Įrašykite galutinį tyrimo aprašą.")]
    [StringLength(
        8000,
        ErrorMessage = "Galutinis aprašas negali būti ilgesnis nei 8000 simbolių."
    )]
    public string ReportText { get; set; } = string.Empty;


    public DateTime? ReportCreatedAt { get; set; }

    public DateTime? ReportUpdatedAt { get; set; }


    // =====================================================
    // STRUKTŪRIZUOTA GYDYTOJO IŠVADA
    // =====================================================

    [Display(Name = "Lūžis")]
    public bool? DoctorFractureDetected { get; set; }


    [Display(Name = "Anatominė zona")]
    [StringLength(50)]
    public string? DoctorDetectedZone { get; set; }


    // =====================================================
    // DI SANTRAUKA PALYGINIMUI
    // =====================================================

    public bool HasAIAnalysis { get; set; }

    public bool? AIFractureDetected { get; set; }

    public double? AIFractureProbability { get; set; }

    public string? AIDetectedZone { get; set; }

    public double? AIDetectionConfidence { get; set; }

    public double? AIFusionScore { get; set; }
    // Full Fusion V6
    public string? AIModelVersion { get; set; }

    public bool IsFusionV7 =>
        global::RadiologyConsultAI.Application.AI.FusionModelVersion.IsV7(AIModelVersion);

    public bool HasFusionDecision =>
        global::RadiologyConsultAI.Application.AI.FusionModelVersion.HasFinalDecision(AIModelVersion);
    public double? AIClassificationThreshold { get; set; }
    public double? AIClassificationMargin { get; set; }
    public double? AIModelDisagreementScore { get; set; }
    public bool? AILocalizationAvailable { get; set; }
    public string? AILocalizationEvidenceStatus { get; set; }
    public int? AIDetectorCandidateCount { get; set; }
    public bool? AIAnatomyAvailable { get; set; }
    public bool? AIGradCamAvailable { get; set; }
    public double? AIZoneConfidence { get; set; }
    public double? AIZoneMargin { get; set; }
    public string? AIZoneEvidence { get; set; }
    public double? AITotalInferenceMs { get; set; }
    public bool? AIClinicalValidationCompleted { get; set; }



    // =====================================================
    // GYDYTOJO PERŽIŪRA / PATVIRTINIMAS
    // =====================================================

    public bool ReviewedByDoctor { get; set; }

    public DateTime? ReviewedByDoctorAt { get; set; }


    public bool ApprovedByDoctor { get; set; }

    public DateTime? ApprovedByDoctorAt { get; set; }


    // =====================================================
    // E. SVEIKATOS PATEIKIMAS
    // =====================================================

    public bool SubmittedToESveikata { get; set; }

    public DateTime? SubmittedToESveikataAt { get; set; }

    public string? ESveikataReferenceNumber { get; set; }


    // =====================================================
    // UI BŪSENOS
    // =====================================================

    public bool HasFinalReport =>
        FinalReportId.HasValue &&
        !string.IsNullOrWhiteSpace(ReportText);


    public bool CanApprove =>
        HasFinalReport &&
        DoctorFractureDetected.HasValue &&
        !string.IsNullOrWhiteSpace(DoctorDetectedZone);


    public bool CanSubmitToESveikata =>
        ApprovedByDoctor &&
        !SubmittedToESveikata;


    // =====================================================
    // DI IR GYDYTOJO SUTAPIMAS
    // =====================================================

    public bool CanCompareDoctorAndAI =>
        HasAIAnalysis &&
        AIFractureDetected.HasValue &&
        DoctorFractureDetected.HasValue;


    public bool? DoctorAndAIFractureMatch
    {
        get
        {
            if (!CanCompareDoctorAndAI)
            {
                return null;
            }

            return AIFractureDetected == DoctorFractureDetected;
        }
    }


    public bool? DoctorAndAIZoneMatch
    {
        get
        {
            if (!HasAIAnalysis ||
                !DoctorFractureDetected.HasValue ||
                DoctorFractureDetected == false ||
                AIFractureDetected != true ||
                string.IsNullOrWhiteSpace(AIDetectedZone) ||
                string.IsNullOrWhiteSpace(DoctorDetectedZone))
            {
                return null;
            }

            return string.Equals(
                NormalizeZone(AIDetectedZone),
                NormalizeZone(DoctorDetectedZone),
                StringComparison.OrdinalIgnoreCase
            );
        }
    }


    public string DoctorAndAIComparisonText
    {
        get
        {
            if (!CanCompareDoctorAndAI)
            {
                return "Nepakanka duomenų palyginimui.";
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
                return "DI ir gydytojo išvada dėl lūžio ir jo zonos sutampa.";
            }

            if (DoctorAndAIZoneMatch == false)
            {
                return "DI ir gydytojo išvada dėl lūžio sutampa, tačiau anatominė zona nesutampa.";
            }

            return "DI ir gydytojo išvada dėl lūžio sutampa.";
        }
    }


    // =====================================================
    // ZONŲ NORMALIZAVIMAS
    // =====================================================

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
}
