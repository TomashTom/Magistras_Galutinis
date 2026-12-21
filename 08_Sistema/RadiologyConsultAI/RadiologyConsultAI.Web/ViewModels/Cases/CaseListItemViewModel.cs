using RadiologyConsultAI.Domain.Enums;

namespace RadiologyConsultAI.Web.ViewModels.Cases;

public class CaseListItemViewModel
{
    // ============================================================
    // CASE
    // ============================================================

    public int Id { get; set; }

    public string PatientCode { get; set; } = string.Empty;

    public int? PatientId { get; set; }

    public string Title { get; set; } = string.Empty;

    public StudyType StudyType { get; set; }

    public CaseStatus Status { get; set; }

    public DateTime CreatedAt { get; set; }


    // ============================================================
    // AI
    // ============================================================

    public bool HasAIAnalysis { get; set; }

    public bool? FractureDetected { get; set; }

    public string? DetectedZone { get; set; }

    public double? DetectionConfidence { get; set; }


    // ============================================================
    // CONSULTATIONS
    // ============================================================

    public int ConsultationCount { get; set; }

    public int OpenConsultationCount { get; set; }


    // ============================================================
    // FINAL REPORT
    // ============================================================

    public bool HasFinalReport { get; set; }

    public bool ReviewedByDoctor { get; set; }

    public bool ApprovedByDoctor { get; set; }


    // ============================================================
    // E. SVEIKATA
    // ============================================================

    public bool SubmittedToESveikata { get; set; }

    public DateTime? SubmittedToESveikataAt { get; set; }


    // ============================================================
    // WORKFLOW STATUS
    // ============================================================

    public string WorkflowStatusText
    {
        get
        {
            if (SubmittedToESveikata)
            {
                return global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Workflow.Submitted", "Pateikta į e. sveikatą");
            }

            if (ApprovedByDoctor)
            {
                return global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Workflow.Approved", "Patvirtinta gydytojo");
            }

            if (ReviewedByDoctor)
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


    public string WorkflowStatusClass
    {
        get
        {
            if (SubmittedToESveikata)
            {
                return "status-esveikata";
            }

            if (ApprovedByDoctor)
            {
                return "status-approved";
            }

            if (ReviewedByDoctor)
            {
                return "status-reviewed";
            }

            if (HasFinalReport)
            {
                return "status-report";
            }

            if (OpenConsultationCount > 0)
            {
                return "status-consultation";
            }

            if (HasAIAnalysis)
            {
                return "status-ai";
            }

            return "status-new";
        }
    }


    // ============================================================
    // AI DISPLAY
    // ============================================================

    public string AIResultText
    {
        get
        {
            if (!HasAIAnalysis)
            {
                return global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Diagnosis.NotPerformed", "Neatlikta");
            }

            return FractureDetected switch
            {
                true => global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Diagnosis.FractureSignsDetected", "Lūžio požymiai aptikti"),
                false => global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Diagnosis.FractureSignsNotDetected", "Lūžio požymių neaptikta"),
                null => global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Diagnosis.InsufficientResults", "DI rezultatų nepakanka")
            };
        }
    }


    public string ZoneText
    {
        get
        {
            return DetectedZone switch
            {
                "Proximal" => global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Zone.Proximal", "Proksimalinė"),
                "Shaft" => global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Zone.Shaft", "Diafizė"),
                "Distal" => global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Zone.Distal", "Distalinė"),
                "Undetermined" => global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Zone.Undetermined", "Nenustatyta"),
                null => "—",
                _ => DetectedZone
            };
        }
    }
}