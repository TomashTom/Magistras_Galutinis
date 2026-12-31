using RadiologyConsultAI.Web.ViewModels.Cases;

namespace RadiologyConsultAI.Web.ViewModels.Patients;

public class PatientListItemViewModel
{
    public int Id { get; set; }
    public string PatientCode { get; set; } = string.Empty;
    public DateTime CreatedAt { get; set; }
    public int CaseCount { get; set; }
    public int? LastCaseId { get; set; }
    public string? LastCaseTitle { get; set; }
    public DateTime? LastCaseAt { get; set; }
    public string LastCaseStatus { get; set; } = global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Patients.NoStudies", "Tyrimų nėra");
    public string LastCaseStatusClass { get; set; } = "status-new";
    public int NeedsReviewCount { get; set; }
    public int DisagreementCount { get; set; }
}

public class PatientDetailsViewModel
{
    public int Id { get; set; }
    public string PatientCode { get; set; } = string.Empty;
    public DateTime CreatedAt { get; set; }
    public List<PatientCaseSummaryViewModel> Cases { get; set; } = new();
    public List<UnassignedCaseOptionViewModel> UnassignedCases { get; set; } = new();
}

// Palikta suderinamumui su kitomis esamomis projekto dalimis.
public class PatientCaseItemViewModel
{
    public int Id { get; set; }
    public string Title { get; set; } = string.Empty;
    public DateTime CreatedAt { get; set; }
    public string Status { get; set; } = string.Empty;
}


// Paciento tyrimas: bazines DI/busenos reiksmes paveldimos is bendro atveju modelio.
public class PatientCaseSummaryViewModel : CaseListItemViewModel
{
    public bool ModelsDisagree { get; set; }

    public bool IsIntegratedFusionAnalysis { get; set; }

    public bool IsFusionV7Analysis { get; set; }

    public int ExpectedClassifierCount =>
        IsFusionV7Analysis ? 2 : 8;

    public bool LegacyDecisionConflict { get; set; }

    public string? PatientFusionDetailsJson { get; set; }

    public int? PositiveClassifierVotes
    {
        get
        {
            if (!IsIntegratedFusionAnalysis ||
                string.IsNullOrWhiteSpace(PatientFusionDetailsJson))
                return null;

            try
            {
                using var document =
                    System.Text.Json.JsonDocument.Parse(
                        PatientFusionDetailsJson);

                if (document.RootElement.ValueKind !=
                    System.Text.Json.JsonValueKind.Object)
                    return null;

                if (!document.RootElement.TryGetProperty(
                    "individualClassifierProbabilities",
                    out var classifiers))
                    return null;

                if (classifiers.ValueKind !=
                    System.Text.Json.JsonValueKind.Object)
                    return null;

                var count = 0;
                var positive = 0;

                var names =
                    new System.Collections.Generic.HashSet<string>(
                        System.StringComparer.Ordinal);

                foreach (var item in classifiers.EnumerateObject())
                {
                    if (!names.Add(item.Name))
                        return null;

                    if (item.Value.ValueKind !=
                        System.Text.Json.JsonValueKind.Number ||
                        !item.Value.TryGetDouble(out var probability) ||
                        !double.IsFinite(probability) ||
                        probability < 0 ||
                        probability > 1)
                        return null;

                    count++;

                    if (probability >= 0.50)
                        positive++;
                }

                return count == ExpectedClassifierCount ? positive : null;
            }
            catch (System.Text.Json.JsonException)
            {
                return null;
            }
        }
    }

    public bool HasActionableNextStep =>
        !SubmittedToESveikata && !ApprovedByDoctor;
    public bool NeedsDoctorReview => HasAIAnalysis && !ReviewedByDoctor &&
        !ApprovedByDoctor && !SubmittedToESveikata;

    public string NextStepText
    {
        get
        {
            if (SubmittedToESveikata) return string.Empty;
            if (ApprovedByDoctor) return string.Empty;
            if (HasFinalReport) return global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("NextStep.ApproveReport", "Patvirtinti gydytojo aprašą");
            if (ModelsDisagree) return global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("NextStep.ReviewDisagreement", "Peržiūrėti modelių nesutarimą");
            if (HasAIAnalysis) return global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("NextStep.PrepareReport", "Parengti gydytojo aprašą");
            return global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("NextStep.PerformAI", "Atlikti DI analizę");
        }
    }
}

public class UnassignedCaseOptionViewModel
{
    public int Id { get; set; }
    public string Title { get; set; } = string.Empty;
    public string OldPatientCode { get; set; } = string.Empty;
    public DateTime CreatedAt { get; set; }
}

// Du atvejai palyginami tik patikrinus ju priklausomybe tam paciam PatientId.
public class PatientComparisonViewModel
{
    public int PatientId { get; set; }
    public string PatientCode { get; set; } = string.Empty;
    public PatientComparisonCaseViewModel Left { get; set; } = new();
    public PatientComparisonCaseViewModel Right { get; set; } = new();
}

public class PatientComparisonCaseViewModel
{
    public PatientCaseSummaryViewModel Case { get; set; } = new();
    public string? OriginalImagePath { get; set; }
    public string? GradCamPath { get; set; }
    public string? BoundingBoxPath { get; set; }
    public string? AnatomyMaskPath { get; set; }
    public string? CombinedResultPath { get; set; }
}
