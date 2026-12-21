namespace RadiologyConsultAI.Web.ViewModels.Audit;

public class AuditDashboardViewModel
{
    // =====================================================
    // FILTRAI
    // =====================================================

    public DateTime? DateFrom { get; set; }

    public DateTime? DateTo { get; set; }

    public string? DoctorName { get; set; }

    public string? Zone { get; set; }

    public string? MatchStatus { get; set; }

    public bool? FractureDetected { get; set; }


    // =====================================================
    // PAGRINDINIAI RODIKLIAI
    // =====================================================

    public int TotalCases { get; set; }

    public int TotalWithDoctorConclusion { get; set; }

    public int TotalApproved { get; set; }

    public int TotalSubmittedToESveikata { get; set; }


    // =====================================================
    // DI VS GYDYTOJAS
    // =====================================================

    public int AIMatches { get; set; }

    public int AIMismatches { get; set; }

    public double AIMatchPercentage =>
        TotalWithDoctorConclusion > 0
            ? (double)AIMatches / TotalWithDoctorConclusion * 100.0
            : 0;


    // =====================================================
    // CONFUSION MATRIX
    // =====================================================

    public int TruePositive { get; set; }

    public int TrueNegative { get; set; }

    public int FalsePositive { get; set; }

    public int FalseNegative { get; set; }


    public int BinaryEvaluationTotal =>
        TruePositive +
        TrueNegative +
        FalsePositive +
        FalseNegative;


    public double Accuracy =>
        BinaryEvaluationTotal > 0
            ? (double)(TruePositive + TrueNegative)
              / BinaryEvaluationTotal
              * 100.0
            : 0;


    public double Sensitivity =>
        TruePositive + FalseNegative > 0
            ? (double)TruePositive
              / (TruePositive + FalseNegative)
              * 100.0
            : 0;


    public double Specificity =>
        TrueNegative + FalsePositive > 0
            ? (double)TrueNegative
              / (TrueNegative + FalsePositive)
              * 100.0
            : 0;


    public double Precision =>
        TruePositive + FalsePositive > 0
            ? (double)TruePositive
              / (TruePositive + FalsePositive)
              * 100.0
            : 0;


    public double F1Score
    {
        get
        {
            var precision =
                Precision / 100.0;

            var recall =
                Sensitivity / 100.0;

            if (precision + recall == 0)
            {
                return 0;
            }

            return
                2 * precision * recall /
                (precision + recall) *
                100.0;
        }
    }


    // =====================================================
    // ZONŲ STATISTIKA
    // =====================================================

    public List<ZoneStatisticsViewModel> ZoneStatistics { get; set; }
        = new();


    // =====================================================
    // AUDITO ISTORIJA
    // =====================================================

    public List<AuditEventListItemViewModel> AuditEvents { get; set; }
        = new();


    // =====================================================
    // FILTRŲ PASIRINKIMAI
    // =====================================================

    public List<string> DoctorOptions { get; set; }
        = new();

    public List<string> ZoneOptions { get; set; }
        = new()
        {
            "Proximal",
            "Shaft",
            "Distal",
            "Undetermined"
        };
}


public class ZoneStatisticsViewModel
{
    public string Zone { get; set; } = string.Empty;

    public int Total { get; set; }

    public int Matches { get; set; }

    public int Mismatches { get; set; }


    public double Accuracy =>
        Total > 0
            ? (double)Matches / Total * 100.0
            : 0;
}


public class AuditEventListItemViewModel
{
    public int Id { get; set; }

    public int MedicalCaseId { get; set; }

    public string PatientCode { get; set; } = string.Empty;

    public string CaseTitle { get; set; } = string.Empty;

    public string EventType { get; set; } = string.Empty;

    public string Source { get; set; } = string.Empty;

    public string? ActorName { get; set; }

    public string Summary { get; set; } = string.Empty;

    public string? Details { get; set; }

    public bool? FractureDetected { get; set; }

    public string? DetectedZone { get; set; }

    public double? Confidence { get; set; }

    public DateTime CreatedAt { get; set; }
}