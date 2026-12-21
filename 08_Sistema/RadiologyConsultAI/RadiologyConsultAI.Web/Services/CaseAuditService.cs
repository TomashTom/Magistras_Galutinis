using RadiologyConsultAI.Domain.Entities;
using RadiologyConsultAI.Infrastructure.Data;

namespace RadiologyConsultAI.Web.Services;

public class CaseAuditService
{
    private readonly ApplicationDbContext _context;

    public CaseAuditService(
        ApplicationDbContext context
    )
    {
        _context = context;
    }


    public async Task LogAsync(
        int medicalCaseId,
        string eventType,
        string source,
        string summary,
        string? actorName = null,
        string? details = null,
        bool? fractureDetected = null,
        string? detectedZone = null,
        double? confidence = null
    )
    {
        var auditEvent = new CaseAuditEvent
        {
            MedicalCaseId =
                medicalCaseId,

            EventType =
                eventType,

            Source =
                source,

            ActorName =
                actorName,

            Summary =
                summary,

            Details =
                details,

            FractureDetected =
                fractureDetected,

            DetectedZone =
                detectedZone,

            Confidence =
                confidence,

            CreatedAt =
                DateTime.UtcNow
        };


        _context.CaseAuditEvents.Add(
            auditEvent
        );


        await _context.SaveChangesAsync();
    }


    // ============================================================
    // FINAL REPORT SAVED
    // ============================================================

    public Task LogFinalReportSavedAsync(
        int medicalCaseId,
        string doctorName,
        bool? fractureDetected,
        string? detectedZone
    )
    {
        var details =
            BuildDoctorConclusionDetails(
                fractureDetected,
                detectedZone
            );


        return LogAsync(
            medicalCaseId: medicalCaseId,
            eventType: "FinalReportSaved",
            source: "Doctor",
            actorName: doctorName,
            summary: "Galutinis tyrimo aprašas išsaugotas",
            details: details,
            fractureDetected: fractureDetected,
            detectedZone: detectedZone
        );
    }


    // ============================================================
    // DOCTOR REVIEWED
    // ============================================================

    public Task LogDoctorReviewedAsync(
        int medicalCaseId,
        string doctorName,
        bool? fractureDetected,
        string? detectedZone
    )
    {
        return LogAsync(
            medicalCaseId: medicalCaseId,
            eventType: "DoctorReviewed",
            source: "Doctor",
            actorName: doctorName,
            summary: "Galutinis aprašas peržiūrėtas gydytojo",
            fractureDetected: fractureDetected,
            detectedZone: detectedZone
        );
    }


    // ============================================================
    // DOCTOR APPROVED
    // ============================================================

    public Task LogDoctorApprovedAsync(
        int medicalCaseId,
        string doctorName,
        bool? fractureDetected,
        string? detectedZone
    )
    {
        var details =
            BuildDoctorConclusionDetails(
                fractureDetected,
                detectedZone
            );


        return LogAsync(
            medicalCaseId: medicalCaseId,
            eventType: "DoctorApproved",
            source: "Doctor",
            actorName: doctorName,
            summary: "Galutinis aprašas patvirtintas gydytojo",
            details: details,
            fractureDetected: fractureDetected,
            detectedZone: detectedZone
        );
    }


    // ============================================================
    // E. SVEIKATA
    // ============================================================

    public Task LogSubmittedToESveikataAsync(
        int medicalCaseId,
        string doctorName,
        string? referenceNumber
    )
    {
        var details =
            string.IsNullOrWhiteSpace(referenceNumber)
                ? "Demonstracinė e. sveikatos pateikimo imitacija."
                : $"Demonstracinė e. sveikatos pateikimo imitacija. Pateikimo Nr.: {referenceNumber}";


        return LogAsync(
            medicalCaseId: medicalCaseId,
            eventType: "SubmittedToESveikata",
            source: "ESveikata",
            actorName: doctorName,
            summary: "Galutinis aprašas pateiktas į e. sveikatą",
            details: details
        );
    }


    // ============================================================
    // AI ANALYSIS
    // ============================================================

    public Task LogAIAnalysisCompletedAsync(
        int medicalCaseId,
        bool fractureDetected,
        string? detectedZone,
        double? confidence,
        string? details = null
    )
    {
        return LogAsync(
            medicalCaseId: medicalCaseId,
            eventType: "AIAnalysisCompleted",
            source: "AI",
            actorName: "DI sistema",
            summary:
                fractureDetected
                    ? "DI aptiko lūžio požymius"
                    : "DI lūžio požymių neaptiko",
            details: details,
            fractureDetected: fractureDetected,
            detectedZone: detectedZone,
            confidence: confidence
        );
    }


    // ============================================================
    // AI VS DOCTOR
    // ============================================================

    public Task LogAIComparisonAsync(
        int medicalCaseId,
        bool matches,
        bool? doctorFractureDetected,
        string? doctorZone,
        string details
    )
    {
        return LogAsync(
            medicalCaseId: medicalCaseId,
            eventType:
                matches
                    ? "AIAndDoctorMatch"
                    : "AIAndDoctorMismatch",

            source: "System",

            actorName:
                "Sistema",

            summary:
                matches
                    ? "DI ir gydytojo išvada sutampa"
                    : "DI ir gydytojo išvada nesutampa",

            details:
                details,

            fractureDetected:
                doctorFractureDetected,

            detectedZone:
                doctorZone
        );
    }


    // ============================================================
    // HELPERS
    // ============================================================

    private static string BuildDoctorConclusionDetails(
        bool? fractureDetected,
        string? detectedZone
    )
    {
        var fractureText =
            fractureDetected switch
            {
                true => "Lūžis: taip",
                false => "Lūžis: ne",
                _ => "Lūžis: nenurodyta"
            };


        var zoneText =
            detectedZone switch
            {
                "Proximal" => "Zona: proksimalinė",
                "Shaft" => "Zona: diafizė",
                "Distal" => "Zona: distalinė",
                "Undetermined" => "Zona: nenustatyta",
                null => "Zona: nenurodyta",
                _ => $"Zona: {detectedZone}"
            };


        return
            $"{fractureText}; {zoneText}.";
    }
}