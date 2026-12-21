namespace RadiologyConsultAI.Domain.Enums;

public enum CaseStatus
{
    Draft = 1,
    ReadyForAnalysis = 2,
    AICompleted = 3,
    ConsultationRequested = 4,
    UnderConsultation = 5,
    ConsultationCompleted = 6,
    FinalReportDraft = 7,
    FinalReportApproved = 8,
    Closed = 9
}
