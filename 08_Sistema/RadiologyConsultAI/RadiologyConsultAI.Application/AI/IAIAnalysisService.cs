namespace RadiologyConsultAI.Application.AI;

public interface IAIAnalysisService
{
    Task<AIAnalysisResult> AnalyzeAsync(
        string imagePath,
        CancellationToken cancellationToken = default);
}