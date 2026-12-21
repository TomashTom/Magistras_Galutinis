using System.Net.Http.Json;
using RadiologyConsultAI.Application.AI;

namespace RadiologyConsultAI.Infrastructure.AI;

public class AIAnalysisService : IAIAnalysisService
{
    private readonly HttpClient _httpClient;

    public AIAnalysisService(HttpClient httpClient)
    {
        _httpClient = httpClient;
    }

    public async Task<AIAnalysisResult> AnalyzeAsync(
        string imagePath,
        CancellationToken cancellationToken = default)
    {
        if (!File.Exists(imagePath))
        {
            throw new FileNotFoundException(
                "DI analizei skirtas vaizdas nerastas.",
                imagePath);
        }

        // Vaizdą siunčiame Python servisui kaip multipart/form-data
        await using var imageStream = File.OpenRead(imagePath);

        using var imageContent = new StreamContent(imageStream);

        using var form = new MultipartFormDataContent();

        form.Add(
            imageContent,
            "file",
            Path.GetFileName(imagePath));

        var response = await _httpClient.PostAsync(
            "/api/analyze",
            form,
            cancellationToken);

        response.EnsureSuccessStatusCode();

        var result = await response.Content
            .ReadFromJsonAsync<AIAnalysisResult>(
                cancellationToken: cancellationToken);

        if (result == null)
        {
            throw new InvalidOperationException(
                "DI servisas negrąžino analizės rezultato.");
        }

        return result;
    }
}