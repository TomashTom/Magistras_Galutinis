
namespace RadiologyConsultAI.Application.AI;

public static class FusionModelVersion
{
    public static bool IsV7(string? version) =>
        version?.StartsWith(
            "Full Fusion V7",
            System.StringComparison.OrdinalIgnoreCase) == true;

    public static bool HasFinalDecision(string? version) =>
        IsV7(version) ||
        version?.StartsWith(
            "Full Fusion V6",
            System.StringComparison.OrdinalIgnoreCase) == true;
}
