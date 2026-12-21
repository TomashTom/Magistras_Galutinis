using System.Globalization;
using System.Resources;

namespace RadiologyConsultAI.Web.Services;

public static class ClinicalDisplayText
{
    private static readonly ResourceManager Resources = new(
        "RadiologyConsultAI.Web.Resources.SharedResource",
        typeof(global::RadiologyConsultAI.Web.SharedResource).Assembly);

    public static string Get(string key, string fallback)
    {
        try
        {
            return Resources.GetString(
                key,
                CultureInfo.CurrentUICulture
            ) ?? fallback;
        }
        catch (MissingManifestResourceException)
        {
            return fallback;
        }
    }
}
