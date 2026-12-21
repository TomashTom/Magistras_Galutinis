using Microsoft.AspNetCore.Localization;
using Microsoft.AspNetCore.Mvc;
using Microsoft.Extensions.Localization;
using System.Globalization;

namespace RadiologyConsultAI.Web.Controllers;

public sealed class LanguageController : Controller
{
    private readonly IStringLocalizer<SharedResource> _localizer;

    public LanguageController(
        IStringLocalizer<SharedResource> localizer)
    {
        _localizer = localizer;
    }

    [HttpPost]
    [ValidateAntiForgeryToken]
    public IActionResult SetLanguage(
        string culture,
        string? returnUrl)
    {
        if (culture != "lt-LT" && culture != "en-US")
        {
            return BadRequest(global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Language.Unsupported", "Nepalaikoma kalba."));
        }

        var cookieValue =
            CookieRequestCultureProvider.MakeCookieValue(
                new RequestCulture(culture)
            );

        Response.Cookies.Append(
            CookieRequestCultureProvider.DefaultCookieName,
            cookieValue,
            new CookieOptions
            {
                Expires = DateTimeOffset.UtcNow.AddYears(1),
                HttpOnly = true,
                IsEssential = true,
                SameSite = SameSiteMode.Lax,
                Secure = Request.IsHttps,
                Path = "/"
            }
        );

        if (!string.IsNullOrWhiteSpace(returnUrl)
            && Url.IsLocalUrl(returnUrl))
        {
            return LocalRedirect(returnUrl);
        }

        return RedirectToAction("Index", "Home");
    }

    [HttpGet]
    public IActionResult Status()
    {
        return Json(new
        {
            culture = CultureInfo.CurrentCulture.Name,
            uiCulture = CultureInfo.CurrentUICulture.Name,
            translation = _localizer["Localization.Ready"].Value,
            resourceFound =
                !_localizer["Localization.Ready"].ResourceNotFound,
            number = 1234.56.ToString("N2"),
            percentage = 0.816.ToString("P2")
        });
    }
}
