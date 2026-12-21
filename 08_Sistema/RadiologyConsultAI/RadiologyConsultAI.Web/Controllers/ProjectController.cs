using Microsoft.AspNetCore.Mvc;

namespace RadiologyConsultAI.Web.Controllers;

public sealed class ProjectController : Controller
{
    [HttpGet]
    public IActionResult Index()
    {
        return View();
    }
}