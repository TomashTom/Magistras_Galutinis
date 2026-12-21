using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;
using RadiologyConsultAI.Domain.Entities;
using RadiologyConsultAI.Infrastructure.Data;
using RadiologyConsultAI.Web.ViewModels.Consultations;

namespace RadiologyConsultAI.Web.Controllers;

public class ConsultationsController : Controller
{
    private readonly ApplicationDbContext _context;


    public ConsultationsController(
        ApplicationDbContext context
    )
    {
        _context = context;
    }


    // =====================================================
    // CREATE - GET
    // =====================================================

    [HttpGet]
    public async Task<IActionResult> Create(
        int caseId
    )
    {
        var medicalCase =
            await _context.MedicalCases
                .Include(c => c.Patient)
                .AsNoTracking()
                .FirstOrDefaultAsync(
                    c => c.Id == caseId
                );


        if (medicalCase == null)
        {
            return NotFound();
        }


        var model =
            new CreateConsultationViewModel
            {
                MedicalCaseId =
                    medicalCase.Id,

                PatientCode =
                    medicalCase.Patient?.PatientCode ?? medicalCase.PatientCode,

                CaseTitle =
                    medicalCase.Title,

                RequestedByName =
                    string.Empty
            };


        return View(model);
    }


    // =====================================================
    // CREATE - POST
    // =====================================================

    [HttpPost]
    [ValidateAntiForgeryToken]
    public async Task<IActionResult> Create(
        CreateConsultationViewModel model
    )
    {
        var medicalCase =
            await _context.MedicalCases
                .Include(c => c.Patient)
                .FirstOrDefaultAsync(
                    c => c.Id == model.MedicalCaseId
                );


        if (medicalCase == null)
        {
            return NotFound();
        }


        // -------------------------------------------------
        // DISPLAY DATA
        // -------------------------------------------------

        model.PatientCode =
            medicalCase.Patient?.PatientCode ?? medicalCase.PatientCode;

        model.CaseTitle =
            medicalCase.Title;


        if (!ModelState.IsValid)
        {
            return View(model);
        }


        // -------------------------------------------------
        // CONSULTATION
        // -------------------------------------------------

        var requestedAt =
            DateTime.UtcNow;


        var consultation =
            new MedicalConsultation
            {
                MedicalCaseId =
                    medicalCase.Id,

                RequestedByName =
                    model.RequestedByName.Trim(),

                ConsultantName =
                    string.IsNullOrWhiteSpace(
                        model.ConsultantName
                    )
                        ? null
                        : model.ConsultantName.Trim(),

                ConsultantSpecialty =
                    string.IsNullOrWhiteSpace(
                        model.ConsultantSpecialty
                    )
                        ? null
                        : model.ConsultantSpecialty.Trim(),

                Question =
                    model.Question.Trim(),

                Status =
                    "Pending",

                RequestedAt =
                    requestedAt
            };


        _context.MedicalConsultations.Add(
            consultation
        );


        medicalCase.UpdatedAt =
            requestedAt;


        // -------------------------------------------------
        // SAVE CONSULTATION
        // -------------------------------------------------

        await _context.SaveChangesAsync();


        // -------------------------------------------------
        // AUDIT EVENT
        // CONSULTATION CREATED
        // -------------------------------------------------

        var consultantDisplay =
            !string.IsNullOrWhiteSpace(
                consultation.ConsultantName
            )
                ? consultation.ConsultantName
                : "Konsultantas nenurodytas";


        var specialtyDisplay =
            !string.IsNullOrWhiteSpace(
                consultation.ConsultantSpecialty
            )
                ? consultation.ConsultantSpecialty
                : "specialybė nenurodyta";


        var createdAuditEvent =
            new CaseAuditEvent
            {
                MedicalCaseId =
                    medicalCase.Id,

                EventType =
                    "ConsultationCreated",

                Source =
                    "Doctor",

                ActorName =
                    consultation.RequestedByName,

                Summary =
                    "Sukurta nauja konsultacijos užklausa.",

                Details =
                    $"Konsultacija #{consultation.Id}. " +
                    $"Konsultantas: {consultantDisplay}. " +
                    $"Specialybė: {specialtyDisplay}. " +
                    $"Klausimas: {consultation.Question}",

                CreatedAt =
                    requestedAt
            };


        _context.CaseAuditEvents.Add(
            createdAuditEvent
        );


        await _context.SaveChangesAsync();


        // -------------------------------------------------
        // SUCCESS
        // -------------------------------------------------

        TempData["SuccessMessage"] =
            "Konsultacijos užklausa sukurta sėkmingai.";


        return RedirectToAction(
            "Details",
            "Cases",
            new
            {
                id = medicalCase.Id
            }
        );
    }


    // =====================================================
    // RESPOND - GET
    // =====================================================

    [HttpGet]
    public async Task<IActionResult> Respond(
        int id
    )
    {
        var consultation =
            await _context.MedicalConsultations
                .AsNoTracking()
                .FirstOrDefaultAsync(
                    c => c.Id == id
                );


        if (consultation == null)
        {
            return NotFound();
        }


        var medicalCase =
            await _context.MedicalCases
                .Include(c => c.Patient)
                .AsNoTracking()
                .FirstOrDefaultAsync(
                    c =>
                        c.Id ==
                        consultation.MedicalCaseId
                );


        if (medicalCase == null)
        {
            return NotFound();
        }


        var model =
            new RespondConsultationViewModel
            {
                ConsultationId =
                    consultation.Id,

                MedicalCaseId =
                    medicalCase.Id,

                PatientCode =
                    medicalCase.Patient?.PatientCode ?? medicalCase.PatientCode,

                CaseTitle =
                    medicalCase.Title,

                RequestedByName =
                    consultation.RequestedByName,

                ConsultantName =
                    consultation.ConsultantName,

                ConsultantSpecialty =
                    consultation.ConsultantSpecialty,

                Question =
                    consultation.Question,

                Response =
                    consultation.Response
                    ?? string.Empty,

                Recommendation =
                    consultation.Recommendation
            };


        return View(model);
    }


    // =====================================================
    // RESPOND - POST
    // =====================================================

    [HttpPost]
    [ValidateAntiForgeryToken]
    public async Task<IActionResult> Respond(
        RespondConsultationViewModel model
    )
    {
        var consultation =
            await _context.MedicalConsultations
                .FirstOrDefaultAsync(
                    c =>
                        c.Id ==
                        model.ConsultationId
                );


        if (consultation == null)
        {
            return NotFound();
        }


        var medicalCase =
            await _context.MedicalCases
                .Include(c => c.Patient)
                .FirstOrDefaultAsync(
                    c =>
                        c.Id ==
                        consultation.MedicalCaseId
                );


        if (medicalCase == null)
        {
            return NotFound();
        }


        // -------------------------------------------------
        // DISPLAY DATA
        // -------------------------------------------------

        model.MedicalCaseId =
            medicalCase.Id;

        model.PatientCode =
            medicalCase.Patient?.PatientCode ?? medicalCase.PatientCode;

        model.CaseTitle =
            medicalCase.Title;

        model.RequestedByName =
            consultation.RequestedByName;

        model.ConsultantName =
            consultation.ConsultantName;

        model.ConsultantSpecialty =
            consultation.ConsultantSpecialty;

        model.Question =
            consultation.Question;


        if (!ModelState.IsValid)
        {
            return View(model);
        }


        // -------------------------------------------------
        // CHECK IF THIS IS FIRST COMPLETION
        // -------------------------------------------------

        var wasAlreadyCompleted =
            string.Equals(
                consultation.Status,
                "Completed",
                StringComparison.OrdinalIgnoreCase
            );


        // -------------------------------------------------
        // UPDATE CONSULTATION
        // -------------------------------------------------

        var completedAt =
            DateTime.UtcNow;


        consultation.Response =
            model.Response.Trim();


        consultation.Recommendation =
            string.IsNullOrWhiteSpace(
                model.Recommendation
            )
                ? null
                : model.Recommendation.Trim();


        consultation.Status =
            "Completed";


        consultation.RespondedAt =
            completedAt;


        consultation.CompletedAt =
            completedAt;


        medicalCase.UpdatedAt =
            completedAt;


        await _context.SaveChangesAsync();


        // -------------------------------------------------
        // AUDIT EVENT
        // FIRST COMPLETION
        // -------------------------------------------------

        if (!wasAlreadyCompleted)
        {
            var consultantActor =
                !string.IsNullOrWhiteSpace(
                    consultation.ConsultantName
                )
                    ? consultation.ConsultantName
                    : "Konsultantas";


            var details =
                $"Konsultacija #{consultation.Id} užbaigta. " +
                $"Atsakymas: {consultation.Response}";


            if (!string.IsNullOrWhiteSpace(
                consultation.Recommendation
            ))
            {
                details +=
                    $" Rekomendacija: {consultation.Recommendation}";
            }


            var completedAuditEvent =
                new CaseAuditEvent
                {
                    MedicalCaseId =
                        medicalCase.Id,

                    EventType =
                        "ConsultationCompleted",

                    Source =
                        "Doctor",

                    ActorName =
                        consultantActor,

                    Summary =
                        "Konsultantas pateikė atsakymą.",

                    Details =
                        details,

                    CreatedAt =
                        completedAt
                };


            _context.CaseAuditEvents.Add(
                completedAuditEvent
            );


            await _context.SaveChangesAsync();
        }
        else
        {
            // -------------------------------------------------
            // AUDIT EVENT
            // EXISTING RESPONSE EDITED
            // -------------------------------------------------

            var consultantActor =
                !string.IsNullOrWhiteSpace(
                    consultation.ConsultantName
                )
                    ? consultation.ConsultantName
                    : "Konsultantas";


            var updatedAuditEvent =
                new CaseAuditEvent
                {
                    MedicalCaseId =
                        medicalCase.Id,

                    EventType =
                        "ConsultationUpdated",

                    Source =
                        "Doctor",

                    ActorName =
                        consultantActor,

                    Summary =
                        "Konsultacijos atsakymas atnaujintas.",

                    Details =
                        $"Atnaujinta konsultacija #{consultation.Id}.",

                    CreatedAt =
                        completedAt
                };


            _context.CaseAuditEvents.Add(
                updatedAuditEvent
            );


            await _context.SaveChangesAsync();
        }


        // -------------------------------------------------
        // SUCCESS
        // -------------------------------------------------

        TempData["SuccessMessage"] =
            wasAlreadyCompleted
                ? "Konsultanto atsakymas atnaujintas sėkmingai."
                : "Konsultanto atsakymas išsaugotas sėkmingai.";


        return RedirectToAction(
            "Details",
            "Cases",
            new
            {
                id = medicalCase.Id
            }
        );
    }
}