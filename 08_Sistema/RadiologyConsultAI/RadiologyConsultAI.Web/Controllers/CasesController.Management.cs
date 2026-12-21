// using Microsoft.AspNetCore.Mvc;
// using Microsoft.EntityFrameworkCore;
// using RadiologyConsultAI.Domain.Entities;
// using RadiologyConsultAI.Domain.Enums;
// using RadiologyConsultAI.Web.ViewModels.Cases;

// namespace RadiologyConsultAI.Web.Controllers;

// // Papildomi CasesController veiksmai.
// // Esamas CasesController lieka nepakeistas, išskyrus žodį "partial".
// public partial class CasesController
// {
//     // ------------------------------------------------------------
//     // EDIT (GET)
//     // ------------------------------------------------------------
//     [HttpGet]
//     public async Task<IActionResult> Edit(int id)
//     {
//         var medicalCase = await _context.MedicalCases
//             .AsNoTracking()
//             .FirstOrDefaultAsync(c => c.Id == id);

//         if (medicalCase == null)
//             return NotFound();

//         if (await IsCaseLockedAsync(id))
//         {
//             TempData["ErrorMessage"] =
//                 "Gydytojo patvirtinto arba į e. sveikatą pateikto atvejo redaguoti negalima.";
//             return RedirectToAction(nameof(Index));
//         }

//         return View(new EditMedicalCaseViewModel
//         {
//             Id = medicalCase.Id,
//             PatientCode = medicalCase.PatientCode,
//             Title = medicalCase.Title,
//             Description = medicalCase.Description,
//             StudyType = medicalCase.StudyType,
//             HasAIAnalysis = await _context.AIAnalyses
//                 .AnyAsync(a => a.MedicalCaseId == id)
//         });
//     }

//     // ------------------------------------------------------------
//     // EDIT (POST)
//     // ------------------------------------------------------------
//     [HttpPost]
//     [ValidateAntiForgeryToken]
//     public async Task<IActionResult> Edit(int id, EditMedicalCaseViewModel model)
//     {
//         if (id != model.Id)
//             return BadRequest();

//         if (!Enum.IsDefined(typeof(StudyType), model.StudyType))
//             ModelState.AddModelError(nameof(model.StudyType), "Netinkamas tyrimo tipas.");

//         var medicalCase = await _context.MedicalCases
//             .FirstOrDefaultAsync(c => c.Id == id);

//         if (medicalCase == null)
//             return NotFound();

//         if (await IsCaseLockedAsync(id))
//         {
//             TempData["ErrorMessage"] =
//                 "Atvejis jau patvirtintas arba pateiktas į e. sveikatą; pakeitimai neleidžiami.";
//             return RedirectToAction(nameof(Index));
//         }

//         var hasAI = await _context.AIAnalyses
//             .AnyAsync(a => a.MedicalCaseId == id);
//         model.HasAIAnalysis = hasAI;

//         // Po DI analizės tyrimo tipas nebekeistinas, kad išliktų
//         // tikslus ryšys su jau atlikta analize.
//         if (hasAI && medicalCase.StudyType != model.StudyType)
//         {
//             ModelState.AddModelError(
//                 nameof(model.StudyType),
//                 "Tyrimo tipo negalima keisti po atliktos DI analizės.");
//         }

//         if (!ModelState.IsValid)
//             return View(model);

//         var patientCode = model.PatientCode.Trim();
//         var title = model.Title.Trim();
//         var description = string.IsNullOrWhiteSpace(model.Description)
//             ? null
//             : model.Description.Trim();

//         var changed = new List<string>();
//         if (medicalCase.PatientCode != patientCode)
//             changed.Add("paciento / tyrimo kodas");
//         if (medicalCase.Title != title)
//             changed.Add("pavadinimas");
//         if (medicalCase.Description != description)
//             changed.Add("aprašymas");
//         if (medicalCase.StudyType != model.StudyType)
//             changed.Add("tyrimo tipas");

//         if (changed.Count == 0)
//         {
//             TempData["SuccessMessage"] = "Pakeitimų nėra.";
//             return RedirectToAction(nameof(Details), new { id });
//         }

//         medicalCase.PatientCode = patientCode;
//         medicalCase.Title = title;
//         medicalCase.Description = description;
//         medicalCase.StudyType = model.StudyType;

//         // Audito istorijoje saugome pakeistų laukų pavadinimus,
//         // ne paties paciento duomenų kopijas.
//         _context.CaseAuditEvents.Add(new CaseAuditEvent
//         {
//             MedicalCaseId = id,
//             EventType = "CaseEdited",
//             Source = "Doctor",
//             ActorName = "demo-doctor",
//             Summary = "Tyrimo atvejo informacija atnaujinta.",
//             Details = "Pakeisti laukai: " + string.Join(", ", changed) + ".",
//             CreatedAt = DateTime.UtcNow
//         });

//         await _context.SaveChangesAsync();

//         TempData["SuccessMessage"] = "Tyrimo atvejis sėkmingai atnaujintas.";
//         return RedirectToAction(nameof(Details), new { id });
//     }

//     // ------------------------------------------------------------
//     // DELETE (POST ONLY)
//     // ------------------------------------------------------------
//     // Saugumo sumetimais leidžiama šalinti tik neužbaigtus
//     // demonstracinius juodraščius BE DI, konsultacijų ir aprašo.
//     [HttpPost]
//     [ValidateAntiForgeryToken]
//     public async Task<IActionResult> Delete(int id)
//     {
//         var medicalCase = await _context.MedicalCases
//             .FirstOrDefaultAsync(c => c.Id == id);

//         if (medicalCase == null)
//         {
//             TempData["ErrorMessage"] = "Atvejis nerastas arba jau ištrintas.";
//             return RedirectToAction(nameof(Index));
//         }

//         if (!await CanDeleteDraftAsync(medicalCase))
//         {
//             TempData["ErrorMessage"] =
//                 "Šalinti galima tik juodraštį be DI analizių, konsultacijų ir galutinio aprašo. " +
//                 "Patvirtintų ir į e. sveikatą pateiktų atvejų trinti negalima.";
//             return RedirectToAction(nameof(Index));
//         }

//         // Ištriname priklausomus neapdoroto juodraščio įrašus,
//         // išsaugodami kitų atvejų duomenis.
//         await using var transaction = await _context.Database.BeginTransactionAsync();
//         try
//         {
//             var opinions = await _context.DoctorOpinions
//                 .Where(o => o.MedicalCaseId == id)
//                 .ToListAsync();
//             var images = await _context.MedicalImages
//                 .Where(i => i.MedicalCaseId == id)
//                 .ToListAsync();
//             var events = await _context.CaseAuditEvents
//                 .Where(e => e.MedicalCaseId == id)
//                 .ToListAsync();

//             // Tikriname dar sykį pačioje transakcijoje.
//             if (!await CanDeleteDraftAsync(medicalCase))
//             {
//                 TempData["ErrorMessage"] = "Atvejo būsena pasikeitė. Ištrynimas atšauktas.";
//                 await transaction.RollbackAsync();
//                 return RedirectToAction(nameof(Index));
//             }

//             _context.DoctorOpinions.RemoveRange(opinions);
//             _context.CaseAuditEvents.RemoveRange(events);
//             _context.MedicalImages.RemoveRange(images);
//             _context.MedicalCases.Remove(medicalCase);

//             await _context.SaveChangesAsync();
//             await transaction.CommitAsync();
//         }
//         catch (DbUpdateException)
//         {
//             await transaction.RollbackAsync();
//             TempData["ErrorMessage"] =
//                 "Nepavyko ištrinti atvejo: galbūt yra susijusių įrašų. Duomenys išsaugoti.";
//             return RedirectToAction(nameof(Index));
//         }

//         // Disko failus triname tik po sėkmingo DB ištrynimo.
//         // Katalogo vardą sudaro vien atvejo skaitinis ID.
//         var imageFolder = Path.Combine(
//             Directory.GetCurrentDirectory(), "wwwroot", "uploads", "cases", id.ToString());

//         try
//         {
//             if (Directory.Exists(imageFolder))
//                 Directory.Delete(imageFolder, recursive: true);
//         }
//         catch (IOException)
//         {
//             TempData["ErrorMessage"] =
//                 "DB įrašas ištrintas, tačiau nuotraukų aplanko pašalinti nepavyko. Patikrinkite: " +
//                 imageFolder;
//             return RedirectToAction(nameof(Index));
//         }
//         catch (UnauthorizedAccessException)
//         {
//             TempData["ErrorMessage"] =
//                 "DB įrašas ištrintas, bet nėra leidimo pašalinti nuotraukų aplanko: " +
//                 imageFolder;
//             return RedirectToAction(nameof(Index));
//         }

//         TempData["SuccessMessage"] = $"Atvejis #{id} ištrintas.";
//         return RedirectToAction(nameof(Index));
//     }

//     private async Task<bool> IsCaseLockedAsync(int id)
//     {
//         return await _context.FinalReports.AnyAsync(r =>
//             r.MedicalCaseId == id &&
//             (r.ApprovedByDoctor || r.SubmittedToESveikata));
//     }

//     private async Task<bool> CanDeleteDraftAsync(MedicalCase medicalCase)
//     {
//         if (medicalCase.Status != CaseStatus.Draft)
//             return false;

//         if (await IsCaseLockedAsync(medicalCase.Id))
//             return false;

//         return !await _context.AIAnalyses.AnyAsync(a => a.MedicalCaseId == medicalCase.Id)
//             && !await _context.MedicalConsultations.AnyAsync(c => c.MedicalCaseId == medicalCase.Id)
//             && !await _context.FinalReports.AnyAsync(r => r.MedicalCaseId == medicalCase.Id);
//     }
// }




// v2

using Microsoft.AspNetCore.Mvc;
using Microsoft.EntityFrameworkCore;
using Microsoft.AspNetCore.Mvc.Rendering;

using RadiologyConsultAI.Domain.Entities;
using RadiologyConsultAI.Domain.Enums;
using RadiologyConsultAI.Web.ViewModels.Cases;

namespace RadiologyConsultAI.Web.Controllers;

public partial class CasesController
{
    // ============================================================
    // IMAGE SETTINGS
    // ============================================================

    // Bendras pacientų parinkčių sąrašas kūrimo ir redagavimo formoms.
    private async Task PopulatePatientOptionsAsync()
    {
        var patients = await _context.Patients.AsNoTracking()
            .OrderBy(p => p.PatientCode)
            .Select(p => new { p.Id, p.PatientCode })
            .ToListAsync();

        ViewBag.PatientOptions = patients
            .Select(p => new SelectListItem
            {
                Value = p.Id.ToString(),
                Text = p.PatientCode
            })
            .ToList();
    }

    private const long MaxXrayFileSize =
        10 * 1024 * 1024;

    private static readonly string[] AllowedXrayExtensions =
    {
        ".png",
        ".jpg",
        ".jpeg"
    };


    // ============================================================
    // EDIT - GET
    // ============================================================

    [HttpGet]
    public async Task<IActionResult> Edit(int id)
    {
        var medicalCase = await _context.MedicalCases
            .AsNoTracking()
            .FirstOrDefaultAsync(c => c.Id == id);

        if (medicalCase == null)
        {
            return NotFound();
        }

        if (await IsCaseLockedAsync(id))
        {
            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Case.EditLocked", "Gydytojo patvirtinto arba į e. sveikatą pateikto atvejo redaguoti negalima.");

            return RedirectToAction(nameof(Index));
        }

        // --------------------------------------------------------
        // CURRENT IMAGE
        // --------------------------------------------------------

        var primaryImage = await _context.MedicalImages
            .AsNoTracking()
            .Where(i =>
                i.MedicalCaseId == id &&
                i.IsPrimaryForAI)
            .FirstOrDefaultAsync();

        // --------------------------------------------------------
        // AI
        // --------------------------------------------------------

        var hasAI = await _context.AIAnalyses
            .AnyAsync(a => a.MedicalCaseId == id);

        // --------------------------------------------------------
        // IMAGE REPLACEMENT PERMISSION
        // --------------------------------------------------------

        var canReplaceImage =
            await CanReplaceImageAsync(id);

        // --------------------------------------------------------
        // VIEW MODEL
        // --------------------------------------------------------

        var model = new EditMedicalCaseViewModel
        {
            Id = medicalCase.Id,

            PatientCode = medicalCase.PatientCode,
            PatientId = medicalCase.PatientId,

            Title =
                medicalCase.Title,

            Description =
                medicalCase.Description,

            StudyType =
                medicalCase.StudyType,

            HasAIAnalysis =
                hasAI,

            CurrentImagePath =
                primaryImage?.FilePath,

            CurrentImageFileName =
                primaryImage?.OriginalFileName,

            CanReplaceImage =
                canReplaceImage,

            ImageReplaceBlockReason =
                canReplaceImage
                    ? null
                    : "Rentgenogramos pakeisti negalima, nes atvejis turi konsultacijų arba galutinį gydytojo aprašą."
        };

        await PopulatePatientOptionsAsync();
        return View(model);
    }


    // ============================================================
    // EDIT - POST
    // ============================================================

    [HttpPost]
    [ValidateAntiForgeryToken]
    public async Task<IActionResult> Edit(
        int id,
        EditMedicalCaseViewModel model)
    {
        // --------------------------------------------------------
        // ID VALIDATION
        // --------------------------------------------------------

        if (id != model.Id)
        {
            return BadRequest();
        }

        // --------------------------------------------------------
        // STUDY TYPE VALIDATION
        // --------------------------------------------------------

        if (!Enum.IsDefined(
            typeof(StudyType),
            model.StudyType))
        {
            ModelState.AddModelError(
                nameof(model.StudyType),
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Validation.StudyType", "Netinkamas tyrimo tipas."));
        }

        // --------------------------------------------------------
        // MEDICAL CASE
        // --------------------------------------------------------

        var medicalCase = await _context.MedicalCases
            .FirstOrDefaultAsync(c => c.Id == id);

        if (medicalCase == null)
        {
            return NotFound();
        }

        // --------------------------------------------------------
        // LOCK CHECK
        // --------------------------------------------------------

        if (await IsCaseLockedAsync(id))
        {
            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Case.ChangesLocked", "Atvejis jau patvirtintas arba pateiktas į e. sveikatą. Pakeitimai neleidžiami.");

            return RedirectToAction(nameof(Index));
        }

        // --------------------------------------------------------
        // CURRENT IMAGE
        // --------------------------------------------------------

        var primaryImage = await _context.MedicalImages
            .FirstOrDefaultAsync(i =>
                i.MedicalCaseId == id &&
                i.IsPrimaryForAI);

        // --------------------------------------------------------
        // AI STATUS
        // --------------------------------------------------------

        var hasAI = await _context.AIAnalyses
            .AnyAsync(a => a.MedicalCaseId == id);

        model.HasAIAnalysis = hasAI;

        // --------------------------------------------------------
        // IMAGE REPLACEMENT PERMISSION
        // --------------------------------------------------------

        var canReplaceImage =
            await CanReplaceImageAsync(id);

        model.CanReplaceImage =
            canReplaceImage;

        model.ImageReplaceBlockReason =
            canReplaceImage
                ? null
                : "Rentgenogramos pakeisti negalima, nes atvejis turi konsultacijų arba galutinį gydytojo aprašą.";

        model.CurrentImagePath =
            primaryImage?.FilePath;

        model.CurrentImageFileName =
            primaryImage?.OriginalFileName;

        // --------------------------------------------------------
        // STUDY TYPE LOCK
        // --------------------------------------------------------

        if (hasAI &&
            medicalCase.StudyType != model.StudyType)
        {
            ModelState.AddModelError(
                nameof(model.StudyType),
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Case.StudyTypeLocked", "Tyrimo tipo negalima keisti po atliktos DI analizės."));
        }

        // --------------------------------------------------------
        // IMAGE VALIDATION
        // --------------------------------------------------------

        var replaceImage =
            model.NewImageFile != null &&
            model.NewImageFile.Length > 0;

        if (replaceImage)
        {
            if (!canReplaceImage)
            {
                ModelState.AddModelError(
                    nameof(model.NewImageFile),
                    global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Case.ImageLocked", "Šio atvejo rentgenogramos pakeisti negalima."));
            }
            else
            {
                await ValidateNewImageAsync(
                    model.NewImageFile!);
            }
        }

        // --------------------------------------------------------
        // MODEL VALIDATION: ryšys tik su registruotu pacientu.
        // --------------------------------------------------------

        var selectedPatient = model.PatientId.HasValue
            ? await _context.Patients.AsNoTracking()
                .FirstOrDefaultAsync(p => p.Id == model.PatientId.Value)
            : null;

        if (selectedPatient == null)
        {
            ModelState.AddModelError(nameof(model.PatientId),
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Validation.Patient", "Pasirinkite egzistuojantį pacientą."));
        }

        if (!ModelState.IsValid)
        {
            await PopulatePatientOptionsAsync();
            return View(model);
        }

        // --------------------------------------------------------
        // NORMALIZE DATA
        // --------------------------------------------------------

        var patientCode = selectedPatient!.PatientCode;

        var title =
            model.Title.Trim();

        var description =
            string.IsNullOrWhiteSpace(model.Description)
                ? null
                : model.Description.Trim();

        // --------------------------------------------------------
        // DETECT CHANGES
        // --------------------------------------------------------

        var changed = new List<string>();

        if (medicalCase.PatientId != selectedPatient.Id ||
            medicalCase.PatientCode != patientCode)
        {
            changed.Add("pacientas");
        }

        if (medicalCase.Title != title)
        {
            changed.Add("pavadinimas");
        }

        if (medicalCase.Description != description)
        {
            changed.Add("aprašymas");
        }

        if (medicalCase.StudyType != model.StudyType)
        {
            changed.Add("tyrimo tipas");
        }

        if (replaceImage)
        {
            changed.Add("rentgenograma");
        }

        // --------------------------------------------------------
        // NO CHANGES
        // --------------------------------------------------------

        if (changed.Count == 0)
        {
            TempData["SuccessMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Case.NoChanges", "Pakeitimų nėra.");

            return RedirectToAction(
                nameof(Details),
                new { id });
        }

        // --------------------------------------------------------
        // UPDATE CASE DATA
        // --------------------------------------------------------

        medicalCase.PatientId = selectedPatient.Id;
        medicalCase.PatientCode = patientCode;

        medicalCase.Title =
            title;

        medicalCase.Description =
            description;

        medicalCase.StudyType =
            model.StudyType;

        // --------------------------------------------------------
        // PREPARE IMAGE FILE
        // --------------------------------------------------------

        string? newPhysicalPath = null;

        string? newStoredFileName = null;

        string? newImageWebPath = null;

        string? newContentType = null;

        if (replaceImage)
        {
            var extension =
                Path.GetExtension(
                    model.NewImageFile!.FileName)
                    .ToLowerInvariant();

            newStoredFileName =
                $"{Guid.NewGuid():N}{extension}";

            var uploadsFolder =
                Path.Combine(
                    Directory.GetCurrentDirectory(),
                    "wwwroot",
                    "uploads",
                    "cases",
                    id.ToString());

            Directory.CreateDirectory(
                uploadsFolder);

            newPhysicalPath =
                Path.Combine(
                    uploadsFolder,
                    newStoredFileName);

            newImageWebPath =
                $"/uploads/cases/{id}/{newStoredFileName}";

            newContentType =
                extension == ".png"
                    ? "image/png"
                    : "image/jpeg";
        }

        // --------------------------------------------------------
        // SAVE FILE AND DATABASE CHANGES
        // --------------------------------------------------------

        try
        {
            // Įrašome naują failą į diską.
            if (replaceImage)
            {
                await using var stream =
                    new FileStream(
                        newPhysicalPath!,
                        FileMode.CreateNew,
                        FileAccess.Write);

                await model.NewImageFile!
                    .CopyToAsync(stream);
            }

            await using var transaction =
                await _context.Database
                    .BeginTransactionAsync();

            try
            {
                // -----------------------------------------------
                // REPLACE PRIMARY IMAGE
                // -----------------------------------------------

                if (replaceImage)
                {
                    // Pakartotinai patikriname leidimą.
                    if (!await CanReplaceImageAsync(id))
                    {
                        throw new InvalidOperationException(
                            "Rentgenogramos keitimas nebeleidžiamas.");
                    }

                    // Visos ankstesnės šio atvejo nuotraukos
                    // nebėra pagrindinės DI analizei.
                    var previousImages =
                        await _context.MedicalImages
                            .Where(i =>
                                i.MedicalCaseId == id &&
                                i.IsPrimaryForAI)
                            .ToListAsync();

                    foreach (var image in previousImages)
                    {
                        image.IsPrimaryForAI = false;
                    }

                    // Sukuriamas visiškai naujas MedicalImage.
                    // Ankstesni MedicalImage ir AIAnalysis
                    // įrašai nėra trinami.
                    var newMedicalImage =
                        new MedicalImage
                        {
                            MedicalCaseId =
                                id,

                            OriginalFileName =
                                Path.GetFileName(
                                    model.NewImageFile!.FileName),

                            StoredFileName =
                                newStoredFileName!,

                            FilePath =
                                newImageWebPath!,

                            ContentType =
                                newContentType!,

                            UploadedAt =
                                DateTime.UtcNow,

                            UploadedByUserId =
                                "demo-doctor",

                            IsPrimaryForAI =
                                true
                        };

                    _context.MedicalImages.Add(
                        newMedicalImage);

                    // -------------------------------------------
                    // IMAGE AUDIT EVENT
                    // -------------------------------------------

                    _context.CaseAuditEvents.Add(
                        new CaseAuditEvent
                        {
                            MedicalCaseId = id,

                            EventType =
                                "MedicalImageReplaced",

                            Source =
                                "Doctor",

                            ActorName =
                                "demo-doctor",

                            Summary =
                                "Tyrimo rentgenograma pakeista.",

                            Details =
                                "Įkelta nauja rentgenograma. " +
                                "Ankstesnis vaizdas ir jo DI analizės " +
                                "išsaugoti istorijoje. " +
                                "Naujai rentgenogramai reikalinga nauja DI analizė.",

                            CreatedAt =
                                DateTime.UtcNow
                        });
                }

                // -----------------------------------------------
                // CASE EDIT AUDIT EVENT
                // -----------------------------------------------

                _context.CaseAuditEvents.Add(
                    new CaseAuditEvent
                    {
                        MedicalCaseId =
                            id,

                        EventType =
                            "CaseEdited",

                        Source =
                            "Doctor",

                        ActorName =
                            "demo-doctor",

                        Summary =
                            "Tyrimo atvejo informacija atnaujinta.",

                        Details =
                            "Pakeisti laukai: " +
                            string.Join(", ", changed) +
                            ".",

                        CreatedAt =
                            DateTime.UtcNow
                    });

                // -----------------------------------------------
                // DATABASE SAVE
                // -----------------------------------------------

                await _context.SaveChangesAsync();

                await transaction.CommitAsync();
            }
            catch
            {
                await transaction.RollbackAsync();
                throw;
            }
        }
        catch (Exception ex) when (
            ex is IOException ||
            ex is UnauthorizedAccessException ||
            ex is DbUpdateException ||
            ex is InvalidOperationException)
        {
            // Jei DB operacija nepavyko, pašaliname
            // tik naujai įkeltą failą.
            // Senos rentgenogramos neliečiame.

            if (!string.IsNullOrWhiteSpace(newPhysicalPath))
            {
                try
                {
                    if (System.IO.File.Exists(newPhysicalPath))
                    {
                        System.IO.File.Delete(newPhysicalPath);
                    }
                }
                catch (IOException)
                {
                    // Failo pašalinimą reikės patikrinti rankiniu būdu.
                }
                catch (UnauthorizedAccessException)
                {
                    // Failo pašalinimą reikės patikrinti rankiniu būdu.
                }
            }

            _context.ChangeTracker.Clear();

            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Case.SaveFailed", "Nepavyko išsaugoti pakeitimų. Ankstesni duomenys palikti nepakeisti.");

            return RedirectToAction(
                nameof(Details),
                new { id });
        }

        // --------------------------------------------------------
        // SUCCESS
        // --------------------------------------------------------

        TempData["SuccessMessage"] =
            replaceImage
                ? global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Case.UpdatedNewImage", "Tyrimo atvejis atnaujintas. Nauja rentgenograma išsaugota. Rekomenduojama atlikti DI analizę iš naujo.")
                : global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Case.Updated", "Tyrimo atvejis sėkmingai atnaujintas.");

        return RedirectToAction(
            nameof(Details),
            new { id });
    }


    // ============================================================
    // VALIDATE NEW IMAGE
    // ============================================================

    private async Task ValidateNewImageAsync(
        IFormFile file)
    {
        // --------------------------------------------------------
        // FILE SIZE
        // --------------------------------------------------------

        if (file.Length <= 0)
        {
            ModelState.AddModelError(
                nameof(EditMedicalCaseViewModel.NewImageFile),
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Validation.EmptyFile", "Pasirinktas failas yra tuščias."));

            return;
        }

        if (file.Length > MaxXrayFileSize)
        {
            ModelState.AddModelError(
                nameof(EditMedicalCaseViewModel.NewImageFile),
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Validation.ImageSize", "Rentgenogramos dydis negali viršyti 10 MB."));

            return;
        }

        // --------------------------------------------------------
        // EXTENSION
        // --------------------------------------------------------

        var extension =
            Path.GetExtension(file.FileName)
                .ToLowerInvariant();

        if (!AllowedXrayExtensions.Contains(extension))
        {
            ModelState.AddModelError(
                nameof(EditMedicalCaseViewModel.NewImageFile),
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Validation.AllowedFormats", "Leidžiami tik PNG, JPG ir JPEG failai."));

            return;
        }

        // --------------------------------------------------------
        // FILE SIGNATURE
        // --------------------------------------------------------

        // Patikriname pagrindinę PNG/JPEG failo signatūrą.
        // Tai papildoma patikra; produkcinėje sistemoje
        // reikėtų atlikti ir pilną vaizdo dekodavimą.

        var signature = new byte[8];

        await using var stream =
            file.OpenReadStream();

        var bytesRead =
            await stream.ReadAsync(
                signature.AsMemory(0, signature.Length));

        bool validSignature;

        if (extension == ".png")
        {
            validSignature =
                bytesRead >= 8 &&
                signature[0] == 0x89 &&
                signature[1] == 0x50 &&
                signature[2] == 0x4E &&
                signature[3] == 0x47 &&
                signature[4] == 0x0D &&
                signature[5] == 0x0A &&
                signature[6] == 0x1A &&
                signature[7] == 0x0A;
        }
        else
        {
            validSignature =
                bytesRead >= 3 &&
                signature[0] == 0xFF &&
                signature[1] == 0xD8 &&
                signature[2] == 0xFF;
        }

        if (!validSignature)
        {
            ModelState.AddModelError(
                nameof(EditMedicalCaseViewModel.NewImageFile),
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Validation.ImageContent", "Failo turinys neatitinka pasirinkto vaizdo formato."));
        }
    }


    // ============================================================
    // DELETE - POST ONLY
    // ============================================================

    [HttpPost]
    [ValidateAntiForgeryToken]
    public async Task<IActionResult> Delete(int id)
    {
        var medicalCase = await _context.MedicalCases
            .FirstOrDefaultAsync(c => c.Id == id);

        if (medicalCase == null)
        {
            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Case.NotFoundOrDeleted", "Atvejis nerastas arba jau ištrintas.");

            return RedirectToAction(nameof(Index));
        }

        if (!await CanDeleteDraftAsync(medicalCase))
        {
            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Case.DeleteDraftOnly", "Šalinti galima tik juodraštį be DI analizių, konsultacijų ir galutinio aprašo.");

            return RedirectToAction(nameof(Index));
        }

        // --------------------------------------------------------
        // DATABASE DELETE
        // --------------------------------------------------------

        await using var transaction =
            await _context.Database
                .BeginTransactionAsync();

        try
        {
            var opinions =
                await _context.DoctorOpinions
                    .Where(o => o.MedicalCaseId == id)
                    .ToListAsync();

            var images =
                await _context.MedicalImages
                    .Where(i => i.MedicalCaseId == id)
                    .ToListAsync();

            var events =
                await _context.CaseAuditEvents
                    .Where(e => e.MedicalCaseId == id)
                    .ToListAsync();

            if (!await CanDeleteDraftAsync(medicalCase))
            {
                await transaction.RollbackAsync();

                TempData["ErrorMessage"] =
                    global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Case.DeleteCancelled", "Atvejo būsena pasikeitė. Ištrynimas atšauktas.");

                return RedirectToAction(nameof(Index));
            }

            _context.DoctorOpinions.RemoveRange(opinions);

            _context.CaseAuditEvents.RemoveRange(events);

            _context.MedicalImages.RemoveRange(images);

            _context.MedicalCases.Remove(medicalCase);

            await _context.SaveChangesAsync();

            await transaction.CommitAsync();
        }
        catch (DbUpdateException)
        {
            await transaction.RollbackAsync();

            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Case.DeleteFailed", "Nepavyko ištrinti atvejo. Galbūt egzistuoja susijusių įrašų.");

            return RedirectToAction(nameof(Index));
        }

        // --------------------------------------------------------
        // DELETE IMAGE FOLDER
        // --------------------------------------------------------

        var imageFolder =
            Path.Combine(
                Directory.GetCurrentDirectory(),
                "wwwroot",
                "uploads",
                "cases",
                id.ToString());

        try
        {
            if (Directory.Exists(imageFolder))
            {
                Directory.Delete(
                    imageFolder,
                    recursive: true);
            }
        }
        catch (IOException)
        {
            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Case.ImageFolderDeleteFailed", "Duomenų bazės įrašas ištrintas, tačiau nepavyko pašalinti nuotraukų aplanko.");

            return RedirectToAction(nameof(Index));
        }
        catch (UnauthorizedAccessException)
        {
            TempData["ErrorMessage"] =
                global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Case.ImageFolderPermission", "Duomenų bazės įrašas ištrintas, bet nėra leidimo pašalinti nuotraukų aplanko.");

            return RedirectToAction(nameof(Index));
        }

        TempData["SuccessMessage"] =
            string.Format(System.Globalization.CultureInfo.CurrentCulture, global::RadiologyConsultAI.Web.Services.ClinicalDisplayText.Get("Controller.Case.Deleted", "Atvejis #{0} sėkmingai ištrintas."), id);

        return RedirectToAction(nameof(Index));
    }


    // ============================================================
    // CASE LOCK
    // ============================================================

    private async Task<bool> IsCaseLockedAsync(int id)
    {
        return await _context.FinalReports
            .AnyAsync(r =>
                r.MedicalCaseId == id &&
                (
                    r.ApprovedByDoctor ||
                    r.SubmittedToESveikata
                ));
    }


    // ============================================================
    // IMAGE REPLACEMENT PERMISSION
    // ============================================================

    private async Task<bool> CanReplaceImageAsync(int id)
    {
        // Patvirtinto arba pateikto atvejo keisti negalima.
        if (await IsCaseLockedAsync(id))
        {
            return false;
        }

        // Jei jau yra konsultacijų, rentgenogramos
        // neleidžiame pakeisti.
        var hasConsultations =
            await _context.MedicalConsultations
                .AnyAsync(c =>
                    c.MedicalCaseId == id);

        if (hasConsultations)
        {
            return false;
        }

        // Jei yra bet koks galutinis aprašas,
        // rentgenogramos pakeitimas neleidžiamas.
        var hasFinalReport =
            await _context.FinalReports
                .AnyAsync(r =>
                    r.MedicalCaseId == id);

        return !hasFinalReport;
    }


    // ============================================================
    // DRAFT DELETE PERMISSION
    // ============================================================

    private async Task<bool> CanDeleteDraftAsync(
        MedicalCase medicalCase)
    {
        if (medicalCase.Status != CaseStatus.Draft)
        {
            return false;
        }

        if (await IsCaseLockedAsync(medicalCase.Id))
        {
            return false;
        }

        var hasAI =
            await _context.AIAnalyses
                .AnyAsync(a =>
                    a.MedicalCaseId == medicalCase.Id);

        var hasConsultations =
            await _context.MedicalConsultations
                .AnyAsync(c =>
                    c.MedicalCaseId == medicalCase.Id);

        var hasFinalReport =
            await _context.FinalReports
                .AnyAsync(r =>
                    r.MedicalCaseId == medicalCase.Id);

        return
            !hasAI &&
            !hasConsultations &&
            !hasFinalReport;
    }
}