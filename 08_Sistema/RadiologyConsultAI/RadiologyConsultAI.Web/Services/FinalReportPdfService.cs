using QuestPDF.Fluent;
using QuestPDF.Helpers;
using QuestPDF.Infrastructure;
using System.Globalization;

namespace RadiologyConsultAI.Web.Services;

public class FinalReportPdfService
{
    private const string Navy = "#142F40";
    private const string Teal = "#087C80";
    private const string Mint = "#65D5C6";
    private const string Ink = "#203B4A";
    private const string Muted = "#647986";
    private const string Surface = "#F3F7F9";
    private const string Border = "#DCE6EB";
    private const string Green = "#07866D";
    private const string Red = "#C24150";
    private const string Amber = "#B77916";
    private const string Dark = "#101820";

    private static readonly CultureInfo LT =
        CultureInfo.GetCultureInfo("lt-LT");

    public byte[] Generate(FinalReportPdfData data)
    {
        return Document.Create(document =>
        {
            document.Page(page =>
            {
                ConfigurePage(page);

                page.Header().Element(c =>
                    Header(c, data, false));

                page.Content()
                    .PaddingTop(7)
                    .Element(c => ClinicalPage(c, data));

                page.Footer().Element(c =>
                    Footer(c, data));
            });

            if (data.HasAIAnalysis)
            {
                document.Page(page =>
                {
                    ConfigurePage(page);

                    page.Header().Element(c =>
                        Header(c, data, true));

                    page.Content()
                        .PaddingTop(7)
                        .Element(c => VisualPage(c, data));

                    page.Footer().Element(c =>
                        Footer(c, data));
                });
            }
        }).GeneratePdf();
    }

    private static void ConfigurePage(PageDescriptor page)
    {
        page.Size(PageSizes.A4);
        page.MarginHorizontal(27);
        page.MarginVertical(20);

        page.DefaultTextStyle(x =>
            x.FontSize(9).FontColor(Ink));
    }

    // ========================================================
    // PREMIUM HEADER
    // ========================================================

    private static void Header(
        IContainer container,
        FinalReportPdfData data,
        bool visual)
    {
        container.Column(column =>
        {
            column.Item()
                .Background(Navy)
                .PaddingHorizontal(15)
                .PaddingVertical(9)
                .Column(header =>
                {
                    header.Spacing(3);

                    header.Item().Row(row =>
                    {
                        row.RelativeItem().Text(text =>
                        {
                            text.Span("Radiology")
                                .FontSize(20)
                                .Bold()
                                .FontColor("#FFFFFF");

                            text.Span("ConsultAI")
                                .FontSize(20)
                                .Bold()
                                .FontColor(Mint);
                        });

                        row.ConstantItem(120)
                            .AlignMiddle()
                            .AlignRight()
                            .Text(visual
                                ? "VIZUALINĖ DI ANALIZĖ"
                                : "KLINIKINĖ ATASKAITA")
                            .FontSize(8)
                            .Bold()
                            .FontColor(Mint);
                    });

                    header.Item()
                        .Text(visual
                            ? "Vizualinė diagnostikos analizė"
                            : "Galutinė radiologinio tyrimo ataskaita")
                        .FontSize(13)
                        .SemiBold()
                        .FontColor("#FFFFFF");

                    header.Item()
                        .Text(
                            $"{Safe(data.PatientCode)}  |  " +
                            $"Tyrimas #{data.MedicalCaseId}  |  " +
                            $"{StudyName(data.StudyType)}  |  " +
                            $"{data.CaseCreatedAt:yyyy-MM-dd}")
                        .FontSize(8)
                        .FontColor("#C0D4DF");
                });

            column.Item()
                .Height(3)
                .Background(Teal);
        });
    }

    // ========================================================
    // CLINICAL REPORT
    // ========================================================

    private static void ClinicalPage(
        IContainer container,
        FinalReportPdfData data)
    {
        container.Column(column =>
        {
            column.Spacing(6);

            column.Item().Row(row =>
            {
                row.Spacing(7);

                row.RelativeItem().Element(c =>
                    SmallCard(c, "TYRIMO PAVADINIMAS",
                        Safe(data.CaseTitle)));

                row.RelativeItem().Element(c =>
                    SmallCard(c, "GYDYTOJAS",
                        Safe(data.AuthorName)));

                row.RelativeItem().Element(c =>
                    SmallCard(c, "DOKUMENTO BŪSENA",
                        DocumentStatus(data)));
            });

            column.Item().Element(c =>
                Heading(c, "01", "Galutinė gydytojo išvada"));

            column.Item()
                .Background(Surface)
                .BorderLeft(3)
                .BorderColor(Teal)
                .Padding(7)
                .Column(doctor =>
                {
                    doctor.Spacing(3);

                    doctor.Item().Row(row =>
                    {
                        row.RelativeItem()
                            .Text(DoctorDecision(
                                data.DoctorFractureDetected))
                            .FontSize(13)
                            .Bold();

                        row.RelativeItem()
                            .AlignRight()
                            .Text(data.DoctorFractureDetected == true
                                ? Zone(data.DoctorDetectedZone)
                                : data.DoctorFractureDetected == false
                                    ? "Zona netaikoma"
                                    : "Zona neįvertinta")
                            .FontSize(10)
                            .SemiBold()
                            .FontColor(Teal);
                    });

                    doctor.Item()
                        .Text(Safe(data.ReportText))
                        .FontSize(9.5f);
                });

            if (data.HasAIAnalysis)
            {
                column.Item().Element(c =>
                    Heading(c, "02", "Integruotas DI vertinimas"));

                column.Item().Element(c =>
                    AIOverview(c, data));

                column.Item().Element(c =>
                    Comparison(c, data));
            }
            else
            {
                column.Item()
                    .Background(Surface)
                    .Padding(7)
                    .Text("DI analizė neatlikta arba neprieinama.")
                    .FontColor(Muted);
            }

            column.Item().Element(c =>
                Heading(c, "03", "Dokumento eiga"));

            column.Item().Element(c =>
                Timeline(c, data));

            column.Item()
                .Text(
                    $"Paskutinis atnaujinimas: " +
                    $"{Date(data.ReportUpdatedAt)}  |  " +
                    $"Sugeneruota: {Date(DateTime.UtcNow)}")
                .FontSize(7.5f)
                .FontColor(Muted);

            if (data.SubmittedToESveikata)
            {
                column.Item()
                    .Background("#EAF4F3")
                    .Padding(7)
                    .Text(
                        $"E. sveikatos demonstracinis pateikimas: " +
                        $"{Safe(data.ESveikataReferenceNumber)}. " +
                        "Tai integracijos imitacija.")
                    .FontSize(8);
            }

            column.Item().Element(c =>
                Heading(c, "04", "Specialistų konsultacijos"));

            if (data.Consultations == null ||
                data.Consultations.Count == 0)
            {
                column.Item()
                    .Text("Papildomų specialistų konsultacijų nėra.")
                    .FontSize(8)
                    .FontColor(Muted);
            }
            else
            {
                foreach (var consultation in data.Consultations)
                {
                    column.Item()
                        .Background(Surface)
                        .Padding(9)
                        .Column(card =>
                        {
                            card.Spacing(4);

                            card.Item()
                                .Text(
                                    $"{Safe(consultation.ConsultantName)}" +
                                    $" | {Safe(consultation.ConsultantSpecialty)}")
                                .Bold();

                            card.Item()
                                .Text(
                                    $"Užklausa: " +
                                    $"{Date(consultation.RequestedAt)}")
                                .FontSize(8);

                            card.Item()
                                .Text(
                                    $"Klausimas: " +
                                    $"{Safe(consultation.Question)}");

                            card.Item()
                                .Text(
                                    $"Atsakymas: " +
                                    $"{Safe(consultation.Response)}");

                            card.Item()
                                .Text(
                                    $"Rekomendacija: " +
                                    $"{Safe(consultation.Recommendation)}");

                            card.Item()
                                .Text(
                                    $"Atsakyta: " +
                                    $"{Date(consultation.RespondedAt)}")
                                .FontSize(8)
                                .FontColor(Muted);
                        });
                }
            }

            column.Item()
                .Background("#FFF6E5")
                .BorderLeft(3)
                .BorderColor(Amber)
                .Padding(8)
                .Text(
                    "DI rezultatai yra pagalbinė informacija. " +
                    "Neigiamas DI rezultatas neatmeta lūžio. " +
                    "Galutinį klinikinį sprendimą priima gydytojas. " +
                    $"Klinikinė validacija: " +
                    $"{ValidationStatus(data)}.")
                .FontSize(8);
        });
    }

    // ========================================================
    // AI DASHBOARD
    // ========================================================

    private static void AIOverview(
        IContainer container,
        FinalReportPdfData data)
    {
        bool v6 = IsIntegratedFusion(data);
        bool isV7 = IsV7(data);

        string decisionColor =
            data.AIFractureDetected == true ? Green :
            data.AIFractureDetected == false ? Red : Muted;

        container
            .Border(0.7f)
            .BorderColor(Border)
            .Column(column =>
            {
                column.Item()
                    .Background(Navy)
                    .Padding(8)
                    .Column(hero =>
                    {
                        hero.Spacing(3);

                        hero.Item().Row(row =>
                        {
                            row.RelativeItem()
                                .Text("INTEGRUOTAS DI SPRENDIMAS")
                                .FontSize(8)
                                .FontColor(Mint)
                                .Bold();

                            row.RelativeItem()
                                .AlignRight()
                                .Text(Safe(data.AIModelVersion))
                                .FontSize(8)
                                .FontColor("#FFFFFF");
                        });

                        hero.Item()
                            .Text(AIDecision(
                                data.AIFractureDetected))
                            .FontSize(16)
                            .Bold()
                            .FontColor("#FFFFFF");

                        hero.Item()
                            .Text(data.AIFractureDetected == true
                                ? $"Preliminari zona: {Zone(data.AIDetectedZone)}"
                                : data.AIFractureDetected == false
                                    ? "Anatominė zona netaikoma"
                                    : "Anatominė zona neįvertinta")
                            .FontSize(9)
                            .FontColor("#C0D4DF");

                        hero.Item()
                            .Height(3)
                            .Background(decisionColor);
                    });

                column.Item()
                    .Padding(6)
                    .Column(body =>
                    {
                        body.Spacing(5);

                        body.Item().Row(row =>
                        {
                            row.Spacing(7);

                            row.RelativeItem().Element(c =>
                                Metric(
                                    c,
                                    isV7 ? "K5 DIAGNOSTINIS ĮVERTIS" : v6 ? "KLASIFIKAVIMAS"
                                       : "DENSENET161",
                                    data.AIFractureProbability,
                                    Teal,
                                    isV7));

                            row.RelativeItem().Element(c =>
                                Metric(
                                    c,
                                    v6 ? "DETEKCIJA"
                                       : "FASTER R-CNN",
                                    data.AIDetectionConfidence,
                                    "#527FA6"));

                            row.RelativeItem().Element(c =>
                                Metric(
                                    c,
                                    v6 ? "ZONOS ĮVERTIS"
                                       : "FUSION ĮVERTIS",
                                    data.AIFractureDetected == true
                                        ? v6
                                            ? data.AIZoneConfidence
                                                ?? data.AIFusionScore
                                            : data.AIFusionScore
                                        : null,
                                    Green));
                        });

                        if (isV7)
                        {
                            body.Item()
                                .Text("K5 įvertis nėra kalibruota klinikinė lūžio tikimybė. Tyrimo prototipas.")
                                .FontSize(8)
                                .FontColor(Muted);
                        }

                        if (v6)
                        {
                            body.Item().Element(c =>
                                ThresholdScale(
                                    c,
                                    data.AIFractureProbability,
                                    data.AIClassificationThreshold, isV7));

                            body.Item().Row(row =>
                            {
                                row.Spacing(7);

                                row.RelativeItem().Element(c =>
                                    SmallCard(
                                        c,
                                        "MODELIŲ NESUTARIMAS",
                                        Percent(data.AIModelDisagreementScore),
                                        data.AIModelDisagreementScore > 0
                                            ? Amber : Teal));

                                row.RelativeItem().Element(c =>
                                    SmallCard(
                                        c,
                                        "LOKALIZACIJA",
                                        Availability(
                                            data.AILocalizationAvailable)));

                                row.RelativeItem().Element(c =>
                                    SmallCard(
                                        c,
                                        "ANALIZĖS TRUKMĖ",
                                        Duration(data.AITotalInferenceMs)));
                            });

                            if (data.AIModelDisagreementScore > 0)
                            {
                                body.Item()
                                    .Background("#FFF6E5")
                                    .Padding(6)
                                    .Text(
                                        "Klasifikatorių sprendimai nesutampa. " +
                                        "Reikalingas atidus gydytojo vertinimas.")
                                    .FontSize(8)
                                    .FontColor(Amber);
                            }
                        }
                        else
                        {
                            body.Item()
                                .Text(
                                    $"Klasifikatorius: " +
                                    $"{AIDecision(data.AIClassificationFractureDetected)}" +
                                    $" | Detektorius: " +
                                    $"{AIDecision(data.AIDetectorFractureDetected)}")
                                .FontSize(8);

                            if (data.AIClassificationFractureDetected.HasValue &&
                                data.AIDetectorFractureDetected.HasValue &&
                                data.AIClassificationFractureDetected !=
                                    data.AIDetectorFractureDetected)
                            {
                                body.Item()
                                    .Text("Ankstesnės versijos modelių sprendimai nesutampa.")
                                    .FontColor(Amber)
                                    .FontSize(8);
                            }
                        }
                    });
            });
    }

    // ========================================================
    // VISUAL METRICS
    // ========================================================

    private static void Metric(
        IContainer container,
        string label,
        double? value,
        string color,
        bool diagnosticScore = false)
    {
        container
            .Background(Surface)
            .Padding(6)
            .Column(column =>
            {
                column.Spacing(3);

                column.Item()
                    .Text(label)
                    .FontSize(7)
                    .Bold()
                    .FontColor(Muted);

                column.Item()
                    .Text(diagnosticScore ? value?.ToString("F6") ?? "—" : Percent(value))
                    .FontSize(21)
                    .Bold()
                    .FontColor(Ink);

                column.Item().Element(c =>
                    ProgressBar(c, value, color));
            });
    }

    private static void ProgressBar(
        IContainer container,
        double? value,
        string color)
    {
        float fraction = (float)Math.Clamp(
            value ?? 0, 0, 1);

        container
            .Height(5)
            .Background("#DCE6EB")
            .Row(row =>
            {
                if (fraction > 0)
                    row.RelativeItem(fraction)
                        .Background(color);

                if (fraction < 1)
                    row.RelativeItem(1 - fraction);
            });
    }

    private static void ThresholdScale(
        IContainer container,
        double? probability,
        double? threshold,
        bool diagnosticScore = false)
    {
        container.Column(column =>
        {
            column.Spacing(4);

            column.Item().Row(row =>
            {
                row.RelativeItem()
                    .Text(diagnosticScore ? "K5 DIAGNOSTINĖ SKALĖ" : "KLASIFIKAVIMO SKALĖ")
                    .FontSize(7)
                    .Bold()
                    .FontColor(Muted);

                row.RelativeItem()
                    .AlignRight()
                    .Text($"Sprendimo slenkstis: {(diagnosticScore ? threshold?.ToString("F2") ?? "—" : Percent(threshold))}")
                    .FontSize(8)
                    .SemiBold();
            });

            column.Item()
                .Height(9)
                .Row(row =>
                {
                    for (int i = 0; i < 50; i++)
                    {
                        double position = (i + 0.5) / 50.0;

                        bool marker = threshold.HasValue &&
                            i == Math.Clamp(
                                (int)(threshold.Value * 50),
                                0, 49);

                        string color = marker
                            ? Amber
                            : probability.HasValue &&
                              position <= probability.Value
                                ? Teal
                                : "#DFE8ED";

                        row.RelativeItem()
                            .Background(color);
                    }
                });

            column.Item().Row(row =>
            {
                row.RelativeItem()
                    .Text(diagnosticScore ? "0" : "0 %")
                    .FontSize(7)
                    .FontColor(Muted);

                row.RelativeItem()
                    .AlignCenter()
                    .Text($"DI įvertis: {(diagnosticScore ? probability?.ToString("F6") ?? "—" : Percent(probability))}")
                    .FontSize(8)
                    .Bold();

                row.RelativeItem()
                    .AlignRight()
                    .Text(diagnosticScore ? "1" : "100 %")
                    .FontSize(7)
                    .FontColor(Muted);
            });
        });
    }

    // ========================================================
    // DOCTOR / AI COMPARISON
    // ========================================================

    private static void Comparison(
        IContainer container,
        FinalReportPdfData data)
    {
        if (!data.DoctorFractureDetected.HasValue ||
            !data.AIFractureDetected.HasValue)
        {
            container.Background(Surface)
                .Padding(7)
                .Text("DI ir gydytojo sprendimų palyginimas negalimas.")
                .FontSize(8)
                .FontColor(Muted);

            return;
        }

        bool match = data.DoctorFractureDetected ==
                     data.AIFractureDetected;

        string message = match
            ? "DI ir gydytojo sprendimai dėl lūžio sutampa."
            : "DI ir gydytojo sprendimai dėl lūžio nesutampa.";

        if (match && data.DoctorFractureDetected == true)
        {
            string doctorZone = Zone(data.DoctorDetectedZone);
            string aiZone = Zone(data.AIDetectedZone);

            if (doctorZone == "Nenustatyta" ||
                aiZone == "Nenustatyta")
            {
                message += " Zonos palyginimas negalimas.";
            }
            else
            {
                message += doctorZone == aiZone
                    ? " Anatominės zonos sutampa."
                    : " Anatominės zonos skiriasi.";
            }
        }

        container
            .Background(match ? "#E9F5F1" : "#FFF6E5")
            .BorderLeft(3)
            .BorderColor(match ? Green : Amber)
            .Padding(8)
            .Text(message)
            .FontSize(8)
            .SemiBold();
    }

    // ========================================================
    // DOCUMENT TIMELINE
    // ========================================================

    private static void Timeline(
        IContainer container,
        FinalReportPdfData data)
    {
        container
            .Background(Surface)
            .Padding(6)
            .Row(row =>
            {
                row.Spacing(4);

                row.RelativeItem().Element(c =>
                    TimelineStep(
                        c, "01", "Parengta",
                        data.ReportCreatedAt,
                        data.ReportCreatedAt.HasValue));

                row.RelativeItem().Element(c =>
                    TimelineStep(
                        c, "02", "Peržiūrėta",
                        data.ReviewedByDoctorAt,
                        data.ReviewedByDoctor));

                row.RelativeItem().Element(c =>
                    TimelineStep(
                        c, "03", "Patvirtinta",
                        data.ApprovedByDoctorAt,
                        data.ApprovedByDoctor));

                row.RelativeItem().Element(c =>
                    TimelineStep(
                        c, "04", "E. sveikata (demo)",
                        data.SubmittedToESveikataAt,
                        data.SubmittedToESveikata));
            });
    }

    private static void TimelineStep(
        IContainer container,
        string number,
        string label,
        DateTime? date,
        bool completed)
    {
        string color = completed ? Teal : "#A5B5BF";

        container.Column(column =>
        {
            column.Spacing(2);

            column.Item()
                .Height(3)
                .Background(color);

            column.Item()
                .Text(number)
                .FontSize(11)
                .Bold()
                .FontColor(color);

            column.Item()
                .Text(label)
                .FontSize(8)
                .SemiBold();

            column.Item()
                .Text(completed
                    ? Date(date)
                    : "Laukiama")
                .FontSize(7)
                .FontColor(Muted);
        });
    }

    // ========================================================
    // VISUAL DIAGNOSTICS PAGE
    // ========================================================

    private static void VisualPage(
        IContainer container,
        FinalReportPdfData data)
    {
        container.Column(column =>
        {
            column.Spacing(5);

            column.Item().Row(row =>
            {
                row.RelativeItem()
                    .Text("DI diagnostikos vaizdai")
                    .FontSize(15)
                    .Bold();

                row.RelativeItem()
                    .AlignRight()
                    .AlignMiddle()
                    .Text($"ANALIZĖ #{data.AIAnalysisId}")
                    .FontSize(8)
                    .Bold()
                    .FontColor(Teal);
            });

            column.Item()
                .Text(
                    $"{Safe(data.AIModelVersion)}  |  " +
                    $"{Date(data.AICompletedAt)}  |  " +
                    $"{Duration(data.AITotalInferenceMs)}")
                .FontSize(8)
                .FontColor(Muted);

            column.Item().ShowEntire().Row(row =>
            {
                row.Spacing(8);

                row.RelativeItem().Element(c =>
                    ImageCard(
                        c, "01", "Originali rentgenograma",
                        data.OriginalImageBytes,
                        "Pradinis tyrimo vaizdas",
                        175));

                row.RelativeItem().Element(c =>
                    ImageCard(
                        c, "02", "Integruotas DI rezultatas",
                        data.CombinedImageBytes,
                        AIDecision(data.AIFractureDetected),
                        175));
            });

            column.Item().ShowEntire().Row(row =>
            {
                row.Spacing(7);

                row.RelativeItem().Element(c =>
                    ImageCard(
                        c, "03", "Grad-CAM",
                        data.GradCamImageBytes,
                        "Modeliui reikšmingos sritys",
                        110));

                row.RelativeItem().Element(c =>
                    ImageCard(
                        c, "04", "Lūžio lokalizacija",
                        data.BoundingBoxImageBytes,
                        "Kandidatinė lūžio sritis",
                        110));

                row.RelativeItem().Element(c =>
                    ImageCard(
                        c, "05", "Anatomijos zonos",
                        data.AnatomyImageBytes,
                        "Anatomijos segmentavimas",
                        110));
            });

            if (IsIntegratedFusion(data))
            {
                column.Item().Element(c =>
                    VisualLegend(c));

                column.Item().Element(c =>
                    Heading(c, "06", IsV7(data) ? "Full Fusion V7 architektūra" : "Full Fusion V6 architektūra"));

                column.Item().ShowEntire().Element(c =>
                    Architecture(c, data));

                column.Item().Row(row =>
                {
                    row.Spacing(7);

                    row.RelativeItem().Element(c =>
                        SmallCard(
                            c,
                            "ANATOMIJA",
                            Availability(data.AIAnatomyAvailable)));

                    row.RelativeItem().Element(c =>
                        SmallCard(
                            c,
                            "GRAD-CAM",
                            Availability(data.AIGradCamAvailable)));

                    row.RelativeItem().Element(c =>
                        SmallCard(
                            c,
                            "DETEKCIJOS KANDIDATAI",
                            data.AIDetectorCandidateCount?.ToString()
                                ?? "Nėra duomenų"));
                });
            }

            column.Item()
                .Background(Surface)
                .Padding(5)
                .Text(
                    "Grad-CAM rodo modeliui reikšmingas sritis, " +
                    "bet nepatvirtina lūžio. Detekcijos rėmelis " +
                    "žymi kandidatinę sritį. Anatomijos spalvos " +
                    "skirtos anatominėms zonoms vizualiai atskirti. " +
                    "Vaizdai pateikiami kaip pagalbinė informacija.")
                .FontSize(8);
        });
    }

    // ========================================================
    // IMAGE CARDS
    // ========================================================

    private static void ImageCard(
        IContainer container,
        string number,
        string title,
        byte[]? image,
        string caption,
        float height)
    {
        container
            .Border(0.7f)
            .BorderColor(Border)
            .Column(column =>
            {
                column.Item()
                    .Background(Navy)
                    .Padding(5)
                    .Row(row =>
                    {
                        row.ConstantItem(23)
                            .Text(number)
                            .FontSize(10)
                            .Bold()
                            .FontColor(Mint);

                        row.RelativeItem()
                            .AlignMiddle()
                            .Text(title)
                            .FontSize(8.5f)
                            .SemiBold()
                            .FontColor("#FFFFFF");
                    });

                column.Item()
                    .Height(height)
                    .Background(Dark)
                    .Padding(4)
                    .Element(canvas =>
                    {
                        if (image != null && image.Length > 0)
                        {
                            canvas.AlignCenter()
                                .AlignMiddle()
                                .Image(image)
                                .FitArea();
                        }
                        else
                        {
                            canvas.AlignCenter()
                                .AlignMiddle()
                                .Text("Vaizdas neprieinamas")
                                .FontSize(8)
                                .FontColor("#CBD5E1");
                        }
                    });

                column.Item()
                    .Background(Surface)
                    .Padding(4)
                    .Text(caption)
                    .FontSize(7.5f)
                    .FontColor(Muted);
            });
    }

    // ========================================================
    // VISUAL LEGENDS
    // ========================================================

    private static void VisualLegend(IContainer container)
    {
        container
            .Background(Surface)
            .Padding(5)
            .Column(column =>
            {
                column.Spacing(3);

                column.Item().Row(row =>
                {
                    row.RelativeItem()
                        .Text("ANATOMINIŲ ZONŲ LEGENDA")
                        .FontSize(7.5f)
                        .Bold();

                    row.RelativeItem()
                        .AlignRight()
                        .Text("Grad-CAM aktyvacija")
                        .FontSize(7.5f)
                        .Bold();
                });

                column.Item().Row(row =>
                {
                    row.Spacing(5);

                    row.RelativeItem().Element(c =>
                        Legend(c, "#4BB9F5", "Proksimalinė"));

                    row.RelativeItem().Element(c =>
                        Legend(c, "#F5D25F", "Diafizė"));

                    row.RelativeItem().Element(c =>
                        Legend(c, "#4BD2A5", "Distalinė"));

                    row.RelativeItem().Column(cam =>
                    {
                        cam.Item()
                            .Height(7)
                            .Row(scale =>
                            {
                                scale.RelativeItem()
                                    .Background("#FFC34B");

                                scale.RelativeItem()
                                    .Background("#FF9123");

                                scale.RelativeItem()
                                    .Background("#FF4B23");

                                scale.RelativeItem()
                                    .Background("#EB192D");
                            });

                        cam.Item().Row(labels =>
                        {
                            labels.RelativeItem()
                                .Text("Silpnesnė")
                                .FontSize(6.5f);

                            labels.RelativeItem()
                                .AlignRight()
                                .Text("Stipresnė")
                                .FontSize(6.5f);
                        });
                    });
                });
            });
    }

    private static void Legend(
        IContainer container,
        string color,
        string text)
    {
        container.Row(row =>
        {
            row.Spacing(4);

            row.ConstantItem(9)
                .AlignMiddle()
                .Height(9)
                .Background(color);

            row.RelativeItem()
                .AlignMiddle()
                .Text(text)
                .FontSize(7.5f);
        });
    }

    // ========================================================
    // FUSION V6 ARCHITECTURE
    // ========================================================

    private static void Architecture(IContainer container, FinalReportPdfData data)
    {
        container.Column(column =>
        {
            column.Spacing(1);

            column.Item().Row(row =>
            {
                row.Spacing(6);

                row.RelativeItem().Element(c =>
                    ArchitectureNode(
                        c, IsV7(data) ? "02" : "08", "Klasifikatoriai",
                        IsV7(data) ? "MIX_G" : "MIX_B"));

                row.RelativeItem().Element(c =>
                    ArchitectureNode(
                        c, "04", "Detektoriai",
                        "HYBRID"));

                row.RelativeItem().Element(c =>
                    ArchitectureNode(
                        c, "03", "Segmentavimas",
                        "MIX_E"));

                row.RelativeItem().Element(c =>
                    ArchitectureNode(
                        c, "01", "Grad-CAM",
                        "CAM_A"));
            });

            column.Item()
                .Height(6)
                .Row(row =>
                {
                    for (int i = 0; i < 4; i++)
                    {
                        row.RelativeItem()
                            .AlignCenter()
                            .Width(1)
                            .Background(Teal);
                    }
                });

            column.Item()
                .PaddingHorizontal(65)
                .Height(1)
                .Background(Teal);

            column.Item()
                .AlignCenter()
                .Width(1)
                .Height(4)
                .Background(Teal);

            column.Item()
                .Background(Navy)
                .Padding(5)
                .Column(fusion =>
                {
                    fusion.Item()
                        .AlignCenter()
                        .Text(IsV7(data) ? "FULL FUSION V7.0 / K5" : "FULL FUSION V6.0")
                        .FontSize(12)
                        .Bold()
                        .FontColor(Mint);

                    fusion.Item()
                        .AlignCenter()
                        .Text(
                            IsV7(data)
                                ? "K5 (84 požymiai) | Lokalizacija | Z08"
                                : "Klasifikavimas | Lokalizacija | Anatominė zona")
                        .FontSize(7.5f)
                        .FontColor("#FFFFFF");
                });
        });
    }

    private static void ArchitectureNode(
        IContainer container,
        string number,
        string title,
        string method)
    {
        container
            .Background(Surface)
            .BorderTop(2)
            .BorderColor(Teal)
            .Padding(4)
            .Column(column =>
            {
                column.Spacing(1);

                column.Item()
                    .AlignCenter()
                    .Text(number)
                    .FontSize(15)
                    .Bold()
                    .FontColor(Teal);

                column.Item()
                    .AlignCenter()
                    .Text(title)
                    .FontSize(8)
                    .SemiBold();

                column.Item()
                    .AlignCenter()
                    .Text(method)
                    .FontSize(7)
                    .FontColor(Muted);
            });
    }

    // ========================================================
    // SHARED DESIGN COMPONENTS
    // ========================================================

    private static void Heading(
        IContainer container,
        string number,
        string title)
    {
        container.Row(row =>
        {
            row.Spacing(7);

            row.ConstantItem(24)
                .Background(Teal)
                .Padding(3)
                .AlignCenter()
                .Text(number)
                .FontSize(8)
                .Bold()
                .FontColor("#FFFFFF");

            row.RelativeItem()
                .AlignMiddle()
                .Text(title)
                .FontSize(11)
                .Bold()
                .FontColor(Navy);
        });
    }

    private static void SmallCard(
        IContainer container,
        string label,
        string value,
        string color = Ink)
    {
        container
            .Background(Surface)
            .Padding(5)
            .Column(column =>
            {
                column.Spacing(2);

                column.Item()
                    .Text(label)
                    .FontSize(7)
                    .Bold()
                    .FontColor(Muted);

                column.Item()
                    .Text(value)
                    .FontSize(9)
                    .SemiBold()
                    .FontColor(color);
            });
    }

    private static void Footer(
        IContainer container,
        FinalReportPdfData data)
    {
        container
            .BorderTop(0.7f)
            .BorderColor(Border)
            .PaddingTop(4)
            .Column(column =>
            {
                column.Spacing(1);

                column.Item().Row(row =>
                {
                    row.RelativeItem()
                        .Text(
                            $"RadiologyConsultAI | " +
                            $"{Safe(data.PatientCode)} | " +
                            $"#{data.MedicalCaseId}")
                        .FontSize(7)
                        .FontColor(Muted);

                    row.RelativeItem()
                        .AlignRight()
                        .Text(text =>
                        {
                            text.Span("Puslapis ");
                            text.CurrentPageNumber();
                            text.Span(" / ");
                            text.TotalPages();
                            text.DefaultTextStyle(
                                x => x.FontSize(7)
                                      .FontColor(Muted));
                        });
                });

                column.Item()
                    .Text(
                        "Mokslinių tyrimų prototipas. " +
                        "DI nepakeičia gydytojo vertinimo.")
                    .FontSize(7)
                    .FontColor(Muted);
            });
    }

    // ========================================================
    // DATA FORMATTING
    // ========================================================

    private static bool IsIntegratedFusion(FinalReportPdfData data) =>
        global::RadiologyConsultAI.Application.AI.FusionModelVersion.HasFinalDecision(data.AIModelVersion);

    private static bool IsV7(FinalReportPdfData data) =>
        global::RadiologyConsultAI.Application.AI.FusionModelVersion.IsV7(data.AIModelVersion);

    private static string Safe(string? value) =>
        string.IsNullOrWhiteSpace(value)
            ? "Nenurodyta"
            : value;

    private static string Percent(double? value) =>
        value.HasValue
            ? value.Value.ToString("P1", LT)
            : "Netaikoma";

    private static string Date(DateTime? value) =>
        value.HasValue
            ? value.Value.ToString("yyyy-MM-dd HH:mm")
            : "Nenurodyta";

    private static string Duration(double? milliseconds) =>
        milliseconds.HasValue
            ? (milliseconds.Value / 1000)
                .ToString("F2", LT) + " s"
            : "Nėra duomenų";

    private static string Availability(bool? value) =>
        value == true ? "Prieinama" :
        value == false ? "Neprieinama" :
        "Nėra duomenų";

    private static string DoctorDecision(bool? value) =>
        value == true ? "Lūžis nustatytas" :
        value == false ? "Lūžis nenustatytas" :
        "Gydytojo sprendimas nepateiktas";

    private static string AIDecision(bool? value) =>
        value == true ? "Lūžio požymiai aptikti" :
        value == false ? "Lūžio požymių neaptikta" :
        "DI sprendimas neprieinamas";

    private static string Zone(string? value) =>
        value?.Trim().ToLowerInvariant() switch
        {
            "proximal" => "Proksimalinė dalis",
            "proksimalinė" => "Proksimalinė dalis",
            "proksimalinė dalis" => "Proksimalinė dalis",
            "shaft" => "Diafizė",
            "diafizė" => "Diafizė",
            "distal" => "Distalinė dalis",
            "distalinė" => "Distalinė dalis",
            "distalinė dalis" => "Distalinė dalis",
            _ => "Nenustatyta"
        };

    private static string StudyName(string? value) =>
        value?.ToLowerInvariant() switch
        {
            "xray" => "Rentgenograma",
            "mri" => "Magnetinio rezonanso tyrimas",
            "ct" => "Kompiuterinė tomografija",
            _ => Safe(value)
        };

    private static string DocumentStatus(
        FinalReportPdfData data) =>
        data.SubmittedToESveikata
            ? "Pateikta (demo)"
            : data.ApprovedByDoctor
                ? "Patvirtinta"
                : data.ReviewedByDoctor
                    ? "Peržiūrėta"
                    : "Rengiama";

    private static string ValidationStatus(
        FinalReportPdfData data) =>
        data.AIClinicalValidationCompleted == true
            ? "Pažymėta kaip atlikta"
            : data.AIClinicalValidationCompleted == false
                ? "Neatlikta"
                : "Nepatvirtinta";
}

public class FinalReportPdfData
{
    // CASE

    public int MedicalCaseId { get; set; }

    public string PatientCode { get; set; } =
        string.Empty;

    public string CaseTitle { get; set; } =
        string.Empty;

    public string StudyType { get; set; } =
        string.Empty;

    public DateTime CaseCreatedAt { get; set; }


    // FINAL REPORT

    public string AuthorName { get; set; } =
        string.Empty;

    public string ReportText { get; set; } =
        string.Empty;

    public DateTime? ReportCreatedAt { get; set; }

    public DateTime? ReportUpdatedAt { get; set; }


    // DOCTOR

    public bool? DoctorFractureDetected { get; set; }

    public string? DoctorDetectedZone { get; set; }


    // AI

    public bool HasAIAnalysis { get; set; }

    public bool? AIFractureDetected { get; set; }

    public bool? AIClassificationFractureDetected { get; set; }

    public bool? AIDetectorFractureDetected { get; set; }

    public double? AIFractureProbability { get; set; }

    public string? AIDetectedZone { get; set; }

    public double? AIDetectionConfidence { get; set; }

    public double? AIFusionScore { get; set; }
    // Full Fusion V6
    public string? AIModelVersion { get; set; }
    public double? AIClassificationThreshold { get; set; }
    public double? AIClassificationMargin { get; set; }
    public double? AIModelDisagreementScore { get; set; }
    public bool? AILocalizationAvailable { get; set; }
    public string? AILocalizationEvidenceStatus { get; set; }
    public int? AIDetectorCandidateCount { get; set; }
    public bool? AIAnatomyAvailable { get; set; }
    public bool? AIGradCamAvailable { get; set; }
    public double? AIZoneConfidence { get; set; }
    public double? AIZoneMargin { get; set; }
    public string? AIZoneEvidence { get; set; }
    public double? AITotalInferenceMs { get; set; }
    public bool? AIClinicalValidationCompleted { get; set; }
    // Visual analysis
    public int? AIAnalysisId { get; set; }
    public DateTime? AICompletedAt { get; set; }

    public byte[]? OriginalImageBytes { get; set; }
    public byte[]? CombinedImageBytes { get; set; }
    public byte[]? GradCamImageBytes { get; set; }
    public byte[]? BoundingBoxImageBytes { get; set; }
    public byte[]? AnatomyImageBytes { get; set; }




    // CONSULTATIONS

    public List<FinalReportPdfConsultation> Consultations
    {
        get;
        set;
    } = new();


    // WORKFLOW

    public bool ReviewedByDoctor { get; set; }

    public DateTime? ReviewedByDoctorAt { get; set; }

    public bool ApprovedByDoctor { get; set; }

    public DateTime? ApprovedByDoctorAt { get; set; }


    // E. SVEIKATA

    public bool SubmittedToESveikata { get; set; }

    public DateTime? SubmittedToESveikataAt { get; set; }

    public string? ESveikataReferenceNumber { get; set; }
}


// ================================================================
// CONSULTATION DATA
// ================================================================

public class FinalReportPdfConsultation
{
    public string? ConsultantName { get; set; }

    public string? ConsultantSpecialty { get; set; }

    public string Question { get; set; } =
        string.Empty;

    public string? Response { get; set; }

    public string? Recommendation { get; set; }

    public DateTime RequestedAt { get; set; }

    public DateTime? RespondedAt { get; set; }
}
