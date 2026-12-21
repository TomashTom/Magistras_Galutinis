import re
import xml.etree.ElementTree as ET

from apply_localization import (
    WEB,
    LT_FILE,
    EN_FILE,
    add_resource,
    resource_keys,
    backup
)

translations = {
    "Workflow.Submitted": (
        "Pateikta į e. sveikatą",
        "Submitted to e-health"
    ),
    "Workflow.Approved": (
        "Patvirtinta gydytojo",
        "Approved by physician"
    ),
    "Workflow.Reviewed": (
        "Peržiūrėta gydytojo",
        "Reviewed by physician"
    ),
    "Workflow.ReportPrepared": (
        "Aprašas parengtas",
        "Report prepared"
    ),
    "Workflow.AwaitingConsultation": (
        "Laukiama konsultacijos",
        "Awaiting consultation"
    ),
    "Workflow.ConsultationCompleted": (
        "Konsultacija atlikta",
        "Consultation completed"
    ),
    "Workflow.AICompleted": (
        "DI analizė atlikta",
        "AI analysis completed"
    ),
    "Workflow.NewCase": (
        "Naujas atvejis",
        "New case"
    ),
    "Workflow.Completed": (
        "Užbaigta",
        "Completed"
    ),
    "Diagnosis.NotPerformed": (
        "Neatlikta",
        "Not performed"
    ),
    "Diagnosis.FractureSignsDetected": (
        "Lūžio požymiai aptikti",
        "Fracture signs detected"
    ),
    "Diagnosis.FractureSignsNotDetected": (
        "Lūžio požymių neaptikta",
        "No fracture signs detected"
    ),
    "Diagnosis.InsufficientResults": (
        "DI rezultatų nepakanka",
        "Insufficient AI results"
    ),
    "Zone.Undetermined": (
        "Nenustatyta",
        "Undetermined"
    ),
    "NextStep.ApproveReport": (
        "Patvirtinti gydytojo aprašą",
        "Approve physician report"
    ),
    "NextStep.ReviewDisagreement": (
        "Peržiūrėti modelių nesutarimą",
        "Review model disagreement"
    ),
    "NextStep.PrepareReport": (
        "Parengti gydytojo aprašą",
        "Prepare physician report"
    ),
    "NextStep.PerformAI": (
        "Atlikti DI analizę",
        "Perform AI analysis"
    )
}

lt_tree = ET.parse(LT_FILE)
en_tree = ET.parse(EN_FILE)

for key, (lt, en) in translations.items():
    add_resource(lt_tree, key, lt)
    add_resource(en_tree, key, en)

if resource_keys(lt_tree) != resource_keys(en_tree):
    raise ValueError("LT/EN resource mismatch")

case_file = (
    WEB / "ViewModels" / "Cases"
    / "CaseListItemViewModel.cs"
)

patient_file = (
    WEB / "ViewModels" / "Patients"
    / "PatientViewModels.cs"
)

helper_file = WEB / "Services" / "ClinicalDisplayText.cs"

helper_code = """using System.Globalization;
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
"""

if helper_file.exists():
    raise ValueError(
        "ClinicalDisplayText.cs already exists. "
        "Review before overwriting."
    )

case_map = {
    "Pateikta į e. sveikatą": "Workflow.Submitted",
    "Patvirtinta gydytojo": "Workflow.Approved",
    "Peržiūrėta gydytojo": "Workflow.Reviewed",
    "Aprašas parengtas": "Workflow.ReportPrepared",
    "Laukiama konsultacijos": "Workflow.AwaitingConsultation",
    "Konsultacija atlikta": "Workflow.ConsultationCompleted",
    "DI analizė atlikta": "Workflow.AICompleted",
    "Naujas atvejis": "Workflow.NewCase",
    "Neatlikta": "Diagnosis.NotPerformed",
    "Lūžio požymiai aptikti": "Diagnosis.FractureSignsDetected",
    "Lūžio požymių neaptikta": "Diagnosis.FractureSignsNotDetected",
    "DI rezultatų nepakanka": "Diagnosis.InsufficientResults",
    "Proksimalinė": "Zone.Proximal",
    "Diafizė": "Zone.Shaft",
    "Distalinė": "Zone.Distal",
    "Nenustatyta": "Zone.Undetermined"
}

patient_map = {
    "Tyrimų nėra": "Patients.NoStudies",
    "Pateikta į e. sveikatą": "Workflow.Submitted",
    "Užbaigta": "Workflow.Completed",
    "Patvirtinti gydytojo aprašą": "NextStep.ApproveReport",
    "Peržiūrėti modelių nesutarimą": "NextStep.ReviewDisagreement",
    "Parengti gydytojo aprašą": "NextStep.PrepareReport",
    "Atlikti DI analizę": "NextStep.PerformAI"
}

all_keys = resource_keys(lt_tree)

for key in list(case_map.values()) + list(patient_map.values()):
    if key not in all_keys:
        raise ValueError(f"Missing resource: {key}")


def localize(path, mapping):

    content = path.read_text(encoding="utf-8-sig")

    count = 0

    for source, key in mapping.items():

        old = f'"{source}"'

        new = (
            'global::RadiologyConsultAI.Web.Services.'
            f'ClinicalDisplayText.Get("{key}", "{source}")'
        )

        occurrences = content.count(old)

        if occurrences != 1:
            raise ValueError(
                f"{path.name}: expected one occurrence "
                f"of {source}; found {occurrences}"
            )

        content = content.replace(old, new)

        count += occurrences

    print(f"{path.name}: {count} localized values")

    return content, count


print("\n=== CLINICAL DISPLAY LOCALIZATION ===")

case_content, case_count = localize(
    case_file, case_map
)

patient_content, patient_count = localize(
    patient_file, patient_map
)

for path in [
    LT_FILE,
    EN_FILE,
    case_file,
    patient_file
]:
    backup(path)

ET.indent(lt_tree, space="  ")
ET.indent(en_tree, space="  ")

lt_tree.write(
    LT_FILE,
    encoding="utf-8",
    xml_declaration=True
)

en_tree.write(
    EN_FILE,
    encoding="utf-8",
    xml_declaration=True
)

case_file.write_text(
    case_content,
    encoding="utf-8"
)

patient_file.write_text(
    patient_content,
    encoding="utf-8"
)

helper_file.write_text(
    helper_code,
    encoding="utf-8"
)

print("\n=== SUMMARY ===")
print("Shared display helper: CREATED")
print("Localized case values:", case_count)
print("Localized patient values:", patient_count)
print("Total localized values:", case_count + patient_count)
print("New resource definitions:", len(translations))
print("LT keys:", len(resource_keys(lt_tree)))
print("EN keys:", len(resource_keys(en_tree)))
print("Workflow conditions: UNCHANGED")
print("CSS status classes: UNCHANGED")
print("Database: UNCHANGED")
print("Backups: CREATED")
print("STATUS: APPLIED")
