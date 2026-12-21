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

resources = {
    "Patients.ComparePageTitle": (
        "Dviejų tyrimų palyginimas",
        "Comparison of two studies"
    ),
    "Patients.GradCamMap": (
        "Grad-CAM žemėlapis",
        "Grad-CAM heatmap"
    ),
    "Patients.ZoneLabel": (
        "Zona:",
        "Region:"
    ),
    "Patients.NextStep": (
        "Toliau:",
        "Next step:"
    ),
    "Patients.LegacyCode": (
        "senas kodas:",
        "legacy ID:"
    ),
    "Patients.SelectCase": (
        "Pasirinkti atvejį #{0} palyginimui",
        "Select case #{0} for comparison"
    ),
    "Patients.AssignmentConfirmMessage": (
        "Patvirtinkite: peržiūrėjote tyrimą ir nustatėte, kad jis tikrai priklauso šiam pacientui. Priskirti?",
        "Confirm that you have reviewed the study and verified that it belongs to this patient. Assign the study?"
    ),
    "Patients.ComparisonSelected": (
        "Palyginimui pasirinkta {0} iš 2 tyrimų.",
        "{0} of 2 studies selected for comparison."
    ),
    "Patients.DisplayedCount": (
        "Rodoma pacientų: {0}",
        "Patients displayed: {0}"
    ),
    "Patients.DisagreementCount": (
        "Modelių nesutarimai: {0}",
        "Model disagreements: {0}"
    ),
    "Patients.SelectDifferentStudies": (
        "Palyginimui pasirinkite du skirtingus tyrimus.",
        "Select two different studies for comparison."
    ),
    "Patients.CreatedMessage": (
        "Pacientas {0} sukurtas.",
        "Patient {0} has been created."
    ),
    "Patients.CaseNotFound": (
        "Nurodyto medicininio atvejo nėra.",
        "The specified medical case was not found."
    ),
    "Patients.AlreadyAssigned": (
        "Atvejis jau susietas su pacientu. Priskyrimas neatliktas.",
        "The case is already linked to a patient. Assignment was not performed."
    ),
    "Patients.AssignedMessage": (
        "Atvejis #{0} priskirtas pacientui {1}.",
        "Case #{0} has been assigned to patient {1}."
    )
}

lt_tree = ET.parse(LT_FILE)
en_tree = ET.parse(EN_FILE)

for key, (lt, en) in resources.items():
    add_resource(lt_tree, key, lt)
    add_resource(en_tree, key, en)

if resource_keys(lt_tree) != resource_keys(en_tree):
    raise ValueError("Resource key mismatch")

directory = WEB / "Views" / "Patients"

prepared = {}
missing = []


def patch(path, replacements):

    original = path.read_text(encoding="utf-8-sig")
    content = original
    count = 0

    for old, new in replacements:

        occurrences = content.count(old)

        if occurrences == 0:
            missing.append(f"{path.name}: {old[:85]}")
            continue

        content = content.replace(old, new)
        count += occurrences

    if content != original:
        prepared[path] = content

    print(f"{path.name}: {count} replacements")


print("\n=== PATIENTS DYNAMIC LOCALIZATION ===")

patch(directory / "Compare.cshtml", [
    (
        'ViewData["Title"] = "Dviejų tyrimų palyginimas";',
        'ViewData["Title"] = L["Patients.ComparePageTitle"].Value;'
    ),
    (
        'alt="Grad-CAM žemėlapis"',
        'alt="@L["Patients.GradCamMap"]"'
    ),
    (
        'alt="Lūžio lokalizacija"',
        'alt="@L["Patients.FractureLocalization"]"'
    ),
    
])

patch(directory / "Create.cshtml", [
    (
        'ViewData["Title"] = "Naujas pacientas";',
        'ViewData["Title"] = L["Patients.NewPatient"].Value;'
    )
])

patch(directory / "Details.cshtml", [
    (
        'ViewData["Title"] = "Paciento kortelė";',
        'ViewData["Title"] = L["Patients.Record"].Value;'
    ),
    (
        'aria-label="Pasirinkti atvejį #@item.Id palyginimui"',
        'aria-label="@L["Patients.SelectCase", item.Id]"'
    ),
    (
        'Zona: @item.ZoneText',
        '@L["Patients.ZoneLabel"] @item.ZoneText'
    ),
    (
        'Toliau: @item.NextStepText',
        '@L["Patients.NextStep"] @item.NextStepText'
    ),
    (
        'senas kodas: @candidate.OldPatientCode',
        '@L["Patients.LegacyCode"] @candidate.OldPatientCode'
    ),
    (
        """onsubmit="return confirm('Patvirtinkite: peržiūrėjote tyrimą ir nustatėte, kad jis tikrai priklauso šiam pacientui. Priskirti?');" """.strip(),
        '''data-confirm-message="@L["Patients.AssignmentConfirmMessage"]" onsubmit="return confirm(this.dataset.confirmMessage);"'''
    ),
    (
        "'Palyginimui pasirinkta ' + selected.length + ' iš 2 tyrimų.'",
        '''@Html.Raw(System.Text.Json.JsonSerializer.Serialize(L["Patients.ComparisonSelected"].Value)).replace("{0}", String(selected.length))'''
    )
])

patch(directory / "Index.cshtml", [
    (
        'ViewData["Title"] = "Pacientai";',
        'ViewData["Title"] = L["Patients.List"].Value;'
    ),
    (
        'Rodoma @Model.Count pacientų',
        '@L["Patients.DisplayedCount", Model.Count]'
    ),
    (
        '⚠ @patient.DisagreementCount modelių nesutarimai',
        '⚠ @L["Patients.DisagreementCount", patient.DisagreementCount]'
    )
])

controller = WEB / "Controllers" / "PatientsController.cs"

patch(controller, [
    (
        'return BadRequest("Palyginimui pasirinkite du skirtingus tyrimus.");',
        'return BadRequest(PatientLocalizer["Patients.SelectDifferentStudies"].Value);'
    ),
    (
        '$"Pacientas {patient.PatientCode} sukurtas."',
        'PatientLocalizer["Patients.CreatedMessage", patient.PatientCode].Value'
    ),
    (
        '"Nurodyto medicininio atvejo nėra."',
        'PatientLocalizer["Patients.CaseNotFound"].Value'
    ),
    (
        '"Atvejis jau susietas su pacientu. Priskyrimas neatliktas."',
        'PatientLocalizer["Patients.AlreadyAssigned"].Value'
    ),
    (
        '$"Atvejis #{caseId} priskirtas pacientui {patient.PatientCode}."',
        'PatientLocalizer["Patients.AssignedMessage", caseId, patient.PatientCode].Value'
    )
])

if controller in prepared:

    content = prepared[controller]

    property_code = '''
    private Microsoft.Extensions.Localization.IStringLocalizer<
        global::RadiologyConsultAI.Web.SharedResource> PatientLocalizer =>
        Microsoft.Extensions.DependencyInjection.ServiceProviderServiceExtensions
            .GetRequiredService<
                Microsoft.Extensions.Localization.IStringLocalizer<
                    global::RadiologyConsultAI.Web.SharedResource>>(
                        HttpContext.RequestServices);
'''

    if "private Microsoft.Extensions.Localization.IStringLocalizer<" not in content:

        pattern = r"(\bclass\s+PatientsController\b[^{]*\{)"

        content, count = re.subn(
            pattern,
            lambda m: m.group(0) + "\n" + property_code,
            content,
            count=1
        )

        if count != 1:
            raise ValueError("Controller class anchor not found")

    prepared[controller] = content

if missing:

    print("\n=== UNMATCHED ANCHORS ===")

    for item in missing:
        print(item)

    print("STATUS: STOPPED - NO FILES MODIFIED")
    raise SystemExit(1)

for path in [LT_FILE, EN_FILE, *prepared.keys()]:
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

for path, content in prepared.items():
    path.write_text(content, encoding="utf-8")

print("\n=== SUMMARY ===")
print("Modified source files:", len(prepared))
print("Additional resource keys:", len(resources))
print("LT keys:", len(resource_keys(lt_tree)))
print("EN keys:", len(resource_keys(en_tree)))
print("Controller messages: LOCALIZED")
print("Backups: CREATED")
print("Database: UNCHANGED")
print("STATUS: APPLIED")

