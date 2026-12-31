> **Dabartinis V7 procesas:** žr. [V7 atkūrimą](V7_REPRODUCTION.md). Toliau išsaugota istorinė V6 informacija.

# RadiologyConsultAI sistemos diegimas

## 1. Sistemos aprašymas

RadiologyConsultAI yra mokslinio tyrimo prototipas,
skirtas žastikaulio lūžių analizei naudojant Full Fusion V6.

Sistemą sudaro:

- ASP.NET Core internetinė programa.
- SQL Server duomenų bazė.
- Python FastAPI dirbtinio intelekto paslauga.
- Išmokyti giliojo mokymosi modeliai.
- Lūžių lokalizavimo ir anatomijos vizualizacijos.

Sistemos katalogas:

`08_Sistema/RadiologyConsultAI`

## 2. Anksčiau patikrinta aplinka

| Komponentas | Anksčiau naudota versija |
|---|---|
| Operacinė sistema | Windows 11 |
| Python | 3.12.10 |
| .NET SDK | 9.0.321 |
| PyTorch | 2.11.0+cu128 |
| Torchvision | 0.26.0+cu128 |
| CUDA vykdymo aplinka | 12.8 |
| Vaizdo plokštė | NVIDIA RTX 4060 Laptop GPU |
| GPU atmintis | 8 GB |
| Duomenų bazė | Microsoft SQL Server |

Tai anksčiau naudotos vietinės aplinkos parametrai,
o ne nustatyti minimalūs techniniai reikalavimai.

## 3. Python priklausomybės

Sistemoje pateikti trys priklausomybių sąrašai:

- `deployment_tools/requirements_all_locked.txt`
- `deployment_tools/requirements_gpu_locked.txt`
- `deployment_tools/requirements_runtime_locked.txt`

Virtualią aplinką ir priklausomybes paruošti pagal
žemiau pateiktas originalias sistemos instrukcijas.

GPU paketams gali reikėti atitinkamos PyTorch paketų
saugyklos ir suderinamų NVIDIA tvarkyklių.

## 4. Išmokytų modelių svorių atkūrimas

Žr. [Išmokytų modelių svoriai](PRETRAINED_WEIGHTS.md).

SYSTEM paketą sudaro 27 unikalūs svorių failai.

Atkūrimo komandos pavyzdys, vykdomas pagrindiniame
projekto kataloge:

    python reproduce/prepare_model_weights.py --group SYSTEM --package results/reproduction_artifacts/model_weights --output results/reconstructed/system_weights

Rezultatų katalogas neturi egzistuoti.

Programa patikrina registruotas svorių SHA256 sumas
ir atkuria jų katalogų struktūrą atskirame kataloge.

Ši komanda automatiškai neįdiegia svorių į veikiančios
sistemos katalogą.

Atkurti sistemos failai turi būti perkelti į registruotas
vietas, neperrašant konfliktuojančių failų.

Modelių kelių susiejimas pateiktas:

`ai-service/fusion_v6/deployment/runtime_path_mapping.json`

Išorinis svorių paketo prieinamumas dar neužtikrintas.
Vien GitHub projekto kopijos visai inferencijai nepakanka.

## 5. Duomenų bazės konfigūravimas

Anksčiau naudota izoliuota duomenų bazė:

`RadiologyConsultAI_FusionV6`

Vietinę SQL Server aplinką paruošti pagal originalias
sistemos diegimo instrukcijas.

Prieš paleidimą patikrinti programos konfigūraciją.

Duomenų bazės prisijungimo duomenys, slaptažodžiai
ir pacientų įrašai neturi būti viešinami.

## 6. Sistemos paleidimas ir sustabdymas

Pagrindiniame projekto kataloge vykdyti:

    Set-Location "08_Sistema/RadiologyConsultAI"

Sistemos paleidimas:

    .\Start_System.ps1

Sistemos sustabdymas:

    .\Stop_System.ps1

Šios programos anksčiau išbandytos vietinėje aplinkoje.

Anksčiau naudoti paslaugų adresai:

| Paslauga | Adresas |
|---|---|
| FastAPI | http://127.0.0.1:8000 |
| Internetinė programa | http://localhost:5027 |

Faktiniai adresai priklauso nuo vietinės konfigūracijos.

## 7. Patikros apimtis

Anksčiau patikrintas sistemos paleidimas, sustabdymas,
ryšys su duomenų baze ir penki inferencijos regresiniai
atvejai.

Visas diegimas iš švarios GitHub projekto kopijos
dar nepatikrintas.

Visas funkcinis testavimas ir klinikinis validavimas
neužbaigti.

## 8. Originalios sistemos instrukcijos

Toliau pateikiamas anksčiau sukurtas sistemos README
kaip istorinis diegimo instrukcijų šaltinis.

Šioje dalyje santykiniai keliai nurodomi sistemos katalogo
atžvilgiu.

---

# RadiologyConsultAI

**Kalba:** [English](../../08_Sistema/RadiologyConsultAI/README.md) | Lietuvių

## Sistemos paskirtis

RadiologyConsultAI – magistrinio darbo metu sukurta rentgenogramų analizės ir gydytojo sprendimų palaikymo sistema.

Sistema skirta žastikaulio lūžių požymiams aptikti, galimai lūžio vietai lokalizuoti ir anatominei lūžio sričiai nustatyti.

Dirbtinis intelektas pateikia papildomą informaciją. Galutinį klinikinį sprendimą priima gydytojas.

## Pagrindinės funkcijos

- Pacientų ir medicininių atvejų valdymas.
- Rentgenogramų įkėlimas.
- Automatinė Full Fusion V6 analizė.
- Lūžio tikimybės įvertinimas.
- Galimos lūžio vietos lokalizavimas.
- Anatominės srities nustatymas.
- Grad-CAM vizualizacijos.
- Anatominių sričių vizualizacijos.
- DI analizės rezultatų saugojimas.
- Gydytojo išvadų rengimas.
- Tyrimo rezultatų peržiūra.
- Lietuvių ir anglų kalbų sąsaja.

## Projekto struktūra

| Katalogas arba failas | Paskirtis |
|---|---|
| RadiologyConsultAI.Web | Žiniatinklio programa |
| RadiologyConsultAI.Application | Taikomoji logika |
| RadiologyConsultAI.Domain | Dalykinės srities modeliai |
| RadiologyConsultAI.Infrastructure | Duomenų saugojimas ir infrastruktūra |
| ai-service | Python DI paslauga |
| ai-service/fusion_v6 | Full Fusion V6 metodas ir modeliai |
| deployment_tools | Diegimo ir patikrinimo priemonės |
| localization_tools | Lokalizacijos priemonės |
| research_documentation | Tyrimo dokumentacija |
| system_runtime | Veikimo žurnalai ir procesų registrai |
| docs/en | Sistemos dokumentacija anglų kalba |
| docs/lt | Sistemos dokumentacija lietuvių kalba |
| RadiologyConsultAI.sln | .NET sprendinys |
| Start_System.ps1 | Sistemos paleidimas |
| Stop_System.ps1 | Sistemos išjungimas |

Laikini katalogai ir atsarginės kopijos šioje apžvalgoje nepateikiami.

## Patikrinta technologinė aplinka

| Komponentas | Versija |
|---|---|
| ASP.NET Core tikslinė platforma | .NET 8.0 |
| .NET SDK | 9.0.321 |
| Python | 3.12.10 |
| PyTorch | 2.11.0+cu128 |
| Torchvision | 0.26.0+cu128 |
| FastAPI | 0.143.0 |
| Uvicorn | 0.54.0 |
| Ultralytics | 8.4.172 |
| PyTorch CUDA versija | 12.8 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| Duomenų bazė | Microsoft SQL Server |

Nurodytos patikrintoje aplinkoje naudotos versijos, o ne minimalūs sistemos reikalavimai.

## Sistemos paleidimas

Parengtoje Windows aplinkoje, pagrindiniame sistemos kataloge, vykdoma komanda:

    .\Start_System.ps1

Paleidimas neatidarant naršyklės:

    .\Start_System.ps1 -NoBrowser

Svetainės adresas: http://localhost:5027

FastAPI adresas: http://127.0.0.1:8000

DI paslaugos būsenos patikra: http://127.0.0.1:8000/health

SQL duomenų bazė: RadiologyConsultAI_FusionV6

## Sistemos išjungimas

Vykdoma komanda:

    .\Stop_System.ps1

Skriptas patikrina procesų tapatybę, sustabdo ASP.NET ir FastAPI, patikrina prievadų prieinamumą ir išsaugo išjungimo ataskaitą.

SQL Server paslauga paliekama veikti.

## Žurnalai ir rezultatai

- system_runtime/ – veikimo žurnalai ir procesų registrai.
- deployment_tools/ – techninio patikrinimo ataskaitos.
- ai-service/outputs_v6/ – sugeneruotos DI vizualizacijos.

## Papildoma dokumentacija

- [Sistemos architektūra](../../08_Sistema/RadiologyConsultAI/docs/lt/SYSTEM_ARCHITECTURE.md)
- [Sistemos techninis patikrinimas](../../08_Sistema/RadiologyConsultAI/docs/lt/SYSTEM_VERIFICATION.md)
- [Dokumentacija anglų kalba](../../08_Sistema/RadiologyConsultAI/README.md)

## Projekto būsena

Sistemos veikimas, DI integracija, automatinis paleidimas ir išjungimas patikrinti esamoje aplinkoje.

Diegimas iš Git repozitorijos ir perkeliamumas į kitą kompiuterį dar nepatvirtinti.

Išsamios diegimo instrukcijos bus papildytos įvertinus projekto perkeliamumą.

Sistema yra akademinis prototipas, o ne kliniškai validuota medicinos priemonė.

