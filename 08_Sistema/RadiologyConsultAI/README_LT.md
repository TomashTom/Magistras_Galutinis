# RadiologyConsultAI

**Kalba:** [English](README.md) | Lietuvių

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

- [Sistemos architektūra](docs/lt/SYSTEM_ARCHITECTURE.md)
- [Sistemos techninis patikrinimas](docs/lt/SYSTEM_VERIFICATION.md)
- [Dokumentacija anglų kalba](README.md)

## Projekto būsena

Sistemos veikimas, DI integracija, automatinis paleidimas ir išjungimas patikrinti esamoje aplinkoje.

Diegimas iš Git repozitorijos ir perkeliamumas į kitą kompiuterį dar nepatvirtinti.

Išsamios diegimo instrukcijos bus papildytos įvertinus projekto perkeliamumą.

Sistema yra akademinis prototipas, o ne kliniškai validuota medicinos priemonė.
