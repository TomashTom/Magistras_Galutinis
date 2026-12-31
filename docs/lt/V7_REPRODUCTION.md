# Full Fusion V7 — diegimas ir atkūrimas

## Diegimas ir istorinis atkūrimas

Toliau pateiktas komandas vykdykite atskirai pagal poreikį.

    .\Setup.ps1 -Group SYSTEM

    .\Setup.ps1 -Group SYSTEM -LocalPackages "D:\ZenodoPackages"

    .\Start.ps1
    .\Stop.ps1

    .\Start.ps1 -Version V6
    .\Stop.ps1

    .\Reproduce.ps1 -Mode METRICS
    .\Reproduce.ps1 -Mode V7_WORKSPACE


Sistema naudoja suderinamą vietinio SQL Server duomenų bazę.
Jos pasirinkimas nepriklauso nuo DI algoritmo versijos.
Numatytasis pavadinimas išlieka RadiologyConsultAI_FusionV6.

Duomenų bazė pasirenkama Setup.ps1 -Database parametru.
Esamos bazės migracijų istorija turi sutapti.
Prieš sistemos atnaujinimą padarykite duomenų kopiją.

## Gyvas V7 eksperimento atkūrimas

DATASETS_TEST.zip archyvas pasiekiamas:

https://doi.org/10.5281/zenodo.25482633


    .\Start.ps1 -NoBrowser
    try {
        .\Reproduce.ps1 -Mode V7_LIVE -TestArchive "D:\ZenodoPackages\DATASETS_TEST.zip"
    }
    finally {
        .\Stop.ps1
    }


Programa patikrina visų 1 016 vaizdų SHA256, atlieka
gyvą inferenciją ir apskaičiuoja septynių rinkinių metrikas.

Rezultatai saugomi results/reproduction kataloge.

Nutrūkus procesui galima tęsti nurodžius ankstesnį
rezultatų katalogą parametru -Output.

Originalių individualių įverčių atitiktį autorius patikrino
atskirai. Viešasis V7_LIVE režimas tikrina užfiksuotą
agreguotą TEST1016 rezultatą.

Istoriniam modelių mokymui ir optimizavimui reikalingi
papildomi tyrimo duomenys.

Klinikinė validacija ir visiškas istorinis permokymas nepatvirtinti.

[Patikros ataskaita](../../10_Sistemos_testavimas/Testavimo_ataskaitos/Full_Fusion_V7/standalone_v7_reproduction_report.json)

[Istoriniai atkūrimo režimai](REPRODUCIBILITY_FINAL.md)
