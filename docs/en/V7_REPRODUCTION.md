# Full Fusion V7 — installation and reproduction

## Installation and historical reproduction

Run the following commands separately as needed.

    .\Setup.ps1 -Group SYSTEM

    .\Setup.ps1 -Group SYSTEM -LocalPackages "D:\ZenodoPackages"

    .\Start.ps1
    .\Stop.ps1

    .\Start.ps1 -Version V6
    .\Stop.ps1

    .\Reproduce.ps1 -Mode METRICS
    .\Reproduce.ps1 -Mode V7_WORKSPACE


The system uses a compatible local SQL Server database.
Database selection is independent of the diagnostic model version.
The default database name remains RadiologyConsultAI_FusionV6.

The database can be selected using Setup.ps1 -Database.
Existing migration history must match. Back up application
data before upgrading.

## Live V7 reproduction

Obtain DATASETS_TEST.zip from:

https://doi.org/10.5281/zenodo.25482633


    .\Start.ps1 -NoBrowser
    try {
        .\Reproduce.ps1 -Mode V7_LIVE -TestArchive "D:\ZenodoPackages\DATASETS_TEST.zip"
    }
    finally {
        .\Stop.ps1
    }


The script verifies 1,016 image hashes, performs live inference
and calculates metrics for seven diagnostic datasets.

Outputs are stored in results/reproduction.

To resume an interrupted run, pass the previous directory
using the -Output parameter.

Original per-image equivalence was checked separately by the author.
The public live mode verifies the frozen aggregate TEST1016 benchmark.

Additional historical inputs are necessary to repeat training
and component optimization.

Clinical validation and full historical retraining are not verified.

[Verification report](../../10_Sistemos_testavimas/Testavimo_ataskaitos/Full_Fusion_V7/standalone_v7_reproduction_report.json)

[Historical reproduction modes](REPRODUCIBILITY_FINAL.md)
