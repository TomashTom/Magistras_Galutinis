# Local reconstruction archive

Individual image membership manifests, annotations and intermediate
reconstruction metadata are kept in a separate local archive.

- Files: 5338
- Archive: Magistras_PRIVATE_reconstruction_20261230_215736.zip
- SHA-256: 9730a6f9c4927b1b36bd396ea03e75442ac22e1c9418b8b53a885c9377723e84

The archive is excluded from the repository and must only be
shared with authorized recipients.

Restoration:

    python reproduce/restore_local_reconstruction.py ARCHIVE_PATH
    python reproduce/restore_v7_method_artifacts.py

Authorized original datasets and frozen neural-network checkpoints
are also required.
