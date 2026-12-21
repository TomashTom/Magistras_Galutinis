(function () {
    "use strict";

    const base = "/research/datasets/";
    const number = new Intl.NumberFormat("lt-LT");

    let data = null;

    const tabs = [
        ["overview", "Apžvalga"],
        ["sources", "Duomenų šaltiniai"],
        ["classification", "Klasifikavimas"],
        ["detection", "Detekcija"],
        ["anatomy", "Segmentavimas"],
        ["annotations", "Anotavimas"],
        ["testing", "Testavimas"],
        ["quality", "Kokybės kontrolė"]
    ];

    const names = {
        densenet161_baseline: "Pradinis DenseNet161",
        densenet161_mura_baseline_clean: "Išvalytas MURA",
        densenet161_new_baseline: "Nepriklausomas baseline",
        densenet161_v2: "DenseNet161 V2",
        densenet161_v2_final: "DenseNet161 V2 Final",
        densenet161_v2a_consensus_455_val108_v1: "DenseNet161 V2A",
        classification_v4_mixed_80_10_10: "Classification V4",
        classification_v5_mixed: "Classification V5",
        classification_v5_mixed_v2: "Classification V5 patikslintas",
        fracture_yolo_v1: "Fracture YOLO V1",
        fracture_yolo_v2_no_implant: "Fracture YOLO V2 be implantų",
        fracture_yolo_v3: "Fracture YOLO V3",
        fracture_detection_A_v1: "Detection A",
        fracture_detection_B_500pedia_v1: "Detection B + PediaSHF",
        detection_dataset_v1: "Išplėstas detekcijos rinkinys",
        detection_v4_mixed_v1: "Detection V4",
        detection_v5_mixed_v1: "Detection V5",
        anatomy_yolo_v1: "Anatomy V1",
        anatomy_yolo_v2: "Anatomy V2",
        anatomy_segmentation_v3: "Anatomy V3",
        anatomy_segmentation_v4: "Anatomy V4",
        anatomy_segmentation_v4_expanded: "Anatomy V4 Expanded",
        anatomy_segmentation_v5: "Anatomy V5",
        anatomy_segmentation_v5_final: "Anatomy V5 Final",
        anatomy_segmentation_v5_refined: "Anatomy V5 Refined",
        anatomy_segmentation_v5_refined_v2: "Anatomy V5 Refined V2",
        anatomy_segmentation_test_v1: "Anatomijos testavimo rinkinys"
    };

    const order = Object.keys(names);

    const fmt = value =>
        value === null || value === undefined
            ? "—"
            : number.format(value);

    const esc = value => String(value ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");

    async function load(name) {
        const response = await fetch(base + name);

        if (!response.ok) {
            throw new Error("Nepavyko nuskaityti " + name);
        }

        return response.json();
    }

    async function loadData() {
        if (data) return data;

        const [evolution, annotations, distributions, roboflow] =
            await Promise.all([
                load("dataset_evolution.json"),
                load("annotation_statistics.json"),
                load("dataset_distributions.json"),
                load("roboflow_test50.json")
            ]);

        data = {
            records: evolution.records,
            annotations,
            distributions,
            roboflow
        };

        return data;
    }

    function card(title, subtitle, content) {
        return `
            <section class="ds-card">
                <div class="ds-card-heading">
                    <h3>${title}</h3>
                    <p>${subtitle}</p>
                </div>
                ${content}
            </section>`;
    }

    function kpi(label, value, note = "") {
        return `
            <div class="ds-kpi">
                <span>${label}</span>
                <strong>${value}</strong>
                <small>${note}</small>
            </div>`;
    }

    function kpis(items) {
        return `<div class="ds-kpi-grid">${items.join("")}</div>`;
    }

    function note(text) {
        return `<div class="ds-note">${text}</div>`;
    }

    function table(headers, rows) {
        return `
            <div class="ds-table-wrap">
                <table class="ds-table">
                    <thead>
                        <tr>${headers.map(h => `<th>${h}</th>`).join("")}</tr>
                    </thead>
                    <tbody>
                        ${rows.map(row =>
                            `<tr>${row.map(cell =>
                                `<td>${cell}</td>`
                            ).join("")}</tr>`
                        ).join("")}
                    </tbody>
                </table>
            </div>`;
    }

    function records(component) {
        return data.records
            .filter(r => r.component === component)
            .sort((a, b) =>
                order.indexOf(a.dataset) -
                order.indexOf(b.dataset)
            );
    }

    function datasetName(r) {
        return esc(names[r.dataset] || r.dataset);
    }

    function generation(r) {
        return r.generation === "OLD"
            ? `<span class="ds-badge old">Pradinis tyrimas</span>`
            : `<span class="ds-badge new">Naujasis tyrimas</span>`;
    }

    function splitLegend() {
        return `
            <div class="ds-legend">
                <span><i class="train"></i>Mokymas</span>
                <span><i class="valid"></i>Validavimas</span>
                <span><i class="test"></i>Testavimas</span>
            </div>`;
    }

    function evolutionChart(rows) {
        const max = Math.max(...rows.map(r => r.total), 1);

        return splitLegend() + `
            <div class="ds-chart">
                ${rows.map(r => `
                    <div class="ds-chart-row">
                        <span class="ds-chart-label">
                            ${datasetName(r)}
                        </span>
                        <div class="ds-chart-track">
                            ${["train", "valid", "test"].map(key => `
                                <div class="ds-segment ${key}"
                                     style="width:${r[key] / max * 100}%"
                                     title="${key.toUpperCase()}: ${fmt(r[key])}">
                                </div>
                            `).join("")}
                        </div>
                        <strong>${fmt(r.total)}</strong>
                    </div>
                `).join("")}
            </div>`;
    }

    function evolutionTable(rows) {
        return table(
            [
                "Rinkinio versija",
                "Tyrimo etapas",
                "Mokymas",
                "Validavimas",
                "Testavimas",
                "Iš viso"
            ],
            rows.map(r => [
                `<strong>${datasetName(r)}</strong>`,
                generation(r),
                `<span class="ds-num train">${fmt(r.train)}</span>`,
                `<span class="ds-num valid">${fmt(r.valid)}</span>`,
                `<span class="ds-num test">${fmt(r.test)}</span>`,
                `<strong>${fmt(r.total)}</strong>`
            ])
        );
    }

    function overview() {
        return kpis([
            kpi("Duomenų šaltiniai", "5", "Pagrindiniai šaltiniai"),
            kpi("Rinkinių versijos", fmt(data.records.length), "Dokumentuotos archyve"),
            kpi("Klasifikavimo", fmt(records("CLASSIFICATION").length), "Rinkinių versijos"),
            kpi("Detekcijos", fmt(records("DETECTION").length), "Rinkinių versijos"),
            kpi("Segmentavimo", fmt(records("ANATOMY").length), "Rinkinių versijos"),
            kpi("Roboflow", fmt(data.annotations.mura_roboflow.unique_sha256), "Unikalūs vaizdai pagal SHA256")
        ]) +
        card(
            "Duomenų paruošimo metodika",
            "Nuo originalių rentgenogramų iki neuroninių tinklų vertinimo",
            `<div class="ds-workflow">
                ${[
                    ["01", "Surinkimas", "Originalūs duomenų šaltiniai"],
                    ["02", "Atranka", "Žastikaulio rentgenogramos"],
                    ["03", "Valymas", "Dublikatai ir kokybės patikra"],
                    ["04", "Anotavimas", "Roboflow ir Python"],
                    ["05", "Formavimas", "TRAIN / VALID / TEST"],
                    ["06", "Vertinimas", "Modeliai ir integruotas metodas"]
                ].map(s => `
                    <div class="ds-step">
                        <b>${s[0]}</b>
                        <strong>${s[1]}</strong>
                        <small>${s[2]}</small>
                    </div>
                `).join("")}
            </div>`
        ) +
        card(
            "Pagrindiniai išplėsti rinkiniai",
            "Klasifikavimo, detekcijos ir segmentavimo duomenų apimtys",
            evolutionTable(data.records.filter(r => [
                "classification_v5_mixed_v2",
                "detection_v5_mixed_v1",
                "anatomy_segmentation_v5_refined_v2"
            ].includes(r.dataset)))
        ) +
        note("Skirtingų užduočių ir rinkinių versijų vaizdai gali persidengti. Bendras unikalių rentgenogramų skaičius bus pateikiamas atlikus bendrą inventoriaus patikrą.");
    }

    function sources() {

        const sourceRows = [
            {
                name: "MURA",
                original: 40009,
                registry: 15898,
                manifest: 3153,
                description: "Viršutinių galūnių rentgenogramos. Vietiniame XR_HUMERUS kataloge – 1 560 vaizdų."
            },
            {
                name: "Mendeley",
                original: 957,
                registry: 23,
                manifest: 16,
                description: "Lūžių klasifikavimas ir lokalizavimas. Didelis persidengimas su MURA."
            },
            {
                name: "PediaSHF",
                original: 10325,
                registry: 10320,
                manifest: 1966,
                description: "Vaikų žastikaulio lūžių duomenys. Skaičiuojami pirminiai TRAIN ir VALID vaizdai."
            },
            {
                name: "FracAtlas",
                original: 4085,
                registry: null,
                manifest: 27,
                description: "Papildomas rentgenogramų šaltinis ir tiriamasis vertinimas."
            },
            {
                name: "BoneFract",
                original: 47931,
                registry: null,
                manifest: 1493,
                description: "Papildomi įvairių anatominių sričių duomenys. V5 rinkinių išplėtimas."
            }
        ];

        const total = sourceRows.reduce(
            (sum, r) => sum + r.original, 0
        );

        const max = Math.max(
            ...sourceRows.map(r => r.original)
        );

        const colors = [
            "#16877e",
            "#91a4b7",
            "#4b83ce",
            "#d7a143",
            "#476b8d"
        ];

        const chart = `
            <div class="ds-chart">
                ${sourceRows.map((r, i) => `
                    <div class="ds-chart-row">
                        <span class="ds-chart-label">
                            ${r.name}
                        </span>
                        <div class="ds-chart-track">
                            <div class="ds-segment"
                                 style="width:${r.original / max * 100}%;
                                        background:${colors[i]}">
                            </div>
                        </div>
                        <strong>${fmt(r.original)}</strong>
                    </div>
                `).join("")}
            </div>`;

        return kpis([
            kpi(
                "Originalių vaizdų apimtis",
                fmt(total),
                "Penki pagrindiniai šaltiniai"
            ),
            kpi(
                "V3 bendras registras",
                fmt(26241),
                "Unikalūs SHA256"
            ),
            kpi(
                "Duomenų šaltiniai",
                fmt(sourceRows.length),
                "Originalūs rinkiniai"
            ),
            kpi(
                "Rinkinių versijos",
                fmt(data.records.length),
                "Dokumentuotos archyve"
            )
        ]) +

        card(
            "Originalių duomenų šaltinių apimtis",
            "Pradinių vietinių rinkinių ir originalių archyvų vaizdų skaičiai",
            chart
        ) +

        card(
            "Duomenų šaltinių statistika",
            "Originalių rinkinių apimtis ir jų paskirtis tyrime",
            table(
                [
                    "Šaltinis",
                    "Originalūs vaizdai",
                    "Dalis",
                    "Panaudojimas ir ypatybės"
                ],
                [
                    ...sourceRows.map(r => [
                        `<strong>${r.name}</strong>`,
                        `<span class="ds-source-number">
                            ${fmt(r.original)}
                        </span>`,
                        (r.original / total * 100)
                            .toLocaleString("lt-LT", {
                                minimumFractionDigits: 2,
                                maximumFractionDigits: 2
                            }) + " %",
                        r.description
                    ]),
                    [
                        "<strong>Iš viso</strong>",
                        `<strong>${fmt(total)}</strong>`,
                        "<strong>100 %</strong>",
                        "Bendra penkių šaltinių apimtis"
                    ]
                ]
            )
        ) +

        note(
            "103 307 – originalių šaltinių vaizdų apimtis. " +
            "Tai nėra individualiai peržiūrėtų, mokymui panaudotų " +
            "ar tarpusavyje unikalių rentgenogramų skaičius."
        ) +

        card(
            "V3 duomenų registras",
            "Trijų šaltinių duomenų konsolidavimas pagal SHA256",
            table(
                ["Pagrindinis šaltinis", "Unikalūs registro SHA256"],
                [
                    ["MURA", fmt(15898)],
                    ["PediaSHF", fmt(10320)],
                    ["Mendeley", fmt(23)],
                    ["<strong>Iš viso</strong>", "<strong>26 241</strong>"]
                ]
            )
        ) +

        card(
            "Duomenų atranka ir apsauga",
            "V3 registre dokumentuoti tinkamumo ir persidengimo sprendimai",
            `<div class="ds-selection-grid">

                <div class="ds-selection-item">
                    <span>Bendras registras</span>
                    <strong>${fmt(26241)}</strong>
                    <small>Unikalūs SHA256</small>
                </div>

                <div class="ds-selection-item">
                    <span>Tinkamumo peržiūrai</span>
                    <strong>${fmt(25756)}</strong>
                    <small>Dar nepatvirtinti mokymui</small>
                </div>

                <div class="ds-selection-item blocked">
                    <span>Tikslūs sutapimai</span>
                    <strong>${fmt(329)}</strong>
                    <small>Užblokuoti įrašai</small>
                </div>

                <div class="ds-selection-item blocked">
                    <span>Pacientų sutapimai</span>
                    <strong>${fmt(156)}</strong>
                    <small>Užblokuoti įrašai</small>
                </div>

            </div>`
        ) +

        card(
            "Dokumentuotų eksperimentų manifestų auditas",
            "Tarpinė skirtingų vaizdų SHA256 statistika",
            table(
                ["Šaltinis", "Skirtingi SHA256"],
                [
                    ...sourceRows.map(r => [
                        r.name,
                        fmt(r.manifest)
                    ]),
                    ["Nenustatytas šaltinis", fmt(106)],
                    [
                        "<strong>Iš viso</strong>",
                        "<strong>6 761</strong>"
                    ]
                ]
            ) +

            `<div class="ds-audit-summary">
                <span>Rasti manifestai: <b>56</b></span>
                <span>Įtraukti: <b>28</b></span>
                <span>Neįtraukti: <b>28</b></span>
            </div>`
        ) +

        note(
            "Manifestų auditas yra tarpinis. Skirtingos vaizdų " +
            "transformacijos gali turėti skirtingus SHA256. " +
            "Bendras visų faktiškai panaudotų originalių " +
            "rentgenogramų skaičius dar nepatvirtintas."
        ) +

        note(
            "Roboflow naudojamas duomenų anotavimui ir paruošimui. " +
            "Jis nėra papildomas originalių rentgenogramų šaltinis."
        );
    }

    function classDistribution() {
        const s = data.distributions
            .classification_v5_refined.statistics;

        return card(
            "Classification V5 – klasių pasiskirstymas",
            "Patikslinto rinkinio mokymo ir validavimo duomenys",
            table(
                ["Poaibis", "Be lūžio", "Su lūžiu", "Iš viso"],
                [
                    ["Mokymas", fmt(s.train_classes["0"]),
                        fmt(s.train_classes["1"]), fmt(s.train)],
                    ["Validavimas", fmt(s.valid_classes["0"]),
                        fmt(s.valid_classes["1"]), fmt(s.valid)]
                ]
            )
        );
    }

    function detectionDistribution() {
        const s = data.distributions.detection_v5.statistics.stats;

        return kpis([
            kpi("TRAIN", fmt(s.train_total), "Rentgenogramos"),
            kpi("Su lūžiu", fmt(s.train_positive), "TRAIN"),
            kpi("Be lūžio", fmt(s.train_negative), "TRAIN"),
            kpi("Lūžių BBox", fmt(s.train_boxes), "TRAIN anotacijos")
        ]) +
        card(
            "Detection V5 – rinkinio sudėtis",
            "Vaizdų ir lūžių lokalizavimo anotacijų skaičiai",
            table(
                ["Poaibis", "Be lūžio", "Su lūžiu", "BBox", "Iš viso"],
                [
                    ["Mokymas", fmt(s.train_negative), fmt(s.train_positive),
                        fmt(s.train_boxes), fmt(s.train_total)],
                    ["Validavimas", fmt(s.val_negative), fmt(s.val_positive),
                        fmt(s.val_boxes), fmt(s.val_total)],
                    ["Testavimas", fmt(s.test_negative), fmt(s.test_positive),
                        fmt(s.test_boxes), fmt(s.test_total)]
                ]
            )
        );
    }

    function componentPage(component, title) {
        const rows = records(component);

        let extra = "";

        if (component === "CLASSIFICATION")
            extra = classDistribution();

        if (component === "DETECTION")
            extra = detectionDistribution();

        if (component === "ANATOMY")
            extra = note(
                "Lentelėje pateikti paruoštų rinkinių dydžiai. Konkrečių modelių mokymui naudoti poaibiai gali būti mažesni."
            );

        return card(
            title + " rinkinių evoliucija",
            "Dokumentuotų rinkinių versijų apimties palyginimas",
            evolutionChart(rows)
        ) +
        card(
            "Išsami rinkinių statistika",
            "Mokymo, validavimo ir testavimo poaibiai",
            evolutionTable(rows)
        ) + extra;
    }

    function annotations() {
        const a = data.annotations;
        const r = data.roboflow.statistics;

        return kpis([
            kpi("Roboflow anatomija", fmt(a.mura_roboflow.unique_sha256), "Unikalūs SHA256"),
            kpi("Mendeley BBox", fmt(a.mendeley_bbox.records), "Registro įrašai"),
            kpi("MURA lūžiai", fmt(a.mura_fracture.records), "Registro įrašai"),
            kpi("PediaSHF anatomija", fmt(a.pedia_anatomy.records), "Registro įrašai")
        ]) +
        card(
            "Anotavimo metodai",
            "Skirtingoms neuroninių tinklų užduotims paruošti duomenys",
            table(
                ["Užduotis", "Anotacija", "Paskirtis"],
                [
                    ["Klasifikavimas", "Klasės žyma", "Lūžis / nėra lūžio"],
                    ["Detekcija", "Bounding Box", "Lūžio srities lokalizavimas"],
                    ["Segmentavimas", "Poligonai ir kaukės", "Anatominių zonų išskyrimas"]
                ]
            )
        ) +
        card(
            "Roboflow anatomijos segmentavimas",
            "Anatominių poligonų statistika",
            table(
                ["Anatominė zona", "Poligonų skaičius"],
                [
                    ["Proksimalinė dalis", fmt(a.mura_roboflow.proximal_polygons)],
                    ["Diafizė", fmt(a.mura_roboflow.shaft_polygons)],
                    ["Distalinė dalis", fmt(a.mura_roboflow.distal_polygons)],
                    ["<strong>Iš viso</strong>", fmt(a.mura_roboflow.polygon_count)]
                ]
            )
        ) +
        card(
            "Papildomas Roboflow TEST50",
            "Anatomijos segmentavimo vertinimui paruoštas rinkinys",
            kpis([
                kpi("Rentgenogramos", fmt(r.images), "TEST50"),
                kpi("Pacientai", fmt(r.unique_patients), "Unikalūs pacientai")
            ]) +
            note("Rinkinys nenaudojamas naujam mokymui ar hiperparametrų parinkimui. Nustatytas istorinis V3 modelių sąlytis su šiais duomenimis.")
        );
    }

    function testing() {
        const rows = data.records.filter(r => r.test > 0);

        return card(
            "Modelių testavimo rinkiniai",
            "Atskirose rinkinių versijose dokumentuoti testavimo poaibiai",
            evolutionTable(rows)
        ) +
        card(
            "Integruoto metodo testavimas",
            "Full Fusion V6 vertinimo populiacijų struktūra",
            table(
                ["Rinkinys", "Paskirtis"],
                [
                    ["TEST212", "Pagrindinis integruoto metodo vertinimas"],
                    ["TEST289", "Papildomas tiriamasis vertinimas"],
                    ["TEST501", "TEST212 ir TEST289 junginys"],
                    ["TEST515", "Retrospektyvus vertinimas"],
                    ["TEST514", "TEST515 jautrumo analizės poaibis"],
                    ["TEST1016", "Bendra aprašomoji vertinimo populiacija"],
                    ["TEST1015", "Bendros populiacijos jautrumo analizė"]
                ]
            )
        ) +
        note("Sujungti testavimo rinkiniai nėra papildomi nepriklausomi eksperimentai. Jų vaizdų skaičiai nesumuojami kaip atskiri unikalūs duomenys.");
    }

    function quality() {
        return card(
            "Duomenų kokybė ir nepriklausomumas",
            "Tyrime taikytos duomenų kontrolės procedūros",
            table(
                ["Patikros metodas", "Paskirtis"],
                [
                    ["SHA256", "Tikslių vaizdų dublikatų identifikavimas"],
                    ["pHash ir dHash", "Vizualiai panašių vaizdų paieška"],
                    ["Pacientų identifikatoriai", "Pacientų persidengimo tikrinimas"],
                    ["Anotacijų auditas", "BBox ir anatominių kaukių kokybės kontrolė"],
                    ["Duomenų kilmės registrai", "Rinkinių ir anotacijų atsekamumas"],
                    ["Medicininės konsultacijos", "Gydytojos indėlis į tyrimą"]
                ]
            )
        ) +
        note("Tikslių dublikatų nebuvimas savaime neįrodo visiško pacientų ar duomenų nepriklausomumo.");
    }

    function renderTab(tab) {
        switch (tab) {
            case "sources": return sources();
            case "classification":
                return componentPage("CLASSIFICATION", "Klasifikavimo");
            case "detection":
                return componentPage("DETECTION", "Detekcijos");
            case "anatomy":
                return componentPage("ANATOMY", "Segmentavimo");
            case "annotations": return annotations();
            case "testing": return testing();
            case "quality": return quality();
            default: return overview();
        }
    }

    window.ResearchDatasets = {
        async mount(container) {
            await loadData();

            container.innerHTML = `
                <div class="ds-root">
                    <div class="ds-intro">
                        <span class="ds-eyebrow">DUOMENŲ METODIKA</span>
                        <h2>Duomenų rinkiniai ir jų paruošimas</h2>
                        <p>
                            Rentgenogramų šaltiniai, anotacijos,
                            rinkinių evoliucija ir kokybės kontrolė.
                        </p>
                    </div>
                    <div class="ds-tabs" role="tablist">
                        ${tabs.map(([id, label], i) => `
                            <button type="button"
                                    role="tab"
                                    aria-selected="${i === 0}"
                                    data-ds-tab="${id}"
                                    class="${i === 0 ? "active" : ""}">
                                ${label}
                            </button>
                        `).join("")}
                    </div>
                    <div class="ds-content">${overview()}</div>
                </div>`;

            const content = container.querySelector(".ds-content");
            const buttons = container.querySelectorAll("[data-ds-tab]");

            buttons.forEach(button => {
                button.addEventListener("click", () => {
                    buttons.forEach(b => {
                        b.classList.remove("active");
                        b.setAttribute("aria-selected", "false");
                    });

                    button.classList.add("active");
                    button.setAttribute("aria-selected", "true");

                    content.innerHTML = renderTab(button.dataset.dsTab);
                });
            });
        }
    };
})();

