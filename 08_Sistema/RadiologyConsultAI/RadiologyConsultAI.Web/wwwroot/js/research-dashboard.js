(() => {
    "use strict";

    const root = document.getElementById("researchDashboard");
    if (!root) return;

    const base = root.dataset.base;
    const content = document.getElementById("rdContent");
    const selector = document.getElementById("rdDataset");

    let manifest;
    let diagnostic = [];
    let currentSection = "overview";
    let renderVersion = 0;

    const cache = new Map();

    const sections = {
        overview: "Tyrimo apžvalga",
        datasets: "Duomenų rinkiniai",
        methods: "Metodai ir ansambliai",
        classifiers: "Klasifikavimo modeliai",
        detectors: "Lūžių detekcija",
        anatomy: "Anatomijos segmentavimas",
        gradcam: "Grad-CAM lokalizacija",
        fusion: "Full Fusion V6",
        testing: "Galutinis testavimas",
        comparison: "Ankstesnio ir naujo metodo palyginimas",
        errors: "Klaidų analizė",
        limitations: "Tyrimo apribojimai"
    };

    const notes = {
        TEST212: "Pagrindinis testavimo rinkinys – 106 lūžio ir 106 be lūžio vaizdų.",
        TEST289: "Papildomas eksploracinis testavimas. Rezultatai priklauso nuo duomenų šaltinių.",
        TEST501: "Sujungtas TEST212 ir TEST289 rinkinys. Tai nėra papildomas nepriklausomas testas.",
        TEST515: "Retrospektyvus vertinimas. Visiškas duomenų nepriklausomumas nepatvirtintas.",
        TEST514: "TEST515 jautrumo analizės poaibis, pašalinus vieną vaizdą.",
        TEST1016: "Sujungti TEST212, TEST289 ir TEST515 rezultatai. Tai nėra ketvirtas nepriklausomas testas.",
        TEST1015: "Sujungtų rezultatų jautrumo analizė, naudojant TEST514 vietoje TEST515."
    };

    const labels = {
        dataset: "Rinkinys",
        group: "Grupė",
        model: "Modelis",
        method: "Metodas",
        n: "Vaizdai",
        positive: "Su lūžiu",
        negative: "Be lūžio",
        accuracy: "Tikslumas",
        sensitivity: "Jautrumas",
        specificity: "Specifiškumas",
        precision: "Preciziškumas",
        f1: "F1",
        balanced_accuracy: "Subalansuotas tikslumas",
        roc_auc: "ROC-AUC",
        average_precision: "AP",
        brier_score: "Brier",
        mean_top1_iou: "Vidutinis Top-1 IoU",
        top1_hit50: "Top-1 IoU ≥ 0,5",
        top3_hit50: "Top-3 IoU ≥ 0,5",
        top5_hit50: "Top-5 IoU ≥ 0,5",
        top1_hit: "Top-1",
        top3_hit: "Top-3",
        top5_hit: "Top-5",
        pixel_ap: "Pixel AP"
    };

    const percentageFields = new Set([
        "accuracy", "sensitivity", "specificity", "precision",
        "f1", "balanced_accuracy", "top1_hit", "top3_hit",
        "top5_hit", "top1_hit50", "top3_hit50", "top5_hit50",
        "top1_hit75", "oracle_hit50"
    ]);

    const esc = value => String(value ?? "—")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#39;");

    const pct = value => value == null ? "—" :
        Number(value).toLocaleString("lt-LT", {
            style: "percent",
            minimumFractionDigits: 2,
            maximumFractionDigits: 2
        });

    const decimal = value => value == null ? "—" :
        Number(value).toLocaleString("lt-LT", {
            maximumFractionDigits: 4
        });

    const width = value => Math.max(0,
        Math.min(100, Number(value || 0) * 100));

    function format(key, value) {
        if (value == null) return "—";
        if (typeof value !== "number") return esc(value);
        return percentageFields.has(key) ? pct(value) : decimal(value);
    }

    async function getJson(path) {
        const response = await fetch(base + path);
        if (!response.ok) throw new Error(`Nepavyko įkelti ${path}`);
        return response.json();
    }

    async function tableData(id) {
        if (!cache.has(id)) {
            const entry = manifest.tables.find(t => t.id === id);
            if (!entry) throw new Error(`Lentelė nerasta: ${id}`);
            cache.set(id, await getJson(entry.json));
        }
        return cache.get(id);
    }

    function selected() {
        return diagnostic.find(d => d.dataset === selector.value);
    }

    function updateHeader() {

        const isTesting = currentSection === "testing";

        const filterGroup = selector.closest(".rd-select-group");
        const datasetNote = document.getElementById("rdDatasetNote");

        if (filterGroup) {
            filterGroup.hidden = !isTesting;
        }

        if (datasetNote) {
            datasetNote.hidden = !isTesting;
        }

        const contexts = {

            overview: [
                ["5", "Duomenų šaltiniai"],
                ["10", "Neuroninių tinklų architektūros"],
                ["32", "Dokumentuoti metodų variantai"],
                ["16", "V6 modelių egzemplioriai"]
            ],

            datasets: [
                ["103 307", "Originalūs vaizdų failai"],
                ["27", "Duomenų rinkinių versijos"],
                ["5", "Duomenų šaltiniai"],
                ["298", "Roboflow MURA vaizdai"]
            ],

            methods: [
                ["32", "Dokumentuoti metodų variantai"],
                ["10", "Neuroninių tinklų architektūros"],
                ["24", "Komponentų metodai"],
                ["8", "Zonų nustatymo algoritmai"]
            ],

            classifiers: [
                ["5", "Klasifikavimo architektūros"],
                ["8", "V6 klasifikatoriai"],
                ["7", "Dokumentuoti metodai"],
                ["0,56", "V6 sprendimo slenkstis"]
            ],

            detectors: [
                ["4", "Detekcijos architektūros"],
                ["5", "Derinimo metodai"],
                ["4", "V6 detektoriai"],
                ["HYBRID", "Pasirinktas derinimas"]
            ],

            anatomy: [
                ["1", "Segmentavimo architektūra"],
                ["5", "Derinimo metodai"],
                ["3", "V6 segmentavimo modeliai"],
                ["MIX_E", "Pasirinktas metodas"]
            ],

            gradcam: [
                ["7", "Dokumentuoti CAM metodai"],
                ["CAM_A", "Pasirinktas metodas"],
                ["1", "V6 CAM modelis"],
                ["DenseNet161", "V6 CAM architektūra"]
            ],

            fusion: [
                ["16", "Modelių egzemplioriai"],
                ["4", "DI komponentai"],
                ["8", "Zonų nustatymo algoritmai"],
                ["Z08", "Pasirinktas zonų metodas"]
            ],

            comparison: [
                ["V2 → V6", "Tyrimo evoliucija"],
                ["117", "Bendri vaizdai"],
                ["106", "Bendri lūžio vaizdai"],
                ["11", "Bendri vaizdai be lūžio"]
            ],

            errors: [
                ["1 016", "Jungtinė TEST imtis"],
                ["183", "Klasifikavimo klaidos"],
                ["66", "Neaptikti lūžiai (FN)"],
                ["117", "Klaidingi aptikimai (FP)"]
            ],

            limitations: [
                ["V6", "Tyrimo prototipas"],
                ["Neatlikta", "Klinikinė validacija"],
                ["Ribotas", "Nepriklausomumo patvirtinimas"],
                ["Būtina", "Gydytojo peržiūra"]
            ]
        };

        const ids = [
            "rdHeroPrimary",
            "rdHeroN",
            "rdHeroAccuracy",
            "rdHeroAuc"
        ];

        function setHero(items) {

            ids.forEach((id, index) => {

                const element = document.getElementById(id);

                if (!element || !items[index]) return;

                const [value, title] = items[index];

                element.textContent = value;

                const label = element.parentElement
                    ?.querySelector("span");

                if (label) {
                    label.textContent = title;
                }
            });
        }

        if (!isTesting) {

            setHero(
                contexts[currentSection] || contexts.overview
            );

            return;
        }

        const d = selected();

        if (!d) return;

        setHero([
            [decimal(d.n), "Pasirinkto TEST vaizdai"],
            [pct(d.accuracy), "Klasifikavimo tikslumas"],
            [pct(d.sensitivity), "Jautrumas"],
            [decimal(d.roc_auc), "ROC-AUC"]
        ]);

        if (datasetNote) {
            datasetNote.textContent =
                notes[d.dataset] || d.dataset;
        }
    }

    function card(title, html) {
        return `<section class="rd-card"><h3>${esc(title)}</h3>${html}</section>`;
    }

    function kpi(label, value, progress) {
        return `<div class="rd-kpi">
            <small>${esc(label)}</small>
            <strong>${esc(value)}</strong>
            ${progress == null ? "" :
                `<div class="rd-progress"><i style="width:${width(progress)}%"></i></div>`}
        </div>`;
    }

    function matrix(d) {
        const cell = (value, label, correct) =>
            `<div class="rd-matrix-cell ${correct ? "rd-correct" : "rd-error"}">
                <strong>${esc(value)}</strong><small>${label}</small>
            </div>`;

        return card("Klaidų matrica", `
            <div class="rd-matrix">
                <div></div>
                <div class="rd-matrix-label">DI: be lūžio</div>
                <div class="rd-matrix-label">DI: lūžis</div>
                <div class="rd-matrix-label">Faktiškai be lūžio</div>
                ${cell(d.tn, "TN", true)}
                ${cell(d.fp, "FP", false)}
                <div class="rd-matrix-label">Faktiškai lūžis</div>
                ${cell(d.fn, "FN", false)}
                ${cell(d.tp, "TP", true)}
            </div>`);
    }

    function bars(d) {
        return card("Diagnostinės metrikos",
            ["accuracy", "sensitivity", "specificity", "precision", "f1"]
            .map(key => `<div class="rd-bar-row">
                <span>${labels[key]}</span>
                <div class="rd-bar-track">
                    <i style="width:${width(d[key])}%"></i>
                </div>
                <strong>${pct(d[key])}</strong>
            </div>`).join(""));
    }

    function researchOverview() {

        const stages = [
            ["01", "Pradinis tyrimas",
                "DenseNet161, Grad-CAM, YOLO ir Faster R-CNN. Pradinės klasifikavimo bei lokalizavimo metodikos formavimas."],

            ["02", "V2",
                "Duomenų rinkinių valymas, anatominių zonų segmentavimas ir integruoto sprendimo kūrimas."],

            ["03", "V3",
                "Nepriklausomo tyrimo plėtra ir DenseNet161 mokymo strategijų analizė."],

            ["04", "V4",
                "Heterogeninių klasifikatorių ir skirtingų detekcijos architektūrų eksperimentai."],

            ["05", "V5",
                "Duomenų rinkinių išplėtimas, modelių mokymas ir anatomijos segmentavimo tobulinimas."],

            ["06", "Full Fusion V6",
                "Komponentų ansambliai, Grad-CAM metodų derinimas ir integruotas galutinis vertinimas."]
        ];

        const workflow = [
            ["Duomenų surinkimas",
                "Penki originalūs duomenų šaltiniai."],

            ["Atranka ir anotavimas",
                "Vaizdų tinkamumo, anotacijų ir anatominių zonų analizė."],

            ["Duomenų auditas",
                "SHA256 dublių ir pacientų sutapimų patikros."],

            ["Modelių mokymas",
                "Individualių architektūrų ir hiperparametrų eksperimentai."],

            ["Metodų derinimas",
                "Klasifikavimo, detekcijos, anatomijos ir CAM ansambliai."],

            ["Galutinis vertinimas",
                "Fiksuotos konfigūracijos testavimas ir klaidų analizė."]
        ];

        const roles = {
            TEST212: "Pagrindinis vertinimas",
            TEST289: "Papildomas tiriamasis vertinimas",
            TEST515: "Retrospektyvus vertinimas",
            TEST1016: "Jungtinis aprašomasis vertinimas"
        };

        const testIds = [
            "TEST212",
            "TEST289",
            "TEST515",
            "TEST1016"
        ];

        const results = testIds
            .map(id => diagnostic.find(d => d.dataset === id))
            .filter(Boolean);

        const comparisons = [
            ["Dvejetainės klasifikacijos tikslumas",
                "79,49 %", "71,79 %", "−7,69", false],

            ["Galutinės keturių klasių klasifikacijos tikslumas",
                "52,14 %", "64,10 %", "+11,97", true],

            ["Teisinga zona visoje lūžių imtyje",
                "47,17 %", "60,38 %", "+13,21", true],

            ["Zonos tikslumas tarp teisingai aptiktų lūžių",
                "60,98 %", "87,67 %", "+26,70", true]
        ];

        return `
        <div class="ro-root">

            <section class="ro-intro">
                <span class="ro-eyebrow">
                    MAGISTRINIS TYRIMAS
                </span>

                <h3>
                    Žastikaulio lūžių klasifikavimas
                    rentgenogramose taikant neuroninių
                    tinklų metodus
                </h3>

                <p>
                    Tyrimo tikslas – sukurti ir eksperimentiškai
                    įvertinti integruotą žastikaulio lūžių
                    klasifikavimo, lokalizavimo ir anatominės
                    zonos nustatymo metodą.
                </p>

                <div class="ro-tags">
                    <span>Deep Learning</span>
                    <span>Computer Vision</span>
                    <span>Explainable AI</span>
                    <span>Modelių ansambliai</span>
                </div>
            </section>

            ${card("Tyrimo mastas", `
                <div class="ro-stat-grid">

                    ${kpi("Originalūs vaizdų failai", "103 307")}
                    ${kpi("Duomenų šaltiniai", "5")}
                    ${kpi("Duomenų rinkinių versijos", "27")}
                    ${kpi("Neuroninių tinklų architektūros", "10")}
                    ${kpi("Mokymo konfigūracijų įrašai", "120")}
                    ${kpi("Unikalios konfigūracijų SHA256", "114")}
                    ${kpi("Komponentų metodai", "24")}
                    ${kpi("Zonų nustatymo algoritmai", "8")}

                </div>

                <p class="ro-note">
                    Originalių vaizdų failų skaičius apibūdina
                    šaltinių apimtį, o ne faktiškai mokymui
                    panaudotų unikalių vaizdų skaičių.
                    Konfigūracijų įrašai nėra atskirų
                    užbaigtų mokymų skaičius.
                </p>
            `)}

            ${card("Tyrimo evoliucija", `
                <div class="ro-timeline">

                    ${stages.map(s => `
                        <div class="ro-stage">
                            <div class="ro-stage-number">
                                ${esc(s[0])}
                            </div>
                            <div>
                                <h4>${esc(s[1])}</h4>
                                <p>${esc(s[2])}</p>
                            </div>
                        </div>
                    `).join("")}

                </div>
            `)}

            ${card("Tyrimo metodika", `
                <div class="ro-workflow">

                    ${workflow.map((s, i) => `
                        <div class="ro-workflow-step">
                            <span>${String(i+1).padStart(2,"0")}</span>
                            <h4>${esc(s[0])}</h4>
                            <p>${esc(s[1])}</p>
                        </div>
                    `).join("")}

                </div>
            `)}

            ${architecture()}

            ${card("Galutinio metodo diagnostikos rezultatai", `

                <p class="ro-muted">
                    Visiems rinkiniams taikoma fiksuota
                    Full Fusion V6 konfigūracija ir
                    0,56 klasifikavimo slenkstis.
                </p>

                <div class="ro-table-wrap">
                    <table class="ro-table">
                        <thead>
                            <tr>
                                <th>Rinkinys</th>
                                <th>Vaizdai</th>
                                <th>Tikslumas</th>
                                <th>Jautrumas</th>
                                <th>Specifiškumas</th>
                                <th>F1</th>
                                <th>ROC-AUC</th>
                            </tr>
                        </thead>

                        <tbody>
                            ${results.map(d => `
                                <tr>
                                    <td>
                                        <strong>${esc(d.dataset)}</strong>
                                        <small>${esc(roles[d.dataset])}</small>
                                    </td>
                                    <td>${decimal(d.n)}</td>
                                    <td>${pct(d.accuracy)}</td>
                                    <td>${pct(d.sensitivity)}</td>
                                    <td>${pct(d.specificity)}</td>
                                    <td>${pct(d.f1)}</td>
                                    <td>${decimal(d.roc_auc)}</td>
                                </tr>
                            `).join("")}
                        </tbody>
                    </table>
                </div>

                <p class="ro-note">
                    TEST1016 jungia TEST212, TEST289 ir TEST515.
                    Tai nėra ketvirtas nepriklausomas eksperimentas.
                    Rezultatų skirtumus būtina interpretuoti
                    atsižvelgiant į rinkinių sudėtį ir kilmę.
                </p>
            `)}

            ${card("Ankstesnio ir naujojo metodo palyginimas", `

                <div class="ro-comparison-heading">
                    <div>
                        <strong>117</strong>
                        <span>Bendrų vaizdų</span>
                    </div>
                    <div>
                        <strong>106</strong>
                        <span>Vaizdai su lūžiu</span>
                    </div>
                    <div>
                        <strong>11</strong>
                        <span>Vaizdų be lūžio</span>
                    </div>
                </div>

                <div class="ro-table-wrap">
                    <table class="ro-table">
                        <thead>
                            <tr>
                                <th>Vertinimo rodiklis</th>
                                <th>V2</th>
                                <th>V6</th>
                                <th>Pokytis (p. p.)</th>
                            </tr>
                        </thead>

                        <tbody>
                            ${comparisons.map(r => `
                                <tr>
                                    <td>${esc(r[0])}</td>
                                    <td>${esc(r[1])}</td>
                                    <td>${esc(r[2])}</td>
                                    <td>
                                        <span class="ro-change ${r[4] ? "positive" : "negative"}">
                                            ${esc(r[3])}
                                        </span>
                                    </td>
                                </tr>
                            `).join("")}
                        </tbody>
                    </table>
                </div>

                <p class="ro-note">
                    Bendroje imtyje naujasis metodas pagerino
                    galutinį anatominės zonos nustatymą,
                    tačiau dvejetainės klasifikacijos tikslumas
                    sumažėjo. Šie rezultatai nepatvirtina
                    visapusiško V6 pranašumo.
                </p>
            `)}

            ${card("Pagrindinis tyrimo indėlis", `

                <div class="ro-contributions">

                    <div>
                        <h4>Heterogeniniai ansambliai</h4>
                        <p>
                            Skirtingų neuroninių tinklų
                            architektūrų ir jų prognozių
                            derinimo tyrimas.
                        </p>
                    </div>

                    <div>
                        <h4>Anatomija pagrįsta lokalizacija</h4>
                        <p>
                            Detekcijos regionų, Grad-CAM
                            aktyvacijos žemėlapių ir anatominių
                            kaukių panaudojimas.
                        </p>
                    </div>

                    <div>
                        <h4>Integruotas sprendimas</h4>
                        <p>
                            Klasifikavimo, lokalizavimo ir
                            anatominės zonos nustatymo
                            sujungimas į bendrą metodą.
                        </p>
                    </div>

                    <div>
                        <h4>Programinės sistemos prototipas</h4>
                        <p>
                            Sukurto metodo integravimas į
                            RadiologyConsultAI sistemą,
                            skirtą gydytojo sprendimui papildyti.
                        </p>
                    </div>

                </div>
            `)}

            <div class="rd-warning">
                <strong>Tyrimo apribojimai</strong>
                <p>
                    Klinikinė validacija neatlikta.
                    Visų vertinimo rinkinių nepriklausomumas
                    nėra visiškai patvirtintas.
                    Nustatyti rezultatų skirtumai tarp
                    duomenų šaltinių.
                    Sistema yra mokslinio tyrimo prototipas,
                    o jos išvestis turi būti vertinama gydytojo.
                </p>
            </div>

        </div>`;
    }

    function overview() {
        const d = selected();

        return `<div class="rd-kpis">
            ${kpi("Tikslumas", pct(d.accuracy), d.accuracy)}
            ${kpi("Jautrumas", pct(d.sensitivity), d.sensitivity)}
            ${kpi("Specifiškumas", pct(d.specificity), d.specificity)}
            ${kpi("Preciziškumas", pct(d.precision), d.precision)}
            ${kpi("F1", pct(d.f1), d.f1)}
            ${kpi("ROC-AUC", decimal(d.roc_auc), d.roc_auc)}
        </div>
        <div class="rd-grid">${matrix(d)}${bars(d)}</div>
        ${architecture()}
        ${card("Vertinimo principas", `
            <p>Visiems galutinio diagnostinio vertinimo rinkiniams taikoma
            fiksuota Full Fusion V6 konfigūracija ir 0,56 klasifikavimo
            slenkstis. Detektoriai ir Grad-CAM automatiškai nekeičia
            klasifikatorių ansamblio sprendimo dėl lūžio.</p>`)}
        <div class="rd-warning">
            Eksperimentiniai rezultatai nėra klinikinio veiksmingumo
            patvirtinimas. Klinikinė validacija neatlikta.
        </div>`;
    }

    function architecture() {
        const nodes = [
            [8, "Klasifikatoriai", "MIX_B"],
            [4, "Detektoriai", "MIX_FULL_HYBRID"],
            [3, "Segmentavimas", "MIX_E"],
            [1, "Grad-CAM modelis", "CAM_A"]
        ];

        return card("Integruoto metodo architektūra", `
            <div class="rd-architecture">
                ${nodes.map(n => `<div class="rd-node">
                    <strong>${n[0]}</strong>${n[1]}
                    <small>${n[2]}</small>
                </div>`).join("")}
            </div>
            <div class="rd-fusion-node">
                FULL FUSION V6.0 · Z08_FULL_EQUAL
            </div>
            <p style="margin-top:12px">
                Klasifikavimo sprendimas, kandidatinės srities lokalizacija
                ir anatominės zonos nustatymas.
            </p>`);
    }

    function gallery(groups) {
        const figures = (manifest.figures || [])
            .filter(f => groups.includes(f.group));

        if (!figures.length) return "";

        return `<section class="rd-card">
            <h3>Mokslinių grafikų galerija</h3>
            <p>Paspauskite grafiką, kad jį padidintumėte.
            </p>
            <div class="rd-gallery">
                ${figures.map(f => `<article class="rd-figure">
                    <button type="button"
                        data-image="${esc(f.path)}"
                        data-title="${esc(f.filename)}">
                        <img loading="lazy"
                             src="${esc(base + f.path)}"
                             alt="${esc(f.filename)}">
                    </button>
                    <div class="rd-figure-caption">
                        ${esc(f.filename.replace(/\.png$/, "").replaceAll("_", " "))}
                    </div>
                </article>`).join("")}
            </div>
        </section>`;
    }

    async function table(id, title, preferredColumns = []) {

        try {
            await window.ResearchInfo.prepare();
        } catch (error) {
            console.warn("Method information unavailable:", error);
        }
        const rows = await tableData(id);
        const entry = manifest.tables.find(t => t.id === id);

        const columns = preferredColumns.length
            ? preferredColumns.filter(c => entry.columns.includes(c))
            : entry.columns;

        return `<section class="rd-card rd-data-table"
                         data-table="${esc(id)}"
                         data-columns="${esc(JSON.stringify(columns))}">
            <h3>${esc(title)}</h3>
            <div class="rd-table-tools">
                <input type="search" class="rd-search"
                       placeholder="Ieškoti lentelėje..." aria-label="Ieškoti lentelėje">
                <select class="rd-filter" aria-label="Filtruoti grupę"></select>
                <a class="rd-download" href="${esc(base + entry.csv)}"
                   download>Atsisiųsti CSV</a>
                <span class="rd-row-count"></span>
            </div>
            <div class="rd-table-wrap">
                <table>
                    <thead><tr>${columns.map(c =>
                        `<th data-sort="${esc(c)}" scope="col">${esc(labels[c] || c)} ↕ ${window.ResearchInfo.metricButton(c)}</th>`
                    ).join("")}</tr></thead>
                    <tbody></tbody>
                </table>
            </div>
        </section>`;
    }

    function activateTables() {
        content.querySelectorAll(".rd-data-table").forEach(panel => {
            const rows = cache.get(panel.dataset.table) || [];
            const columns = JSON.parse(panel.dataset.columns);
            const filter = panel.querySelector(".rd-filter");
            const search = panel.querySelector(".rd-search");

            const groupKey = ["dataset", "group", "cohort", "family"]
                .find(k => rows.some(r => r[k] != null));

            let sortKey = null;
            let descending = true;

            filter.innerHTML = '<option value="">Visos grupės</option>';

            if (groupKey) {
                [...new Set(rows.map(r => r[groupKey]).filter(v => v != null))]
                    .sort()
                    .forEach(value => {
                        const option = document.createElement("option");
                        option.value = value;
                        option.textContent = value;
                        filter.appendChild(option);
                    });

                if (
                    currentSection === "testing" &&
                    groupKey === "dataset" &&
                    [...filter.options].some(o => o.value === selector.value)
                ) {
                    filter.value = selector.value;
                }
            } else {
                filter.hidden = true;
            }

            function draw() {
                const query = search.value.toLowerCase().trim();

                let filtered = rows.filter(r =>
                    (!filter.value || String(r[groupKey]) === filter.value) &&
                    (!query || Object.values(r).some(v =>
                        String(v ?? "").toLowerCase().includes(query))));

                if (sortKey) {
                    filtered.sort((a, b) => {
                        const x = a[sortKey], y = b[sortKey];
                        if (x == null) return y == null ? 0 : 1;
                        if (y == null) return -1;

                        const cmp = typeof x === "number" && typeof y === "number"
                            ? x - y
                            : String(x).localeCompare(String(y), "lt");

                        return descending ? -cmp : cmp;
                    });
                }

                panel.querySelector("tbody").innerHTML =
                    filtered.map(row => `<tr>${columns.map(c =>
                        `<td>${format(c, row[c])}${window.ResearchInfo.methodButton(panel.dataset.table, c, row[c])}</td>`
                    ).join("")}</tr>`).join("");

                panel.querySelector(".rd-row-count").textContent =
                    `${filtered.length} / ${rows.length}`;
            }

            search.addEventListener("input", draw);
            filter.addEventListener("change", draw);

            panel.querySelectorAll("th[data-sort]").forEach(th => {
                th.tabIndex = 0;

                const sort = () => {
                    const key = th.dataset.sort;
                    descending = sortKey === key ? !descending : true;
                    sortKey = key;
                    draw();
                };

                th.addEventListener("click", event => {
                    if (event.target.closest(".ri-button")) return;
                    sort();
                });
                th.addEventListener("keydown", event => {
                    if (event.target !== th) return;
                    if (event.key === "Enter" || event.key === " ") {
                        event.preventDefault();
                        sort();
                    }
                });
            });

            draw();
        });
    }

    async function render() {
        const version = ++renderVersion;
        const section = currentSection;

        document.getElementById("rdSectionTitle").textContent = sections[section];

        updateHeader();

        content.textContent = "Įkeliami rezultatai...";

        let html = "";

        try {
            switch (section) {

                case "overview":
                    html = researchOverview();
                    break;

                case "datasets": {
                    const host = document.createElement("div");

                    await window.ResearchDatasets.mount(host);

                    if (version !== renderVersion) return;

                    content.replaceChildren(host);
                    return;
                }

                case "methods": {
                    const host = document.createElement("div");

                    await window.ResearchMethods.mount(host);

                    if (version !== renderVersion) return;

                    content.replaceChildren(host);
                    return;
                }

                case "classifiers":
                    html = await table("classifiers", "Klasifikatorių palyginimas",
                        ["group", "model", "n", "threshold", "accuracy",
                         "sensitivity", "specificity", "f1", "roc_auc",
                         "average_precision", "brier_score"])
                        + await table("classifier_versions", "V4 ir V5 palyginimas")
                        + await table("classifier_zones", "Rezultatai pagal anatomines zonas")
                        + gallery(["02_Classifier"]);
                    break;

                case "detectors":
                    html = card("Detekcijos vertinimas", `
                        <p>Detektorių lokalizacijos rezultatai vertinami
                        atskirai nuo galutinio klasifikavimo sprendimo.
                        POOLED804 nėra tas pats vertinimo rinkinys kaip TEST1016.</p>`)
                        + await table("detectors", "Detektorių ir MIX metodų rezultatai",
                            ["dataset", "method", "images", "mAP50", "mAP75",
                             "mAP50_95", "mean_top1_iou", "top1_hit50",
                             "top3_hit50", "top5_hit50"])
                        + await table("detector_ablation", "Komponentų indėlio analizė")
                        + gallery(["03_Detector"]);
                    break;

                case "anatomy":
                    html = await table("anatomy_methods", "Segmentavimo metodų palyginimas")
                        + gallery(["05_Anatomy"]);
                    break;

                case "gradcam":
                    html = await table("gradcam", "Grad-CAM metodų palyginimas",
                        ["dataset", "method", "family", "images",
                         "top1_hit", "top1_hit_valid_n", "top3_hit",
                         "top5_hit", "pixel_ap", "pixel_ap_valid_n"])
                        + await table("anatomy_ablation", "Anatominių apribojimų indėlis")
                        + await table("gradcam_anatomy", "Anatomijos apribojimų palyginimas")
                        + gallery(["04_GradCAM"]);
                    break;

                case "fusion":
                    html = architecture()
                        + await table("zone_methods", "Anatominių zonų nustatymo metodai")
                        + await table("zone_metrics", "Rezultatai pagal anatomines zonas")
                        + await table("zone_sources", "Zonų rezultatai pagal šaltinius")
                        + await table("localization_complementarity", "Lokalizacijos papildomumas")
                        + await table("pipeline_timing", "Komponentų vykdymo trukmė")
                        + gallery(["06_Zone_fusion", "07_Complementarity"]);
                    break;

                case "testing":
                    html = overview()
                        + await table("diagnostic", "Visų TEST rinkinių rezultatai",
                            ["dataset", "n", "tp", "tn", "fp", "fn",
                             "accuracy", "sensitivity", "specificity",
                             "precision", "f1", "roc_auc",
                             "average_precision", "brier_score"]);
                    break;

                case "comparison":
                    html = card("Porinio palyginimo principas", `
                        <p>Metodų palyginimui naudojami bendri vaizdai.
                        Visų senųjų ir naujųjų TEST212 vaizdų sudėtis
                        nėra identiška. Statistinius rezultatus būtina
                        interpretuoti pagal konkrečią vertinimo populiaciją.</p>`)
                        + await table("architecture", "Architektūrų palyginimas")
                        + await table("paired_comparison", "Porinis metodų palyginimas")
                        + await table("paired_statistics", "Statistinis palyginimas")
                        + await table("positive_errors", "Teigiamų atvejų klaidų struktūra")
                        + gallery(["01_Old_vs_new"]);
                    break;

                case "errors":
                    html = await table("dataset_errors", "Klaidos pagal TEST rinkinius")
                        + await table("source_errors", "Klaidos pagal duomenų šaltinius")
                        + await table("anatomical_errors", "Klaidos pagal anatomines zonas")
                        + await table("margin_errors", "Klasifikavimo įverčio ir klaidų sąsajos")
                        + await table("fn_localization", "Klaidingai neigiamų atvejų lokalizacija")
                        + await table("error_taxonomy", "Stebėtų klaidų struktūra")
                        + gallery(["08_Error_analysis", "07_Complementarity"]);
                    break;

                case "limitations":
                    html = card("Metodiniai apribojimai", `
                        <p><strong>Duomenų nepriklausomumas.</strong>
                        Tikslių failų sutapimų patikra neįrodo visiško
                        pacientų ar transformuotų vaizdų nepriklausomumo.</p>
                        <p><strong>Sujungti rinkiniai.</strong>
                        TEST501, TEST1016 ir TEST1015 nėra papildomi
                        nepriklausomi eksperimentai.</p>
                        <p><strong>Duomenų anotavimas.</strong>
                        Rentgenogramų duomenų šaltiniai papildomai
                        apdoroti ir pritaikyti klasifikavimo, lokalizavimo
                        bei anatominio segmentavimo užduotims.
                        Vertinant rezultatus atsižvelgiama į anotacijų kilmę.</p>
                        <p><strong>Modelių pasirinkimas.</strong>
                        Galutinė V6 konfigūracija nekeičiama pagal TEST rezultatus.</p>
                        <p><strong>Medicininės ekspertizės integracija.</strong>
                        Atliekant tyrimą buvo konsultuojamasi su gydytoja.
                        Sistema skirta gydytojo sprendimams papildyti,
                        o ne juos pakeisti. Formali klinikinė validacija neatlikta.</p>
                        `);
                    break;
            }

            if (version !== renderVersion) return;

            content.innerHTML = html;
            activateTables();

        } catch (error) {
            if (version !== renderVersion) return;
            content.textContent = error.message;
        }
    }

    document.getElementById("rdNavigation")
        .addEventListener("click", event => {
            const button = event.target.closest("button[data-section]");
            if (!button) return;

            currentSection = button.dataset.section;

            root.querySelectorAll("#rdNavigation button")
                .forEach(b => {
                    const active = b === button;
                    b.classList.toggle("active", active);
                    b.setAttribute("aria-current", active ? "page" : "false");
                });

            render();
        });

    selector.addEventListener("change", render);

    const dialog = document.getElementById("rdImageDialog");

    content.addEventListener("click", event => {
        const button = event.target.closest("[data-image]");
        if (!button) return;

        document.getElementById("rdLargeImage").src =
            base + button.dataset.image;

        document.getElementById("rdImageTitle").textContent =
            button.dataset.title;

        dialog.showModal();
    });

    document.getElementById("rdCloseImage")
        .addEventListener("click", () => dialog.close());

    async function init() {
        try {
            manifest = await getJson("research-manifest.json");
            diagnostic = await tableData("diagnostic");

            selector.value = manifest.default_dataset || "TEST212";

            document.getElementById("rdAssetStatus").textContent =
                `${manifest.tables.length} lentelės · ` +
                `${manifest.figures.length} grafikai`;

            await render();

        } catch (error) {
            content.textContent = "Tyrimo duomenų įkėlimo klaida: " + error.message;
        }
    }

    init();
})();








