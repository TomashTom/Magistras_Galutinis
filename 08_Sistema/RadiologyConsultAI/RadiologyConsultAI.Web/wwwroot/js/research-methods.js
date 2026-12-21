(function () {
    "use strict";

    let catalog = null;

    const groups = {
        architectures: "Neuroninių tinklų architektūros",
        classifier: "Klasifikavimas",
        detector: "Detekcija",
        anatomy: "Anatomijos segmentavimas",
        gradcam: "Grad-CAM",
        zone: "Zonų nustatymas",
        metrics: "Metrikų žodynas"
    };

    const labels = {
        kind: "Derinimo algoritmas",
        architectures: "Architektūros",
        calibration: "Kalibravimas",
        threshold: "Sprendimo slenkstis",
        threshold_source: "Slenksčio nustatymo metodas",
        weights: "Modelių svoriai",
        score_mode: "Pasitikėjimo įverčių derinimas",
        coordinate_mode: "Koordinačių derinimas",
        architecture_balance: "Architektūrų balansavimas",
        consensus_power: "Konsensuso laipsnis",
        input_threshold: "Pradinis kandidatų slenkstis",
        top_k_per_model: "Kandidatų skaičius iš modelio",
        fusion_iou: "Regionų suliejimo IoU slenkstis",
        pre_anatomy: "Anatomija prieš suliejimą",
        post_anatomy: "Anatomija po suliejimo",
        pre_anatomy_feature: "Pradinės anatomijos požymis",
        post_anatomy_feature: "Galutinės anatomijos požymis",
        pre_anatomy_mode: "Pradinės korekcijos algoritmas",
        post_anatomy_mode: "Galutinės korekcijos algoritmas",
        pre_anatomy_alpha: "Pradinės korekcijos koeficientas",
        post_anatomy_alpha: "Galutinės korekcijos koeficientas",
        gate: "Kaukių atrankos taisyklė",
        reliability: "Patikimumo svoriai",
        confidence: "Pasitikėjimo svoriai",
        agreement: "Sutapimo parametras",
        family: "Metodo kategorija",
        cam_configuration: "CAM konfigūracija",
        legacy_configuration: "Ankstesnė konfigūracija",
        anatomy_method: "Anatomijos korekcija",
        output_type: "Išvesties tipas",
        mix_algorithm: "Derinimo algoritmas",
        selection_objective: "Optimizavimo tikslas",
        peaks_per_map: "Taškų skaičius žemėlapyje",
        peak_minimum_distance: "Minimalus atstumas tarp taškų",
        ranker: "Kandidatų reitingavimas",
        consensus_activation_threshold: "Konsensuso slenkstis",
        suppression_radius: "Slopinimo spindulys",
        maximum_candidates: "Didžiausias kandidatų skaičius",
        oof_metrics: "OOF vertinimo rezultatai",
        mAP50: "mAP50",
        mAP75: "mAP75",
        mAP50_95: "mAP50–95",
        mean_top1_iou: "Vidutinis Top-1 IoU",
        mean_oracle_iou: "Vidutinis Oracle IoU"
    };

    const terms = {
        F1_WEIGHTED: "F1 svertinis vidurkis",
        PAIR: "Dviejų modelių derinimas",
        GB_STACK: "Gradient Boosting Stacking",
        INDIVIDUAL: "Individualus modelis",
        RAW: "Nekalibruoti įverčiai",
        PLATT: "Platt kalibravimas",
        RAW_BETA_50: "RAW ir Beta įverčių derinimas",
        EXPECTED_IOU: "Prognozuojamas IoU",
        HEATMAP: "Šilumos žemėlapis",
        RANKED_POINTS: "Reitinguoti lokalizavimo taškai",
        EQUAL: "Vienodi svoriai",
        CONSENSUS: "Modelių konsensusas",
        primary: "Pagrindinio modelio taisyklė",
        solo: "Solo taisyklė",
        none: "Be atrankos taisyklės"
    };

    function esc(value) {
        return String(value ?? "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function number(value, digits = 3) {
        return Number(value).toLocaleString("lt-LT", {
            maximumFractionDigits: digits
        });
    }

    function percent(value) {
        return value == null
            ? "–"
            : number(value * 100, 2) + " %";
    }

    function format(value) {
        if (typeof value === "boolean") {
            return value ? "Taip" : "Ne";
        }

        if (typeof value === "number") {
            return number(value, 6);
        }

        if (Array.isArray(value)) {
            return value.map(format).join(", ");
        }

        if (value && typeof value === "object") {
            return Object.entries(value)
                .map(([k, v]) =>
                    `${esc(labels[k] || k)}: ${format(v)}`
                ).join("<br>");
        }

        return esc(terms[value] || value || "–");
    }

    async function load() {
        if (catalog) return catalog;

        const response = await fetch(
            "/research/v6/data/method_catalog.json"
        );

        if (!response.ok) {
            throw new Error("Nepavyko įkelti metodų katalogo.");
        }

        catalog = await response.json();

        return catalog;
    }

    function card(title, subtitle, content) {
        return `
            <section class="rm-card">
                <h3>${esc(title)}</h3>
                <p class="rm-subtitle">${esc(subtitle)}</p>
                ${content}
            </section>`;
    }

    function badge(selected) {
        return selected
            ? `<span class="rm-badge selected">
                Full Fusion V6
               </span>`
            : `<span class="rm-badge">
                Palyginimo variantas
               </span>`;
    }

    function kpi(label, value, note) {
        return `
            <div class="rm-kpi">
                <span>${esc(label)}</span>
                <strong>${esc(value)}</strong>
                <small>${esc(note)}</small>
            </div>`;
    }

    function table(headers, rows) {
        return `
            <div class="rm-table-wrap">
                <table class="rm-table">
                    <thead>
                        <tr>
                            ${headers.map(h =>
                                `<th>${esc(h)}</th>`
                            ).join("")}
                        </tr>
                    </thead>
                    <tbody>
                        ${rows.map(row => `
                            <tr>
                                ${row.map(cell =>
                                    `<td>${cell}</td>`
                                ).join("")}
                            </tr>
                        `).join("")}
                    </tbody>
                </table>
            </div>`;
    }

    function parameters(method) {
        const entries = Object.entries(
            method.parameters || {}
        );

        return table(
            ["Parametras", "Reikšmė"],
            entries.map(([key, value]) => [
                esc(labels[key] || key),
                format(value)
            ])
        );
    }

    function methodCard(method) {
        return `
            <article class="rm-method
                ${method.selected ? "is-selected" : ""}">

                <div class="rm-method-header">
                    <code>${esc(method.id)}</code>
                    ${badge(method.selected)}
                </div>

                <h4>${esc(method.title)}</h4>

                <p>${esc(method.principle)}</p>

                <div class="rm-objective">
                    <strong>Eksperimento paskirtis</strong>
                    <p>${esc(method.objective)}</p>
                </div>

                <div class="rm-model-title">
                    Modelių sudėtis
                    <span>${method.model_count}</span>
                </div>

                <div class="rm-models">
                    ${(method.models || []).map(model =>
                        `<span>${esc(model)}</span>`
                    ).join("")}
                </div>

                <details class="rm-details">
                    <summary>Techniniai parametrai</summary>
                    ${parameters(method)}
                </details>

            </article>`;
    }

    function comparison(group, methods) {

        if (group === "classifier") {
            return table(
                [
                    "Metodas", "Modeliai",
                    "Derinimas", "Kalibravimas",
                    "Slenkstis", "Būsena"
                ],
                methods.map(m => [
                    `<strong>${esc(m.id)}</strong>`,
                    m.model_count,
                    format(m.parameters.kind),
                    format(m.parameters.calibration),
                    format(m.parameters.threshold),
                    badge(m.selected)
                ])
            );
        }

        if (group === "detector") {
            return table(
                [
                    "Metodas", "Modeliai",
                    "Beta kalibravimas",
                    "PRE anatomija", "POST anatomija",
                    "OOF mAP50–95"
                ],
                methods.map(m => [
                    `<strong>${esc(m.id)}</strong>`,
                    m.model_count,
                    format(
                        m.parameters.score_mode === "RAW_BETA_50"
                    ),
                    format(m.parameters.pre_anatomy),
                    format(m.parameters.post_anatomy),
                    percent(
                        m.parameters.oof_metrics?.mAP50_95
                    )
                ])
            );
        }

        if (group === "anatomy") {
            return table(
                [
                    "Metodas", "Atrankos taisyklė",
                    "Patikimumo svoriai",
                    "Pasitikėjimo svoriai", "Slenkstis"
                ],
                methods.map(m => [
                    `<strong>${esc(m.id)}</strong>`,
                    format(m.parameters.gate),
                    format(m.parameters.reliability),
                    format(m.parameters.confidence),
                    format(m.parameters.threshold)
                ])
            );
        }

        return table(
            ["Metodas", "Modeliai", "Aprašymas", "Išvestis"],
            methods.map(m => [
                `<strong>${esc(m.id)}</strong>`,
                m.model_count,
                esc(m.title),
                format(m.parameters.output_type)
            ])
        );
    }

    function component(group) {
        const methods = catalog.groups[group].methods;

        return card(
            "Metodų palyginimas",
            "Konfigūracijose dokumentuoti eksperimentiniai variantai",
            comparison(group, methods)
        ) + `
            <div class="rm-method-grid">
                ${methods.map(methodCard).join("")}
            </div>`;
    }

    function zones() {
        return card(
            "Anatominių zonų nustatymo metodai",
            "Aptikimo, anatomijos ir CAM informacijos derinimas",
            table(
                ["Metodas", "Veikimo principas", "Būsena"],
                catalog.zone_methods.map(m => [
                    `<strong>${esc(m.id)}</strong>`,
                    esc(m.title),
                    badge(m.selected)
                ])
            )
        ) + card(
            "Z08_FULL_EQUAL",
            "Galutinis Full Fusion V6 zonų nustatymo algoritmas",
            `<div class="rm-evidence-grid">
                <div>
                    <strong>⅓</strong>
                    <span>Regiono persidengimas</span>
                </div>
                <div>
                    <strong>⅓</strong>
                    <span>Atstumo informacija</span>
                </div>
                <div>
                    <strong>⅓</strong>
                    <span>CAM_A Top-1 informacija</span>
                </div>
            </div>
            <p class="rm-note">
                Jei dalies informacijos nėra, likę nenuliniai
                įverčiai normalizuojami iš naujo.
                Esant vienodiems galutiniams įverčiams,
                zona laikoma neapibrėžta.
            </p>`
        );
    }

    function metrics() {
        const definitions = [
            ["Accuracy", "Tikslumas",
                "Teisingų prognozių dalis. (TP + TN) / N."],
            ["Sensitivity", "Jautrumas",
                "Teisingai aptiktų teigiamų atvejų dalis. TP / (TP + FN)."],
            ["Specificity", "Specifiškumas",
                "Teisingai nustatytų neigiamų atvejų dalis. TN / (TN + FP)."],
            ["Precision", "Teigiamų prognozių tikslumas",
                "Teisingų teigiamų prognozių dalis. TP / (TP + FP)."],
            ["F1", "F1 rodiklis",
                "Jautrumo ir Precision harmoninis vidurkis."],
            ["ROC-AUC", "Plotas po ROC kreive",
                "Modelio gebėjimas atskirti klases keičiant slenkstį."],
            ["Average Precision", "Vidutinis Precision",
                "Precision–Recall kreivės apibendrinimo rodiklis."],
            ["Brier score", "Brier įvertis",
                "Tikimybių ir tikrųjų dvejetainių reikšmių kvadratinių paklaidų vidurkis. Mažiau yra geriau."],
            ["IoU", "Persidengimo rodiklis",
                "Dviejų regionų sankirtos ir sąjungos plotų santykis."],
            ["mAP50", "Vidutinis AP esant IoU 0,50",
                "Objektų aptikimo rodiklis, naudojant IoU 0,50 kriterijų."],
            ["mAP75", "Vidutinis AP esant IoU 0,75",
                "Griežtesnis objektų aptikimo vertinimo kriterijus."],
            ["mAP50–95", "Vidutinis AP keliems IoU slenksčiams",
                "AP vidurkis nuo IoU 0,50 iki 0,95 kas 0,05."],
            ["Dice", "Dice koeficientas",
                "Segmentavimo kaukių sutapimas. 2|A ∩ B| / (|A| + |B|)."],
            ["Top-1", "Pirmasis kandidatas",
                "Vertinamas aukščiausiai reitinguotas kandidatas."],
            ["Top-3", "Trys geriausi kandidatai",
                "Vertinama, ar bent vienas iš trijų kandidatų atitinka kriterijų."],
            ["Top-5", "Penki geriausi kandidatai",
                "Vertinama, ar bent vienas iš penkių kandidatų atitinka kriterijų."],
            ["Oracle", "Teorinis kandidatų potencialas",
                "Geriausias kandidatas pagal žinomą etaloną. Nėra praktinis atrankos algoritmas."],
            ["OOF", "Out-of-fold vertinimas",
                "Prognozės vertinimo daliai, kuri nebuvo naudojama atitinkamam derinimo etapui mokyti."]
        ];

        return card(
            "Vertinimo metrikų žodynas",
            "Pagrindinių tyrime naudojamų rodiklių paaiškinimai",
            table(
                ["Rodiklis", "Pavadinimas", "Reikšmė"],
                definitions.map(row => row.map(esc))
            )
        ) + card(
            "Klasifikavimo rezultatų žymėjimas",
            "Dvejetainės klasifikacijos painiavos matrica",
            table(
                ["Žymėjimas", "Reikšmė"],
                [
                    ["TP", "Teisingai nustatytas lūžis"],
                    ["TN", "Teisingai nustatyta, kad lūžio nėra"],
                    ["FP", "Klaidingai nustatytas lūžis"],
                    ["FN", "Neaptiktas esamas lūžis"]
                ]
            )
        );
    }

    function fusionOverview() {
        const f = catalog.fusion;

        return card(
            "Galutinė Full Fusion V6 architektūra",
            "Keturi komponentai ir integruotas zonų nustatymas",
            `<div class="rm-pipeline">
                ${[
                    ["Klasifikavimas", f.classifier, "8 modeliai"],
                    ["Detekcija", f.detector, "4 modeliai"],
                    ["Anatomija", f.anatomy, "3 modeliai"],
                    ["Grad-CAM", f.gradcam, "1 modelis"]
                ].map(item => `
                    <div class="rm-pipeline-node">
                        <span>${esc(item[0])}</span>
                        <strong>${esc(item[1])}</strong>
                        <small>${esc(item[2])}</small>
                    </div>
                `).join("")}
            </div>

            <div class="rm-pipeline-arrow">↓</div>

            <div class="rm-fusion-node">
                <strong>${esc(f.zone_method)}</strong>
                <span>Integruotas zonos nustatymas</span>
            </div>

            <p class="rm-note">
                Dvejetainį lūžio sprendimą priima klasifikatorių
                ansamblis, naudojant ${percent(
                    f.classification_threshold
                )} slenkstį. Detekcija ir Grad-CAM šio
                sprendimo automatiškai nekeičia.
                Klinikinis validavimas neatliktas.
            </p>`
        );
    }

    async function mount(container) {

        await load();

        const count = Object.values(catalog.groups)
            .reduce((sum, group) =>
                sum + group.methods.length, 0
            );

        container.innerHTML = `
            <div class="rm-root">

                <div class="rm-kpi-grid">
                    ${kpi("Komponentų metodai", count,
                        "Keturios metodų grupės")}
                    ${kpi("Zonų algoritmai",
                        catalog.zone_methods.length,
                        "Anatominės lokalizacijos variantai")}
                    ${kpi("Dokumentuoti variantai",
                        count + catalog.zone_methods.length,
                        "Komponentų ir zonų metodai")}
                    ${kpi("Neuroniniai tinklai", 16,
                        "Galutinė Full Fusion V6 sudėtis")}
                </div>

                ${fusionOverview()}

                <div class="rm-tabs">
                    ${Object.entries(groups).map(([id, name]) =>
                        `<button type="button"
                            data-method-tab="${id}">
                            ${esc(name)}
                         </button>`
                    ).join("")}
                </div>

                <div class="rm-tab-content"></div>

            </div>`;

        const content = container.querySelector(
            ".rm-tab-content"
        );

        async function render(group) {

            container.querySelectorAll(
                "[data-method-tab]"
            ).forEach(button => {

                const active =
                    button.dataset.methodTab === group;

                button.classList.toggle("active", active);
                button.setAttribute(
                    "aria-pressed", String(active)
                );
            });

            if (group === "architectures") {

                const host = document.createElement("div");

                content.textContent = "Įkeliamas architektūrų katalogas...";

                try {
                    await window.ResearchArchitectures.mount(host);

                    const active = container.querySelector(
                        '[data-method-tab="architectures"]'
                    );

                    if (active?.classList.contains("active")) {
                        content.replaceChildren(host);
                    }

                } catch (error) {
                    const active = container.querySelector(
                        '[data-method-tab="architectures"]'
                    );

                    if (active?.classList.contains("active")) {
                        content.textContent =
                            "Nepavyko įkelti architektūrų katalogo.";
                    }

                    console.error(error);
                }

            } else if (group === "zone") {
                content.innerHTML = zones();
            } else if (group === "metrics") {
                content.innerHTML = metrics();
            } else {
                content.innerHTML = component(group);
            }
        }

        container.querySelectorAll(
            "[data-method-tab]"
        ).forEach(button => {
            button.addEventListener("click", () =>
                render(button.dataset.methodTab)
            );
        });

        render("classifier");
    }

    window.ResearchMethods = { mount };

})();

