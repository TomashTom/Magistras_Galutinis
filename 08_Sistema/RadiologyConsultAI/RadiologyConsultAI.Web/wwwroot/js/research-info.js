(function () {
    "use strict";

    let catalogPromise = null;
    let dialog = null;
    let previousFocus = null;

    const methodIndex = new Map();

    const tableGroups = {
        classifiers: "classifier",
        classifier_versions: "classifier",
        classifier_zones: "classifier",
        detectors: "detector",
        detector_ablation: "detector",
        anatomy_methods: "anatomy",
        gradcam: "gradcam",
        anatomy_ablation: "gradcam",
        gradcam_anatomy: "gradcam",
        zone_methods: "zone",
        zone_metrics: "zone",
        zone_sources: "zone"
    };

    const metrics = {
        accuracy: [
            "Tikslumas (Accuracy)",
            "Teisingai klasifikuotų atvejų dalis.",
            "(TP + TN) / (TP + TN + FP + FN)",
            "Didesnė reikšmė yra geresnė, tačiau rodiklis priklauso nuo klasių pasiskirstymo."
        ],
        sensitivity: [
            "Jautrumas (Sensitivity)",
            "Kokia dalis tikrųjų lūžių buvo teisingai aptikta.",
            "TP / (TP + FN)",
            "Didesnis jautrumas reiškia mažiau neaptiktų lūžių."
        ],
        specificity: [
            "Specifiškumas (Specificity)",
            "Kokia dalis vaizdų be lūžio buvo teisingai klasifikuota.",
            "TN / (TN + FP)",
            "Didesnis specifiškumas reiškia mažiau klaidingų teigiamų rezultatų."
        ],
        precision: [
            "Precision",
            "Kokia dalis teigiamų prognozių iš tiesų yra teisingos.",
            "TP / (TP + FP)",
            "Rodiklis priklauso ir nuo lūžių paplitimo vertinamame rinkinyje."
        ],
        f1: [
            "F1 rodiklis",
            "Precision ir jautrumo harmoninis vidurkis.",
            "2 × Precision × Sensitivity / (Precision + Sensitivity)",
            "Didesnė reikšmė rodo geresnę abiejų rodiklių pusiausvyrą."
        ],
        balanced_accuracy: [
            "Subalansuotas tikslumas",
            "Abiejų klasių atpažinimo rodiklių vidurkis.",
            "(Sensitivity + Specificity) / 2",
            "Naudingas esant nevienodam klasių pasiskirstymui."
        ],
        roc_auc: [
            "ROC-AUC",
            "Modelio gebėjimas atskirti teigiamus ir neigiamus atvejus keičiant sprendimo slenkstį.",
            "Plotas po ROC kreive",
            "1 reiškia idealų atskyrimą, 0,5 atitinka atsitiktinio reitingavimo lygį."
        ],
        average_precision: [
            "Average Precision (AP)",
            "Precision–Recall kreivės apibendrinimo rodiklis.",
            "AP = Σ (Rₙ − Rₙ₋₁) × Pₙ",
            "Didesnė reikšmė geresnė. Vertinant skirtingus rinkinius svarbu atsižvelgti į teigiamų atvejų dalį."
        ],
        brier_score: [
            "Brier įvertis",
            "Prognozuojamų tikimybių kvadratinė paklaida.",
            "Σ (pᵢ − yᵢ)² / N",
            "Mažesnė reikšmė yra geresnė. Nulis reiškia idealias dvejetaines tikimybių prognozes."
        ],
        mcc: [
            "Matthews koreliacijos koeficientas",
            "Dvejetainės klasifikacijos kokybės rodiklis, naudojantis visus keturis painiavos matricos elementus.",
            "(TP × TN − FP × FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN))",
            "Reikšmės nuo −1 iki 1. Didesnė reikšmė geresnė."
        ],
        threshold: [
            "Sprendimo slenkstis",
            "Riba, pagal kurią klasifikavimo įvertis paverčiamas dvejetainiu sprendimu.",
            "p ≥ slenkstis → teigiama klasė",
            "Slenksčio mažinimas paprastai didina jautrumą, tačiau gali sumažinti specifiškumą."
        ],
        iou: [
            "Intersection over Union (IoU)",
            "Prognozuoto ir etaloninio regiono persidengimas.",
            "|A ∩ B| / |A ∪ B|",
            "0 reiškia, kad regionai nepersidengia, 1 – visišką sutapimą."
        ],
        map50: [
            "mAP50",
            "Vidutinis objektų aptikimo AP, taikant IoU 0,50 atitikimo kriterijų.",
            "mAP @ IoU = 0,50",
            "Vertina aptikimo tikslumą ir kandidatų reitingavimą."
        ],
        map75: [
            "mAP75",
            "Objektų aptikimo AP, taikant griežtesnį IoU kriterijų.",
            "mAP @ IoU = 0,75",
            "Reikalauja tikslesnės lokalizacijos nei mAP50."
        ],
        map50_95: [
            "mAP50–95",
            "AP vidurkis pagal dešimt IoU slenksčių.",
            "IoU = 0,50; 0,55; ...; 0,95",
            "Vertina aptikimo kokybę esant įvairiems lokalizacijos tikslumo reikalavimams."
        ],
        dice: [
            "Dice koeficientas",
            "Prognozuotos ir etaloninės segmentavimo kaukių sutapimas.",
            "2 × |A ∩ B| / (|A| + |B|)",
            "Didesnė reikšmė reiškia geresnį kaukių sutapimą."
        ],
        mean_top1_iou: [
            "Vidutinis Top-1 IoU",
            "Aukščiausiai reitinguoto aptikimo kandidato vidutinis persidengimas su etalonu.",
            "Vidurkis pagal vertinamus vaizdus",
            "Vertinamas pirmasis kandidatas, o ne geriausias pagal iš anksto žinomą etaloną."
        ],
        mean_oracle_iou: [
            "Vidutinis Oracle IoU",
            "Geriausio kandidato pagal žinomą etaloną vidutinis IoU.",
            "Vidurkis iš didžiausių kandidatų IoU",
            "Teorinis kandidatų potencialas. Tai nėra realiai prieinamas atrankos algoritmas."
        ],
        tp: [
            "TP – True Positive",
            "Teisingai nustatytas esamas lūžis.",
            "Etalonas = 1, prognozė = 1",
            "Teisingas teigiamas rezultatas."
        ],
        tn: [
            "TN – True Negative",
            "Teisingai nustatyta, kad lūžio nėra.",
            "Etalonas = 0, prognozė = 0",
            "Teisingas neigiamas rezultatas."
        ],
        fp: [
            "FP – False Positive",
            "Klaidingai nustatytas lūžis.",
            "Etalonas = 0, prognozė = 1",
            "Klaidingas teigiamas rezultatas."
        ],
        fn: [
            "FN – False Negative",
            "Neaptiktas esamas lūžis.",
            "Etalonas = 1, prognozė = 0",
            "Klaidingas neigiamas rezultatas."
        ]
    };

    const parameterLabels = {
        kind: "Derinimo algoritmas",
        architectures: "Architektūros",
        calibration: "Kalibravimas",
        threshold: "Slenkstis",
        threshold_source: "Slenksčio nustatymas",
        weights: "Modelių svoriai",
        score_mode: "Įverčių derinimas",
        coordinate_mode: "Koordinačių derinimas",
        architecture_balance: "Architektūrų balansavimas",
        consensus_power: "Konsensuso laipsnis",
        input_threshold: "Pradinis kandidatų slenkstis",
        top_k_per_model: "Kandidatų skaičius iš modelio",
        fusion_iou: "Suliejimo IoU slenkstis",
        pre_anatomy: "Anatomija prieš suliejimą",
        post_anatomy: "Anatomija po suliejimo",
        pre_anatomy_alpha: "Pradinės korekcijos koeficientas",
        post_anatomy_alpha: "Galutinės korekcijos koeficientas",
        gate: "Atrankos taisyklė",
        reliability: "Patikimumo svoriai",
        confidence: "Pasitikėjimo svoriai",
        agreement: "Sutapimo parametras",
        cam_configuration: "CAM konfigūracija",
        anatomy_method: "Anatomijos korekcija",
        output_type: "Išvestis",
        oof_metrics: "OOF rezultatai"
    };

    function esc(value) {
        return String(value ?? "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function format(value) {
        if (typeof value === "boolean") {
            return value ? "Taip" : "Ne";
        }

        if (typeof value === "number") {
            return value.toLocaleString("lt-LT", {
                maximumFractionDigits: 6
            });
        }

        if (Array.isArray(value)) {
            return value.map(format).join(", ");
        }

        if (value && typeof value === "object") {
            return Object.entries(value)
                .map(([k, v]) =>
                    `${esc(parameterLabels[k] || k)}: ${format(v)}`
                ).join("<br>");
        }

        return esc(value ?? "–");
    }

    async function prepare() {

        if (!catalogPromise) {
            catalogPromise = fetch(
                "/research/v6/data/method_catalog.json"
            ).then(response => {

                if (!response.ok) {
                    throw new Error("Method catalogue unavailable");
                }

                return response.json();

            }).then(catalog => {

                for (const [group, entry] of
                    Object.entries(catalog.groups)) {

                    for (const method of entry.methods) {
                        methodIndex.set(
                            `${group}:${method.id}`, method
                        );
                    }
                }

                for (const method of catalog.zone_methods) {
                    methodIndex.set(
                        `zone:${method.id}`, method
                    );
                }

                return catalog;

            }).catch(error => {
                catalogPromise = null;
                throw error;
            });
        }

        return catalogPromise;
    }

    function metricDefinition(key) {

        const id = String(key).toLowerCase();

        if (metrics[id]) return metrics[id];

        if (id.includes("dice")) return metrics.dice;

        if (id.includes("iou")) return metrics.iou;

        const hit = id.match(/^top([135])_hit(50|75)$/);

        if (hit) {
            const k = hit[1];
            const threshold = Number(hit[2]) / 100;

            return [
                `Top-${k} lokalizavimo sėkmė`,
                `Atvejų dalis, kai bent vienas iš pirmųjų ${k} kandidatų atitinka IoU kriterijų.`,
                `IoU ≥ ${threshold.toLocaleString("lt-LT")}`,
                "Didesnė reikšmė rodo geresnį lokalizavimo kandidatų potencialą."
            ];
        }

        return null;
    }

    function button(type, key) {
        return `<button type="button"
                    class="ri-button"
                    data-ri-type="${esc(type)}"
                    data-ri-key="${esc(key)}"
                    title="Rodyti paaiškinimą"
                    aria-label="${esc(key)} – paaiškinimas">
                    i
                </button>`;
    }

    function methodButton(tableId, column, value) {

        const group = tableGroups[tableId];

        if (!group || typeof value !== "string") {
            return "";
        }

        const key = `${group}:${value}`;

        if (!methodIndex.has(key)) {
            return "";
        }

        return button("method", key);
    }

    function metricButton(key) {
        return metricDefinition(key)
            ? button("metric", key)
            : "";
    }

    function ensureDialog() {

        if (dialog) return dialog;

        dialog = document.createElement("dialog");

        dialog.className = "ri-dialog";
        dialog.setAttribute("aria-labelledby", "riTitle");

        dialog.innerHTML = `
            <div class="ri-dialog-header">
                <div>
                    <span class="ri-eyebrow">
                        TYRIMO DOKUMENTACIJA
                    </span>
                    <h2 id="riTitle"></h2>
                </div>
                <button type="button"
                    class="ri-close"
                    aria-label="Uždaryti">×</button>
            </div>
            <div class="ri-dialog-body"></div>`;

        document.body.appendChild(dialog);

        dialog.querySelector(".ri-close")
            .addEventListener("click", () => dialog.close());

        dialog.addEventListener("close", () => {
            if (previousFocus?.isConnected) {
                previousFocus.focus();
            }
        });

        dialog.addEventListener("click", event => {
            if (event.target !== dialog) return;

            const r = dialog.getBoundingClientRect();

            if (
                event.clientX < r.left ||
                event.clientX > r.right ||
                event.clientY < r.top ||
                event.clientY > r.bottom
            ) {
                dialog.close();
            }
        });

        return dialog;
    }

    function open(title, html) {

        const d = ensureDialog();

        d.querySelector("#riTitle").textContent = title;

        d.querySelector(".ri-dialog-body").innerHTML = html;

        previousFocus = document.activeElement;

        if (!d.open) d.showModal();
    }

    function showMetric(key) {

        const item = metricDefinition(key);

        if (!item) return;

        open(item[0], `
            <section class="ri-section">
                <h3>Rodiklio reikšmė</h3>
                <p>${esc(item[1])}</p>
            </section>

            <section class="ri-section">
                <h3>Skaičiavimo principas</h3>
                <div class="ri-formula">
                    ${esc(item[2])}
                </div>
            </section>

            <section class="ri-section">
                <h3>Rezultatų interpretacija</h3>
                <p>${esc(item[3])}</p>
            </section>`);
    }

    function showMethod(key) {

        const m = methodIndex.get(key);

        if (!m) return;

        const group = key.split(":")[0];

        const parameters = Object.entries(
            m.parameters || {}
        );

        const models = m.models || [];

        open(m.id, `
            <div class="ri-status
                ${m.selected ? "selected" : ""}">
                ${m.selected
                    ? "Pasirinktas Full Fusion V6"
                    : "Eksperimentinis palyginimo variantas"}
            </div>

            <section class="ri-section">
                <h3>${esc(m.title)}</h3>
                <p>${esc(m.principle || "")}</p>
            </section>

            ${m.objective ? `
                <section class="ri-section">
                    <h3>Eksperimento paskirtis</h3>
                    <p>${esc(m.objective)}</p>
                </section>` : ""}

            ${models.length ? `
                <section class="ri-section">
                    <h3>Modelių sudėtis (${models.length})</h3>
                    <div class="ri-models">
                        ${models.map(model =>
                            `<span>${esc(model)}</span>`
                        ).join("")}
                    </div>
                </section>` : ""}

            ${group === "zone" && m.selected ? `
                <section class="ri-section">
                    <h3>Informacijos derinimas</h3>
                    <div class="ri-formula">
                        ⅓ persidengimas + ⅓ atstumas
                        + ⅓ CAM_A Top-1
                    </div>
                    <p>Trūkstant dalies informacijos, likę
                    nenuliniai įverčiai normalizuojami iš naujo.</p>
                </section>` : ""}

            ${parameters.length ? `
                <details class="ri-parameters">
                    <summary>Techniniai parametrai</summary>
                    <table>
                        ${parameters.map(([k, v]) => `
                            <tr>
                                <th>${esc(parameterLabels[k] || k)}</th>
                                <td>${format(v)}</td>
                            </tr>
                        `).join("")}
                    </table>
                </details>` : ""}

            <p class="ri-footnote">
                Informacija pagrįsta dokumentuotomis
                tyrimo metodų konfigūracijomis.
            </p>`);
    }

    function bind() {

        document.addEventListener("click", event => {

            const b = event.target.closest("[data-ri-type]");

            if (!b) return;

            event.preventDefault();
            event.stopPropagation();

            if (b.dataset.riType === "metric") {
                showMetric(b.dataset.riKey);
            } else {
                showMethod(b.dataset.riKey);
            }
        });
    }

    bind();

    window.ResearchInfo = {
        prepare,
        methodButton,
        metricButton
    };

})();
