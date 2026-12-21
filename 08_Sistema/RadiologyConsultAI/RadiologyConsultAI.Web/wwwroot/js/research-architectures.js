(function () {
    "use strict";

    let cache = null;

    const definitions = {
        DenseNet161: [
            "Tankiosios jungtys tarp sluoksnių leidžia pakartotinai naudoti anksčiau išskirtus požymius.",
            "Lūžių klasifikavimas ir Grad-CAM lokalizavimas.",
            "CAM_A"
        ],
        ResNet50: [
            "Liekamosios jungtys palengvina gilių neuroninių tinklų optimizavimą.",
            "Dvejetainė lūžių klasifikacija.",
            "MIX_B"
        ],
        EfficientNetV2S: [
            "Efektyvi konvoliucinių blokų architektūra, optimizuota mokymo spartai ir tikslumui.",
            "Dvejetainė lūžių klasifikacija.",
            "MIX_B"
        ],
        ConvNeXtTiny: [
            "Modernizuota CNN architektūra, naudojanti kanalines konvoliucijas ir atnaujintą blokų struktūrą.",
            "Dvejetainė lūžių klasifikacija.",
            "MIX_B"
        ],
        SwinTiny: [
            "Hierarchinis transformerių tinklas, naudojantis paslinktų langų dėmesio mechanizmą.",
            "Dvejetainė lūžių klasifikacija.",
            "MIX_B"
        ],
        YOLOv8s: [
            "Vieno etapo objektų aptikimas, prognozuojantis objektų regionus ir pasitikėjimo įverčius.",
            "Lūžio regionų aptikimas.",
            "MIX_FULL_HYBRID"
        ],
        YOLO11s: [
            "Vieno etapo detektorius su atnaujinta požymių apdorojimo architektūra.",
            "Lūžio regionų aptikimas.",
            "MIX_FULL_HYBRID"
        ],
        YOLO26s: [
            "Vieno etapo objektų aptikimo architektūra.",
            "Lūžio regionų aptikimas.",
            "MIX_FULL_HYBRID"
        ],
        FasterRCNN: [
            "Dviejų etapų detektorius: regionų kandidatų generavimas, klasifikavimas ir koordinačių tikslinimas.",
            "Lūžio regionų aptikimas.",
            "MIX_FULL_HYBRID"
        ],
        YOLOv8sSeg: [
            "Objektų aptikimas papildomas individualių segmentavimo kaukių prognozavimu.",
            "Anatominių žastikaulio zonų segmentavimas.",
            "MIX_E"
        ]
    };

    const components = {
        classifier: "Klasifikavimas",
        detector: "Detekcija",
        anatomy: "Segmentavimas"
    };

    const parameterLabels = {
        pretrained: "Išankstinis mokymas",
        train_samples: "TRAIN imtis",
        val_samples: "VALID imtis",
        train_images: "TRAIN vaizdai",
        valid_images: "VALID vaizdai",
        image_size: "Vaizdo dydis",
        imgsz: "Vaizdo dydis",
        batch_size: "Paketo dydis",
        batch: "Paketo dydis",
        effective_batch_size: "Efektyvus paketo dydis",
        accumulation_steps: "Gradientų kaupimo žingsniai",
        epochs: "Maksimalus epochų skaičius",
        epochs_max: "Maksimalus epochų skaičius",
        patience: "Ankstyvo stabdymo kantrybė",
        backbone_lr: "Pagrindinio tinklo LR",
        classifier_lr: "Klasifikavimo galvutės LR",
        lr: "Mokymosi greitis",
        lr0: "Pradinis mokymosi greitis",
        lrf: "Galutinio LR koeficientas",
        weight_decay: "Svorių reguliavimas",
        optimizer: "Optimizatorius",
        momentum: "Momentum",
        warmup_epochs: "Apšilimo epochos",
        seed: "Atsitiktinumo sėkla",
        selection_metric: "Modelio atrankos metrika",
        validation_threshold: "VALID slenkstis",
        validation_iou: "VALID IoU kriterijus",
        validation_min_conf: "VALID minimalus pasitikėjimas",
        pos_weight: "Teigiamos klasės svoris",
        mosaic: "Mosaic augmentacija",
        mixup: "MixUp augmentacija",
        scale: "Mastelio keitimas",
        degrees: "Pasukimas",
        translate: "Poslinkis",
        fliplr: "Horizontalus atspindys",
        flipud: "Vertikalus atspindys",
        deterministic: "Deterministinis mokymas",
        amp: "Mišrus skaitinis tikslumas",
        test_evaluated: "TEST vertinimo būsena"
    };

    function esc(v) {
        return String(v ?? "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function fmt(v) {
        if (typeof v === "boolean") {
            return v ? "Taip" : "Ne";
        }

        if (typeof v === "number") {
            return v.toLocaleString("lt-LT", {
                maximumFractionDigits: 9
            });
        }

        return esc(v ?? "–");
    }

    async function load() {
        if (cache) return cache;

        const response = await fetch(
            "/research/v6/data/architecture_catalog.json"
        );

        if (!response.ok) {
            throw new Error("Nepavyko įkelti architektūrų katalogo.");
        }

        cache = await response.json();

        return cache;
    }

    function kpi(label, value, note) {
        return `
            <div class="ra-kpi">
                <span>${esc(label)}</span>
                <strong>${esc(value)}</strong>
                <small>${esc(note)}</small>
            </div>`;
    }

    function card(a) {

        const d = definitions[a.id] || [];

        return `
            <button type="button"
                class="ra-architecture"
                data-architecture="${esc(a.id)}">

                <span class="ra-category">
                    ${esc(components[a.component])}
                </span>

                <strong>${esc(a.name)}</strong>

                <span class="ra-family">
                    ${esc(a.family)}
                </span>

                <p>${esc(d[0] || a.principle)}</p>

                <div class="ra-card-count">
                    <b>${a.configuration_records}</b>
                    konfigūracijų įrašų
                </div>

                <span class="ra-link">
                    Peržiūrėti eksperimentus →
                </span>

            </button>`;
    }

    function parameters(record) {

        const entries = Object.entries(
            record.parameters || {}
        );

        if (!entries.length) {
            return "<p>Hiperparametrų duomenų nėra.</p>";
        }

        return `
            <div class="ra-table-wrap">
                <table class="ra-table">
                    <thead>
                        <tr>
                            <th>Parametras</th>
                            <th>Reikšmė</th>
                        </tr>
                    </thead>
                    <tbody>
                        ${entries.map(([key, value]) => `
                            <tr>
                                <td>${esc(parameterLabels[key] || key)}</td>
                                <td>${fmt(value)}</td>
                            </tr>
                        `).join("")}
                    </tbody>
                </table>
            </div>`;
    }

    function plot(values, label) {

        const finite = values.filter(
            v => typeof v === "number" && Number.isFinite(v)
        );

        if (!finite.length) {
            return "<p>Skaitinių duomenų nėra.</p>";
        }

        const W = 820;
        const H = 300;

        const L = 75;
        const R = 25;
        const T = 25;
        const B = 48;

        let min = Math.min(...finite);
        let max = Math.max(...finite);

        const margin = (max - min) * .08 || .01;

        min -= margin;
        max += margin;

        const x = i => L +
            i / Math.max(1, values.length - 1) * (W - L - R);

        const y = v => T +
            (max - v) / (max - min) * (H - T - B);

        let path = "";
        let connected = false;

        values.forEach((v, i) => {

            if (typeof v !== "number" || !Number.isFinite(v)) {
                connected = false;
                return;
            }

            path += `${connected ? "L" : "M"}${x(i)} ${y(v)} `;
            connected = true;
        });

        const grid = Array.from({ length: 6 }, (_, i) => {

            const v = min + (max - min) * i / 5;
            const yy = y(v);

            return `
                <line x1="${L}" y1="${yy}"
                    x2="${W-R}" y2="${yy}"
                    stroke="#dce6ec" />

                <text x="${L-10}" y="${yy+4}"
                    text-anchor="end"
                    font-size="11"
                    fill="#64788a">${fmt(Number(v.toFixed(4)))}</text>`;
        }).join("");

        const ticks = Array.from(
            new Set(
                Array.from({length: 6}, (_, i) =>
                    Math.round(i * (values.length-1) / 5)
                )
            )
        ).map(i => `
            <text x="${x(i)}" y="${H-25}"
                text-anchor="middle"
                font-size="11"
                fill="#64788a">${i+1}</text>`
        ).join("");

        return `
            <div class="ra-chart">

                <div class="ra-chart-title">${esc(label)}</div>

                <svg viewBox="0 0 ${W} ${H}"
                    role="img"
                    aria-label="${esc(label)} mokymo istorija">

                    ${grid}
                    ${ticks}

                    <path d="${path}"
                        fill="none"
                        stroke="#167c78"
                        stroke-width="2.6"
                        stroke-linejoin="round"
                        stroke-linecap="round"/>

                    ${values.map((v, i) => {

                        if (typeof v !== "number" ||
                            !Number.isFinite(v)) return "";

                        return `
                            <circle cx="${x(i)}" cy="${y(v)}"
                                r="2.8" fill="#167c78">
                                <title>Įrašas ${i+1}: ${fmt(v)}</title>
                            </circle>`;
                    }).join("")}

                    <text x="${W/2}" y="${H-5}"
                        text-anchor="middle"
                        font-size="11"
                        fill="#64788a">
                        Mokymo istorijos įrašo numeris
                    </text>

                </svg>

                <div class="ra-chart-stats">
                    <div><span>Mažiausia</span><b>${fmt(Math.min(...finite))}</b></div>
                    <div><span>Didžiausia</span><b>${fmt(Math.max(...finite))}</b></div>
                    <div><span>Paskutinė turima</span><b>${fmt(finite[finite.length-1])}</b></div>
                    <div><span>Skaitinės reikšmės</span><b>${finite.length}</b></div>
                </div>
            </div>`;
    }

    function history(container, record) {

        const histories = (record.history || []).filter(
            h => Object.keys(h.series || {}).length
        );

        if (!histories.length) {
            container.innerHTML = `
                <p class="ra-note">
                    Su šia konfigūracija nesusieta tinkama
                    skaitinė mokymo istorija.
                </p>`;
            return;
        }

        container.innerHTML = `
            <div class="ra-filters">

                <label>
                    Mokymo istorija
                    <select class="ra-history-select">
                        ${histories.map((h, i) => `
                            <option value="${i}">
                                ${esc(h.filename)}
                                (${h.logged_rows} įrašų)
                            </option>
                        `).join("")}
                    </select>
                </label>

                <label>
                    Vertinimo metrika
                    <select class="ra-metric-select"></select>
                </label>

            </div>

            <div class="ra-chart-host"></div>

            <p class="ra-note">
                Rodomos originalios istorijos reikšmės.
                Įrašo numeris nebūtinai sutampa su faktiniu
                epochos numeriu. Didžiausia reikšmė
                nebūtinai atitinka išsaugotus geriausius svorius.
            </p>`;

        const hs = container.querySelector(".ra-history-select");
        const ms = container.querySelector(".ra-metric-select");
        const chart = container.querySelector(".ra-chart-host");

        function draw() {

            const h = histories[Number(hs.value)];
            const values = h.series[ms.value] || [];

            chart.innerHTML = plot(values, ms.value);
        }

        function updateMetrics() {

            const h = histories[Number(hs.value)];

            ms.innerHTML = Object.keys(h.series)
                .map(key => `
                    <option value="${esc(key)}">
                        ${esc(key)}
                    </option>
                `).join("");

            draw();
        }

        hs.addEventListener("change", updateMetrics);
        ms.addEventListener("change", draw);

        updateMetrics();
    }

    async function mount(container) {

        const catalog = await load();

        const architectures = catalog.architectures;

        container.innerHTML = `
            <div class="ra-root">

                <div class="ra-kpi-grid">
                    ${kpi("Architektūros",
                        architectures.length,
                        "Tyrime nagrinėjami tinklų tipai")}
                    ${kpi("Konfigūracijų įrašai",
                        catalog.configuration_record_count,
                        "Dokumentuoti mokymo parametrai")}
                    ${kpi("Unikalios konfigūracijos",
                        catalog.unique_configuration_hashes,
                        "Pagal SHA256")}
                    ${kpi("Įrašai su istorija",
                        architectures.flatMap(a => a.records)
                            .filter(r => r.history?.length).length,
                        "Susieti mokymo metaduomenys")}
                </div>

                <section class="ra-panel">

                    <h3>Neuroninių tinklų architektūros</h3>

                    <p class="ra-muted">
                        Pasirinkite architektūrą ir peržiūrėkite
                        jos mokymo eksperimentus.
                    </p>

                    <div class="ra-grid">
                        ${architectures.map(card).join("")}
                    </div>

                </section>

                <section class="ra-panel ra-experiments">

                    <h3>Mokymo eksperimentų analizė</h3>

                    <div class="ra-filters">

                        <label>
                            Architektūra
                            <select class="ra-arch-select">
                                ${architectures.map(a => `
                                    <option value="${esc(a.id)}">
                                        ${esc(a.name)}
                                    </option>
                                `).join("")}
                            </select>
                        </label>

                        <label>
                            Tyrimo karta
                            <select class="ra-generation">
                                <option value="">Visos kartos</option>
                                <option value="OLD">Ankstesnis tyrimas</option>
                                <option value="NEW">Naujasis tyrimas</option>
                            </select>
                        </label>

                        <label>
                            Mokymo konfigūracija
                            <select class="ra-run"></select>
                        </label>

                    </div>

                    <div class="ra-run-content"></div>

                </section>

                <p class="ra-note">
                    Konfigūracijų įrašų skaičius nėra
                    patvirtintų išmokytų modelių skaičius.
                    Skirtinguose VALID rinkiniuose gauti
                    rezultatai nėra tiesiogiai lygiaverčiai.
                </p>

            </div>`;

        const arch = container.querySelector(".ra-arch-select");
        const generation = container.querySelector(".ra-generation");
        const run = container.querySelector(".ra-run");
        const detail = container.querySelector(".ra-run-content");

        let records = [];

        function renderRecord() {

            const a = architectures.find(x => x.id === arch.value);
            const d = definitions[a.id] || [];

            const record = records[Number(run.value)];

            if (!record) {
                detail.innerHTML = `
                    <p class="ra-note">
                        Pasirinktoje kategorijoje konfigūracijų nėra.
                    </p>`;
                return;
            }

            detail.innerHTML = `
                <div class="ra-run-header">
                    <div>
                        <span class="ra-muted">
                            ${esc(a.name)} · ${esc(record.generation)}
                        </span>
                        <h4>${esc(record.run_name)}</h4>
                        <span>${esc(record.configuration_type)}</span>
                    </div>
                    <span class="ra-v6-badge">
                        V6 architektūros paskirtis: ${esc(d[2] || "–")}
                    </span>
                </div>

                <p>${esc(d[1] || a.purpose)}</p>

                <div class="ra-detail-grid">

                    <div>
                        <h4>Mokymo hiperparametrai</h4>
                        ${parameters(record)}
                    </div>

                    <div>
                        <h4>Mokymo istorija</h4>
                        <div class="ra-history-host"></div>
                    </div>

                </div>

                <details class="ra-provenance">
                    <summary>Konfigūracijos kilmė</summary>
                    <p>Identifikavimo būdas:
                        ${esc(record.identification_source)}
                    </p>
                    <code>${esc(record.configuration_sha256)}</code>
                </details>`;

            history(
                detail.querySelector(".ra-history-host"),
                record
            );
        }

        function updateRuns() {

            const a = architectures.find(x => x.id === arch.value);

            records = a.records.filter(
                r => !generation.value ||
                    r.generation === generation.value
            );

            run.innerHTML = records.map((r, i) => `
                <option value="${i}">
                    ${esc(r.run_name)} ·
                    ${esc(r.generation)} ·
                    ${esc(r.configuration_type)}
                </option>
            `).join("");

            container.querySelectorAll(
                "[data-architecture]"
            ).forEach(b => {
                b.classList.toggle(
                    "active",
                    b.dataset.architecture === arch.value
                );
            });

            renderRecord();
        }

        arch.addEventListener("change", updateRuns);
        generation.addEventListener("change", updateRuns);
        run.addEventListener("change", renderRecord);

        container.querySelectorAll(
            "[data-architecture]"
        ).forEach(button => {

            button.addEventListener("click", () => {

                arch.value = button.dataset.architecture;

                updateRuns();

                container.querySelector(".ra-experiments")
                    .scrollIntoView({
                        behavior: "smooth",
                        block: "start"
                    });
            });
        });

        updateRuns();
    }

    window.ResearchArchitectures = { mount };

})();
