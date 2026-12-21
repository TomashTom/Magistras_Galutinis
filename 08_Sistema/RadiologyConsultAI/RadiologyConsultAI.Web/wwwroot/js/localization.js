(() => {
    "use strict";

    const culture =
        document.documentElement.lang
            .toLowerCase()
            .startsWith("en")
            ? "en-US"
            : "lt-LT";

    const script = document.currentScript;

    const base = new URL(
        "../localization/",
        script.src
    );

    let dictionary = {};

    const missingKeys = new Set();

    async function load() {

        const response = await fetch(
            new URL(culture + ".json", base)
        );

        if (!response.ok) {
            throw new Error(
                "Localization dictionary unavailable: " + culture
            );
        }

        dictionary = await response.json();

        return true;
    }

    const ready = load().catch(error => {
        console.error("Localization:", error);
        return false;
    });

    function t(key, fallback = key) {

        if (Object.prototype.hasOwnProperty.call(dictionary, key)) {
            return dictionary[key];
        }

        missingKeys.add(key);

        return fallback;
    }

    function number(value, digits = 2) {

        if (value === null || value === undefined || value === "") {
            return t("common.notAvailable");
        }

        const numeric = Number(value);

        if (!Number.isFinite(numeric)) {
            return t("common.notAvailable");
        }

        return new Intl.NumberFormat(culture, {
            maximumFractionDigits: digits
        }).format(numeric);
    }

    function percent(value, digits = 2) {

        if (value === null || value === undefined || value === "") {
            return t("common.notAvailable");
        }

        const numeric = Number(value);

        if (!Number.isFinite(numeric)) {
            return t("common.notAvailable");
        }

        return new Intl.NumberFormat(culture, {
            style: "percent",
            minimumFractionDigits: digits,
            maximumFractionDigits: digits
        }).format(numeric);
    }

    window.RCLocalization = Object.freeze({
        culture,
        ready,
        t,
        number,
        percent,
        missingKeys: () => Array.from(missingKeys)
    });

})();
