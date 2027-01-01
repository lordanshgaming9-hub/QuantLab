const content = document.getElementById("content");
const title = document.getElementById("page-title");
const connection = document.getElementById("connection-status");
let navigationVersion = 0;

function escapeHtml(value) {
    return String(value ?? "—").replace(/[&<>"']/g, char => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;",
        '"': "&quot;", "'": "&#39;"
    })[char]);
}

async function api(path, options = {}) {
    const response = await fetch(path, options);
    const data = await response.json();
    if (!response.ok) {
        throw new Error(typeof data.detail === "string"
            ? data.detail : `API error: ${response.status}`);
    }
    return data;
}

function panel(heading, body) {
    return `<div class="panel"><h2 class="section-title">${escapeHtml(heading)}</h2>${body}</div>`;
}

function table(headers, rows) {
    return `<table><thead><tr>${headers.map(x => `<th>${escapeHtml(x)}</th>`).join("")}</tr></thead>
    <tbody>${rows.map(row => `<tr>${row.map(x =>
        `<td>${x && typeof x === "object" && x.html !== undefined
            ? x.html : escapeHtml(x)}</td>`
    ).join("")}</tr>`).join("")}</tbody></table>`;
}

function showError(error) {
    content.innerHTML = `<div class="panel error">Unable to load data: ${escapeHtml(error.message)}</div>`;
}

async function overview(currentNavigation) {
    const [health, datasets, experiments] = await Promise.all([
        api("/"), api("/datasets/"), api("/experiments/")
    ]);

    if (currentNavigation !== navigationVersion) return;

    const datasetList = datasets.datasets || [];
    const experimentList = experiments.experiments || [];

    content.innerHTML = `
        <div class="grid">
            <div class="panel"><div class="metric-label">SYSTEM STATUS</div>
                <div class="metric-value success">${escapeHtml(health.status).toUpperCase()}</div></div>
            <div class="panel"><div class="metric-label">REGISTERED DATASETS</div>
                <div class="metric-value">${datasetList.length}</div></div>
            <div class="panel"><div class="metric-label">EXPERIMENTS</div>
                <div class="metric-value">${experimentList.length}</div></div>
        </div>
        ${panel("Recent datasets", table(
            ["ID", "Filename", "Version", "Rows"],
            datasetList.slice(0, 8).map(d => [d.id, d.filename, d.version, d.row_count])
        ))}
        ${panel("Recent experiments", table(
            ["ID", "Name", "Dataset", "Version"],
            experimentList.slice(0, 8).map(e => [e.id, e.name, e.dataset_id, e.code_version])
        ))}
    `;
}

async function datasetsView(currentNavigation) {
    const result = await api("/datasets/");
    if (currentNavigation !== navigationVersion) return;
    const items = result.datasets || [];

    content.innerHTML = panel("Registered datasets", table(
        ["ID", "Filename", "Version", "Rows", "Actions"],
        items.map(d => [
            d.id, d.filename, d.version, d.row_count,
            {html: `<button class="action-button" data-analyse="${escapeHtml(encodeURIComponent(d.filename))}">Analyse</button>`}
        ])
    ));

    content.querySelectorAll("[data-analyse]").forEach(button => {
        button.addEventListener("click", () =>
            analyseDataset(decodeURIComponent(button.dataset.analyse))
        );
    });
}

async function analyseDataset(filename) {
    const currentNavigation = ++navigationVersion;
    try {
        const [analytics, risk] = await Promise.all([
            api(`/datasets/${encodeURIComponent(filename)}/analytics`),
            api(`/datasets/${encodeURIComponent(filename)}/risk`)
        ]);

        if (currentNavigation !== navigationVersion) return;

        content.innerHTML = `
            ${panel("Dataset analytics", `<p>${escapeHtml(filename)}</p><pre id="analytics-result"></pre>`)}
            ${panel("Risk analysis", `<pre id="risk-result"></pre>`)}
            <button class="action-button" id="back-datasets">Back to datasets</button>
        `;
        document.getElementById("analytics-result").textContent = JSON.stringify(analytics, null, 2);
        document.getElementById("risk-result").textContent = JSON.stringify(risk, null, 2);
        document.getElementById("back-datasets").onclick = () => navigate("datasets");
    } catch (error) {
        if (currentNavigation === navigationVersion) showError(error);
    }
}

async function experimentsView(currentNavigation) {
    const result = await api("/experiments/");
    if (currentNavigation !== navigationVersion) return;
    const items = result.experiments || [];

    content.innerHTML = panel("Experiment registry", table(
        ["ID", "Name", "Dataset ID", "Code version"],
        items.map(e => [e.id, e.name, e.dataset_id, e.code_version])
    ));
}

function portfolioView() {
    content.innerHTML = `
        ${panel("Portfolio research", `
            <p class="muted">Enter periodic asset returns as JSON arrays. All assets must have the same number of observations.</p>
            <label for="asset-returns">Asset returns</label>
            <textarea id="asset-returns" rows="7" style="width:100%;margin:10px 0;font-family:monospace;">{
  "Asset A": [0.01, 0.02, -0.01, 0.015],
  "Asset B": [0.005, -0.01, 0.02, 0.01]
}</textarea>
            <label for="portfolio-weights">Portfolio weights</label>
            <textarea id="portfolio-weights" rows="3" style="width:100%;margin:10px 0;font-family:monospace;">{
  "Asset A": 0.6,
  "Asset B": 0.4
}</textarea>
            <button class="action-button" id="run-portfolio">Run analysis</button>
            <p class="muted">Weights must match the asset names. Returns should be decimals, not percentages.</p>
            <div id="portfolio-results"></div>
        `)}
    `;

    document.getElementById("run-portfolio").addEventListener("click", runPortfolioAnalysis);
}

async function runPortfolioAnalysis() {
    const currentNavigation = navigationVersion;
    const button = document.getElementById("run-portfolio");
    const results = document.getElementById("portfolio-results");

    try {
        const assetReturns = JSON.parse(document.getElementById("asset-returns").value);
        const weights = JSON.parse(document.getElementById("portfolio-weights").value);

        button.disabled = true;
        button.textContent = "ANALYSING...";
        results.textContent = "Running portfolio analysis...";

        const payload = JSON.stringify({asset_returns: assetReturns, weights});
        const returnsPayload = JSON.stringify({asset_returns: assetReturns});

        const [analysis, correlation, covariance] = await Promise.all([
            api("/portfolio/analyse", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: payload
            }),
            api("/portfolio/correlation", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: returnsPayload
            }),
            api("/portfolio/covariance", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: returnsPayload
            })
        ]);

        if (currentNavigation !== navigationVersion) return;

        results.innerHTML = `
            ${panel("Portfolio metrics", `<pre id="portfolio-metrics"></pre>`)}
            ${panel("Correlation matrix", `<pre id="correlation-result"></pre>`)}
            ${panel("Annualised covariance matrix", `<pre id="covariance-result"></pre>`)}
        `;
        document.getElementById("portfolio-metrics").textContent =
            JSON.stringify(analysis, null, 2);
        document.getElementById("correlation-result").textContent =
            JSON.stringify(correlation.correlation_matrix, null, 2);
        document.getElementById("covariance-result").textContent =
            JSON.stringify(covariance.covariance_matrix, null, 2);
    } catch (error) {
        if (currentNavigation === navigationVersion) {
            results.textContent = `Analysis failed: ${error.message}`;
        }
    } finally {
        if (currentNavigation === navigationVersion) {
            button.disabled = false;
            button.textContent = "Run analysis";
        }
    }
}

async function navigate(view) {
    const currentNavigation = ++navigationVersion;

    document.querySelectorAll(".nav-item").forEach(button =>
        button.classList.toggle("active", button.dataset.view === view)
    );

    const names = {
        overview: "Overview",
        datasets: "Datasets",
        portfolio: "Portfolio",
        experiments: "Experiments"
    };

    title.textContent = names[view] || "Overview";

    try {
        if (view === "overview") await overview(currentNavigation);
        else if (view === "datasets") await datasetsView(currentNavigation);
        else if (view === "experiments") await experimentsView(currentNavigation);
        else portfolioView();
    } catch (error) {
        if (currentNavigation === navigationVersion) showError(error);
    }
}

document.querySelectorAll(".nav-item").forEach(button => {
    button.addEventListener("click", () => navigate(button.dataset.view));
});

async function initialise() {
    try {
        await api("/");
        connection.textContent = "API CONNECTED";
        await navigate("overview");
    } catch (error) {
        connection.textContent = "API OFFLINE";
        showError(error);
    }
}

initialise();
