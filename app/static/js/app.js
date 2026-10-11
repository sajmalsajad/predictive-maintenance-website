const form = document.querySelector("#predict-form");
const button = document.querySelector("#predict-button");
const errorBox = document.querySelector("#form-error");

const numberFormat = new Intl.NumberFormat("en-IN");
const percent = value => `${(value * 100).toFixed(2)}%`;

async function apiGet(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Request failed (${response.status})`);
  return response.json();
}

async function checkHealth() {
  const dot = document.querySelector("#health-dot");
  const text = document.querySelector("#health-text");

  try {
    const result = await apiGet("/api/health");
    dot.classList.toggle("offline", !result.models_loaded);
    text.textContent = result.models_loaded ? "Models online" : "Models unavailable";
  } catch {
    dot.classList.add("offline");
    text.textContent = "API unavailable";
  }
}

async function loadMetrics() {
  const status = document.querySelector("#metrics-status");
  const tbody = document.querySelector("#model-metrics-body");
  const confusionArea = document.querySelector("#confusion-matrices");

  try {
    const data = await apiGet("/api/metrics");

    tbody.replaceChildren();

    for (const [name, values] of Object.entries(data.metrics)) {
      const row = document.createElement("tr");

      const cells = [
        name,
        percent(values.accuracy),
        percent(values.failure_precision),
        percent(values.failure_recall),
        percent(values.failure_f1),
        percent(values.average_precision)
      ];

      for (const value of cells) {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.append(cell);
      }

      tbody.append(row);
    }

    confusionArea.replaceChildren();

    for (const [name, values] of Object.entries(data.metrics)) {
      const [normal, failure] = values.confusion_matrix;
      const card = document.createElement("article");
      card.className = "confusion-card";

      const heading = document.createElement("h4");
      heading.textContent = name;
      card.append(heading);

      const table = document.createElement("table");
      const matrixRows = [
        ["Actual normal", normal[0], normal[1]],
        ["Actual failure", failure[0], failure[1]]
      ];

      const header = document.createElement("tr");
      for (const label of ["Actual class", "Pred. normal", "Pred. failure"]) {
        const th = document.createElement("th");
        th.textContent = label;
        header.append(th);
      }

      const thead = document.createElement("thead");
      thead.append(header);
      table.append(thead);

      const body = document.createElement("tbody");

      matrixRows.forEach((values, index) => {
        const row = document.createElement("tr");

        values.forEach((value, column) => {
          const cell = document.createElement(column === 0 ? "th" : "td");
          cell.textContent = column === 0 ? value : numberFormat.format(value);

          if (column > 0) {
            const correct = (index === 0 && column === 1) ||
                            (index === 1 && column === 2);
            cell.className = correct ? "correct" : "error";
          }

          row.append(cell);
        });

        body.append(row);
      });

      table.append(body);
      card.append(table);
      confusionArea.append(card);
    }

    status.textContent = `${numberFormat.format(data.testing_records)} held-out records`;
  } catch (error) {
    status.textContent = "Could not load evaluation results.";
    tbody.replaceChildren();

    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 6;
    cell.textContent = error.message;
    row.append(cell);
    tbody.append(row);

    confusionArea.textContent = "Evaluation data could not be loaded.";
  }
}

function showError(message) {
  errorBox.textContent = message;
  errorBox.hidden = false;
}

function showPrediction(data) {
  document.querySelector("#result-placeholder").hidden = true;
  document.querySelector("#prediction-result").hidden = false;

  const failure = data.prediction === 1;
  const banner = document.querySelector("#result-banner");

  banner.classList.toggle("failure", failure);
  document.querySelector("#result-symbol").textContent = failure ? "!" : "✓";
  document.querySelector("#result-status").textContent = data.status;
  document.querySelector("#result-model").textContent = data.model;
  document.querySelector("#result-class").textContent =
    failure ? "Class 1 — Failure" : "Class 0 — Normal";

  const warning = document.querySelector("#result-warning");
  warning.textContent = data.warning || "";
  warning.hidden = !data.warning;

  document.querySelector("#result-disclaimer").textContent = data.disclaimer;
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  errorBox.hidden = true;

  if (!form.reportValidity()) return;

  const payload = {
    Type: document.querySelector("#machine-type").value,
    "Air temperature [K]": Number(document.querySelector("#air-temperature").value),
    "Process temperature [K]": Number(document.querySelector("#process-temperature").value),
    "Rotational speed [rpm]": Number(document.querySelector("#rotational-speed").value),
    "Torque [Nm]": Number(document.querySelector("#torque").value),
    "Tool wear [min]": Number(document.querySelector("#tool-wear").value),
    model: document.querySelector("#model").value
  };

  button.disabled = true;
  button.textContent = "Analysing…";

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    const result = await response.json();

    if (!response.ok) {
      throw new Error(result.error || `Prediction failed (${response.status})`);
    }

    showPrediction(result);
  } catch (error) {
    showError(error.message || "Prediction could not be completed.");
  } finally {
    button.disabled = false;
    button.textContent = "Run prediction →";
  }
});

checkHealth();
loadMetrics();
