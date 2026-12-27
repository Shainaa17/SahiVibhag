import { useState } from "react";
import { EXPERIMENT_FIGURES } from "../data/results.js";

const TAGS = ["All", "Optimization", "Activations", "Tuning", "Regularization", "Evaluation"];

export default function Experiments() {
  const [filter, setFilter] = useState("All");
  const visible = filter === "All"
    ? EXPERIMENT_FIGURES
    : EXPERIMENT_FIGURES.filter((f) => f.tag === filter);

  return (
    <section>
      <div className="page-header">
        <h1>Experiments</h1>
        <p>
          Original 300-dpi experimental graphs copied unchanged from{" "}
          <code>UCS551_SahiVibhag/08_experimental_results/figures/</code>.
        </p>
      </div>

      <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap", marginBottom: "1rem" }}>
        {TAGS.map((tag) => (
          <button
            key={tag}
            type="button"
            className={`nav-tab ${filter === tag ? "active" : ""}`}
            style={{ border: "1px solid var(--border)", background: filter === tag ? "var(--indigo-soft)" : "var(--surface)" }}
            onClick={() => setFilter(tag)}
          >
            {tag}
          </button>
        ))}
      </div>

      <div className="grid grid-2">
        {visible.map((fig) => (
          <article className="card fig-card" key={fig.file}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem" }}>
              <h2 style={{ marginBottom: 0 }}>{fig.title}</h2>
              <span className="badge badge-indigo">{fig.tag}</span>
            </div>
            <img src={`./figures/${fig.file}`} alt={fig.title} loading="lazy" />
            <p className="fig-note">{fig.note}</p>
          </article>
        ))}
      </div>
    </section>
  );
}
