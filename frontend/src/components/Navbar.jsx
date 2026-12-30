const TABS = [
  { id: "overview", label: "Overview" },
  { id: "classify", label: "Live Classification" },
  { id: "performance", label: "Model Performance" },
  { id: "experiments", label: "Experiments" },
  { id: "admin", label: "Admin / Active Learning" },
  { id: "about", label: "About" },
];

export default function Navbar({ active, onChange }) {
  return (
    <header className="navbar">
      <div className="nav-inner">
        <div className="brand">
          <div className="brand-mark">SV</div>
          <div>
            <div className="brand-title">SahiVibhag</div>
            <div className="brand-sub">Hindi &amp; Punjabi Ministry Classification</div>
          </div>
        </div>
        <nav className="nav-tabs" aria-label="Primary navigation">
          {TABS.map((t) => (
            <button
              key={t.id}
              className={`nav-tab ${active === t.id ? "active" : ""}`}
              onClick={() => onChange(t.id)}
              type="button"
            >
              {t.label}
            </button>
          ))}
        </nav>
      </div>
    </header>
  );
}
