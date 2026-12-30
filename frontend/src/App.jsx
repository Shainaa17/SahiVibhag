import { useState } from "react";
import Navbar from "./components/Navbar.jsx";
import Overview from "./components/Overview.jsx";
import LiveClassifier from "./components/LiveClassifier.jsx";
import Performance from "./components/Performance.jsx";
import Experiments from "./components/Experiments.jsx";
import AdminDashboard from "./pages/AdminDashboard/AdminDashboard.jsx";
import About from "./components/About.jsx";

export default function App() {
  const [tab, setTab] = useState("overview");

  return (
    <div className="app-shell">
      <Navbar active={tab} onChange={setTab} />
      <main className="container">
        {tab === "overview" && <Overview onNavigate={setTab} />}
        {tab === "classify" && <LiveClassifier />}
        {tab === "performance" && <Performance />}
        {tab === "experiments" && <Experiments />}
        {tab === "admin" && <AdminDashboard />}
        {tab === "about" && <About />}
      </main>
      <footer className="footer">
        SahiVibhag &middot; UCS551 Mini-Project &middot; Data source: Press Information Bureau (PIB), Government of India
      </footer>
    </div>
  );
}
