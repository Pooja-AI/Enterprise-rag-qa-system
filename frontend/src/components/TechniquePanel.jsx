import React, { useState } from "react";
import { Info, ChevronDown } from "lucide-react";

export default function TechniquePanel({ techniques, config, onChange }) {
  const [expandedKey, setExpandedKey] = useState(null);

  return (
    <div className="technique-panel">
      <div className="sidebar-header">
        <span className="eyebrow">Learning Mode</span>
        <h2>RAG Techniques</h2>
      </div>
      <p className="technique-panel-intro">
        Toggle individual techniques on or off and watch the pipeline trace change on the right.
      </p>

      <div className="technique-list">
        {techniques.map((t) => {
          const active = !!config[t.key];
          const expanded = expandedKey === t.key;
          return (
            <div key={t.key} className={`technique-row ${active ? "technique-row--active" : ""}`}>
              <div className="technique-row-top">
                <button
                  className="switch"
                  role="switch"
                  aria-checked={active}
                  onClick={() => onChange({ ...config, [t.key]: !active })}
                >
                  <span className="switch-thumb" />
                </button>
                <span className="technique-name">{t.name}</span>
                <button
                  className="icon-btn"
                  aria-label={`About ${t.name}`}
                  onClick={() => setExpandedKey(expanded ? null : t.key)}
                >
                  <Info size={14} />
                  <ChevronDown size={12} className={expanded ? "chev chev--open" : "chev"} />
                </button>
              </div>
              {expanded && <p className="technique-summary">{t.summary}</p>}
            </div>
          );
        })}
      </div>
    </div>
  );
}
