import React, { useState } from "react";
import { Terminal, FileSearch, ChevronRight } from "lucide-react";

function ScoreBadge({ label, value }) {
  if (value === null || value === undefined) return null;
  return (
    <span className="score-badge">
      {label} <strong>{value.toFixed(3)}</strong>
    </span>
  );
}

export default function PipelineInspector({ result, pending }) {
  const [openChunk, setOpenChunk] = useState(null);

  if (!result && !pending) {
    return (
      <aside className="inspector">
        <div className="sidebar-header">
          <span className="eyebrow">Pipeline Inspector</span>
          <h2>How it works</h2>
        </div>
        <p className="empty-hint">
          Ask a question to see a live, step-by-step trace of the retrieval and generation pipeline here.
        </p>
      </aside>
    );
  }

  return (
    <aside className="inspector">
      <div className="sidebar-header">
        <span className="eyebrow">Pipeline Inspector</span>
        <h2>Trace</h2>
      </div>

      <div className="trace-log">
        {pending && !result && (
          <div className="trace-step trace-step--pending">
            <Terminal size={13} />
            <span>Running pipeline…</span>
          </div>
        )}
        {result?.trace?.map((step, i) => (
          <div className="trace-step" key={i} style={{ animationDelay: `${i * 60}ms` }}>
            <div className="trace-dot" />
            <div className="trace-step-body">
              <span className="trace-step-name">{step.step}</span>
              <span className="trace-step-detail">{step.detail}</span>
            </div>
          </div>
        ))}
      </div>

      {result?.generated_queries && (
        <div className="inspector-block">
          <span className="eyebrow">Generated Queries</span>
          <ul className="mono-list">
            {result.generated_queries.map((q, i) => (
              <li key={i}>{q}</li>
            ))}
          </ul>
        </div>
      )}

      {result?.hyde_document && (
        <div className="inspector-block">
          <span className="eyebrow">HyDE Hypothetical Passage</span>
          <p className="hyde-text">{result.hyde_document}</p>
        </div>
      )}

      {result?.sources?.length > 0 && (
        <div className="inspector-block">
          <span className="eyebrow">
            <FileSearch size={12} style={{ verticalAlign: "-2px", marginRight: 4 }} />
            Sources ({result.sources.length})
          </span>
          <div className="source-list">
            {result.sources.map((s, i) => {
              const open = openChunk === s.chunk_id;
              return (
                <div className="source-card" key={s.chunk_id}>
                  <button className="source-card-head" onClick={() => setOpenChunk(open ? null : s.chunk_id)}>
                    <ChevronRight size={12} className={open ? "chev chev--open" : "chev"} />
                    <span className="source-index">[{i + 1}]</span>
                    <span className="source-filename" title={s.filename}>{s.filename}</span>
                  </button>
                  {open && (
                    <div className="source-card-body">
                      <p>{s.text}</p>
                      <div className="score-row">
                        <ScoreBadge label="dense" value={s.dense_score} />
                        <ScoreBadge label="sparse" value={s.sparse_score} />
                        <ScoreBadge label="fused" value={s.fused_score} />
                        <ScoreBadge label="rerank" value={s.rerank_score} />
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </aside>
  );
}
