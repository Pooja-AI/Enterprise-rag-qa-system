import React, { useRef, useState } from "react";
import { FileText, Upload, Trash2, Loader2, CheckCircle2, XCircle } from "lucide-react";

export default function Sidebar({ documents, onUpload, onDelete, uploading, selectedDocIds, onToggleDoc }) {
  const inputRef = useRef(null);
  const [dragOver, setDragOver] = useState(false);

  const handleFiles = (fileList) => {
    const files = Array.from(fileList || []);
    if (files.length) onUpload(files);
  };

  return (
    <aside className="sidebar">
      <div className="sidebar-header">
        <span className="eyebrow">Knowledge Base</span>
        <h2>Documents</h2>
      </div>

      <div
        className={`dropzone ${dragOver ? "dropzone--active" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          handleFiles(e.dataTransfer.files);
        }}
        onClick={() => inputRef.current?.click()}
        role="button"
        tabIndex={0}
      >
        {uploading ? (
          <Loader2 className="spin" size={22} />
        ) : (
          <Upload size={22} />
        )}
        <p>
          <strong>Drop files</strong> or click to upload
        </p>
        <span className="dropzone-hint">.pdf · .docx · .txt · .md</span>
        <input
          ref={inputRef}
          type="file"
          multiple
          hidden
          accept=".pdf,.docx,.txt,.md"
          onChange={(e) => handleFiles(e.target.files)}
        />
      </div>

      <div className="doc-list">
        {documents.length === 0 && (
          <p className="empty-hint">No documents indexed yet. Upload something to build your knowledge base.</p>
        )}
        {documents.map((doc) => {
          const failed = doc.status.startsWith("failed");
          const checked = selectedDocIds.includes(doc.doc_id);
          return (
            <div key={doc.doc_id} className={`doc-item ${checked ? "doc-item--selected" : ""}`}>
              <label className="doc-item-main">
                <input
                  type="checkbox"
                  checked={checked}
                  onChange={() => onToggleDoc(doc.doc_id)}
                  disabled={failed}
                />
                <FileText size={16} className="doc-icon" />
                <div className="doc-meta">
                  <span className="doc-name" title={doc.filename}>{doc.filename}</span>
                  <span className="doc-sub">
                    {failed ? (
                      <><XCircle size={12} className="danger-text" /> failed</>
                    ) : (
                      <><CheckCircle2 size={12} className="success-text" /> {doc.num_chunks} chunks</>
                    )}
                  </span>
                </div>
              </label>
              <button className="icon-btn" onClick={() => onDelete(doc.doc_id)} aria-label={`Delete ${doc.filename}`}>
                <Trash2 size={14} />
              </button>
            </div>
          );
        })}
      </div>

      {documents.length > 0 && (
        <p className="doc-filter-hint">
          {selectedDocIds.length === 0
            ? "Searching across all documents."
            : `Searching within ${selectedDocIds.length} selected document${selectedDocIds.length > 1 ? "s" : ""}.`}
        </p>
      )}
    </aside>
  );
}
