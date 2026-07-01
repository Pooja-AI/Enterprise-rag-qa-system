import React, { useEffect, useState, useCallback } from "react";
import { BrainCircuit, PanelRightClose, PanelRightOpen } from "lucide-react";
import "./App.css";
import Sidebar from "./components/Sidebar.jsx";
import TechniquePanel from "./components/TechniquePanel.jsx";
import ChatWindow from "./components/ChatWindow.jsx";
import PipelineInspector from "./components/PipelineInspector.jsx";
import { fetchDocuments, uploadDocuments, deleteDocument, fetchTechniques, askQuestion } from "./api.js";

const DEFAULT_CONFIG = {
  use_hybrid_search: true,
  use_query_expansion: false,
  use_hyde: false,
  use_multi_query: false,
  use_reranking: true,
  use_contextual_compression: false,
  use_small_to_big: false,
  top_k: 5,
};

export default function App() {
  const [documents, setDocuments] = useState([]);
  const [selectedDocIds, setSelectedDocIds] = useState([]);
  const [uploading, setUploading] = useState(false);
  const [techniques, setTechniques] = useState([]);
  const [config, setConfig] = useState(DEFAULT_CONFIG);
  const [messages, setMessages] = useState([]);
  const [loading, setLoading] = useState(false);
  const [lastResult, setLastResult] = useState(null);
  const [inspectorOpen, setInspectorOpen] = useState(true);

  const loadDocuments = useCallback(async () => {
    try {
      setDocuments(await fetchDocuments());
    } catch (e) {
      console.error(e);
    }
  }, []);

  useEffect(() => {
    loadDocuments();
    fetchTechniques().then(setTechniques).catch(console.error);
  }, [loadDocuments]);

  const handleUpload = async (files) => {
    setUploading(true);
    try {
      await uploadDocuments(files);
      await loadDocuments();
    } catch (e) {
      console.error(e);
      alert("Upload failed: " + e.message);
    } finally {
      setUploading(false);
    }
  };

  const handleDelete = async (docId) => {
    await deleteDocument(docId);
    setSelectedDocIds((prev) => prev.filter((id) => id !== docId));
    await loadDocuments();
  };

  const toggleDoc = (docId) => {
    setSelectedDocIds((prev) => (prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]));
  };

  const handleSend = async (question) => {
    setMessages((prev) => [...prev, { role: "user", content: question }, { role: "assistant", content: "", loading: true }]);
    setLoading(true);
    setLastResult(null);
    try {
      const result = await askQuestion(question, config, selectedDocIds);
      setLastResult(result);
      setMessages((prev) => {
        const copy = [...prev];
        copy[copy.length - 1] = { role: "assistant", content: result.answer };
        return copy;
      });
    } catch (e) {
      setMessages((prev) => {
        const copy = [...prev];
        copy[copy.length - 1] = { role: "assistant", content: `⚠️ ${e.message}` };
        return copy;
      });
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <BrainCircuit size={20} className="accent-text" />
          <div>
            <h1>Enterprise Knowledge Base Q&amp;A</h1>
            <span className="brand-sub">Retrieval-Augmented Generation, end to end</span>
          </div>
        </div>
        <button className="icon-btn icon-btn--labeled" onClick={() => setInspectorOpen((v) => !v)}>
          {inspectorOpen ? <PanelRightClose size={16} /> : <PanelRightOpen size={16} />}
          <span>{inspectorOpen ? "Hide" : "Show"} Pipeline</span>
        </button>
      </header>

      <div className={`app-body ${inspectorOpen ? "" : "app-body--inspector-collapsed"}`}>
        <div className="left-column">
          <Sidebar
            documents={documents}
            onUpload={handleUpload}
            onDelete={handleDelete}
            uploading={uploading}
            selectedDocIds={selectedDocIds}
            onToggleDoc={toggleDoc}
          />
          <TechniquePanel techniques={techniques} config={config} onChange={setConfig} />
        </div>

        <ChatWindow messages={messages} onSend={handleSend} loading={loading} hasDocuments={documents.length > 0} />

        {inspectorOpen && <PipelineInspector result={lastResult} pending={loading} />}
      </div>
    </div>
  );
}
