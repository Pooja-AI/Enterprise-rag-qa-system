const BASE = "/api";

async function handle(res) {
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`Request failed (${res.status}): ${body}`);
  }
  return res.json();
}

export async function fetchHealth() {
  return handle(await fetch(`${BASE}/health`));
}

export async function fetchDocuments() {
  return handle(await fetch(`${BASE}/documents`));
}

export async function uploadDocuments(files) {
  const formData = new FormData();
  for (const file of files) formData.append("files", file);
  return handle(
    await fetch(`${BASE}/documents/upload`, {
      method: "POST",
      body: formData,
    })
  );
}

export async function deleteDocument(docId) {
  return handle(await fetch(`${BASE}/documents/${docId}`, { method: "DELETE" }));
}

export async function fetchTechniques() {
  return handle(await fetch(`${BASE}/techniques`));
}

export async function askQuestion(question, techniqueConfig, docIds) {
  return handle(
    await fetch(`${BASE}/query`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        technique_config: techniqueConfig,
        doc_ids: docIds && docIds.length ? docIds : null,
      }),
    })
  );
}
