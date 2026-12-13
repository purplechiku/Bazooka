/**
 * API Client for Sentimix Sentiment Analysis Engine.
 * Connects to FastAPI backend at http://localhost:8000.
 */

const API_BASE = "http://localhost:8000/api";

export async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`, { method: "GET" });
    if (!res.ok) throw new Error("Health check failed");
    return await res.json();
  } catch (err) {
    return { status: "offline", error: err.message };
  }
}

export async function analyzeSentence(text, settings = {}) {
  const { threeClass = true, neutralThreshold = 0.54 } = settings;
  const res = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      three_class: threeClass,
      neutral_threshold: neutralThreshold,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Failed to analyze sentiment");
  }
  return await res.json();
}

export async function analyzeAspects(text, domain = "movie", settings = {}) {
  const { threeClass = true, neutralThreshold = 0.54 } = settings;
  const res = await fetch(`${API_BASE}/aspect`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      domain,
      three_class: threeClass,
      neutral_threshold: neutralThreshold,
    }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Failed to extract aspects");
  }
  return await res.json();
}

export async function fetchStreams(topic, source = "curated", settings = {}) {
  const { threeClass = true, neutralThreshold = 0.54 } = settings;
  const url = `${API_BASE}/streams?topic=${encodeURIComponent(topic)}&source=${source}&three_class=${threeClass}&neutral_threshold=${neutralThreshold}`;
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error("Failed to fetch stream data");
  }
  return await res.json();
}

export async function runBatchAnalysis(file = null, useDemo = false, settings = {}) {
  const { threeClass = true, neutralThreshold = 0.54 } = settings;
  const formData = new FormData();
  if (file) {
    formData.append("file", file);
  }
  formData.append("use_demo", useDemo ? "true" : "false");
  formData.append("three_class", threeClass ? "true" : "false");
  formData.append("neutral_threshold", neutralThreshold.toString());

  const res = await fetch(`${API_BASE}/batch`, {
    method: "POST",
    body: formData,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || "Batch analysis failed");
  }
  return await res.json();
}

export async function fetchBenchmarks() {
  const res = await fetch(`${API_BASE}/benchmarks`);
  if (!res.ok) throw new Error("Failed to fetch model benchmarks");
  return await res.json();
}

export function getReportImageUrl(filename) {
  return `${API_BASE}/reports/${filename}`;
}
