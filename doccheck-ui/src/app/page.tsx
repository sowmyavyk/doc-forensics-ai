"use client";

import { useState, useEffect, useRef } from "react";

interface Template {
  name: string;
  count: number;
}

interface AnalysisResult {
  status: string;
  morph_score: number;
  document_type: string;
  processing_time_ms: number;
  detected_issues: string[];
}

type Tab = "train" | "analyze";

export default function Home() {
  const [activeTab, setActiveTab] = useState<Tab>("train");
  const [docName, setDocName] = useState("");
  const [sampleCount, setSampleCount] = useState(1);
  const [files, setFiles] = useState<(File | null)>([]);
  const [templates, setTemplates] = useState<Template[]>([]);
  const [analyzeFile, setAnalyzeFile] = useState<File | null>(null);
  const [analyzeTemplate, setAnalyzeTemplate] = useState("");
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [trainResult, setTrainResult] = useState<string | null>(null);
  
  const analyzeInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    loadTemplates();
  }, []);

  useEffect(() => {
    setFiles([]);
  }, [sampleCount]);

  const loadTemplates = async () => {
    try {
      const res = await fetch("http://localhost:8000/template/list");
      const data = await res.json();
      const templateList = Object.entries(data.templates || {}).map(([name, count]) => ({
        name,
        count: count as number,
      }));
      setTemplates(templateList);
      if (templateList.length > 0 && !analyzeTemplate) {
        setAnalyzeTemplate(templateList[0].name);
      }
    } catch (err) {
      console.error("Failed to load templates:", err);
    }
  };

  const addFile = (file: File) => {
    if (files.length < sampleCount) {
      setFiles([...files, file]);
    }
  };

  const removeFile = (index: number) => {
    const newFiles = files.filter((_, i) => i !== index);
    setFiles(newFiles);
  };

  const canTrain = docName.trim() !== "" && files.length === sampleCount;
  const uploadedCount = files.length;
  const remaining = sampleCount - uploadedCount;

  const handleTrain = async () => {
    if (!canTrain) return;
    
    setIsLoading(true);
    setTrainResult(null);

    const formData = new FormData();
    formData.append("document_type", docName.trim());
    files.forEach((file) => {
      if (file) formData.append("files", file);
    });

    try {
      const res = await fetch("http://localhost:8000/template/train-batch", {
        method: "POST",
        body: formData,
      });

      if (res.ok) {
        const data = await res.json();
        setTrainResult(`Success! Trained with ${data.sample_count} samples`);
        setDocName("");
        setFiles([]);
        loadTemplates();
        setTimeout(() => setActiveTab("analyze"), 1500);
      } else {
        const err = await res.json();
        setTrainResult(`Error: ${err.detail || "Training failed"}`);
      }
    } catch (err) {
      setTrainResult(`Error: ${err instanceof Error ? err.message : "Unknown error"}`);
    } finally {
      setIsLoading(false);
    }
  };

  const handleAnalyze = async () => {
    if (!analyzeFile || !analyzeTemplate) return;

    setIsLoading(true);
    setResult(null);

    const formData = new FormData();
    formData.append("file", analyzeFile);
    formData.append("document_type", analyzeTemplate);

    try {
      const res = await fetch("http://localhost:8000/forensic/analyze", {
        method: "POST",
        body: formData,
      });

      if (res.ok) {
        const data = await res.json();
        setResult({
          status: data.decision,
          morph_score: 1 - data.confidence,
          document_type: data.document_type,
          processing_time_ms: 0,
          detected_issues: data.anomalies?.map((a: { description: string }) => a.description) || [],
        });
      } else {
        setResult({
          status: "ERROR",
          morph_score: 1,
          document_type: "unknown",
          processing_time_ms: 0,
          detected_issues: ["Analysis failed"],
        });
      }
    } catch (err) {
      setResult({
        status: "ERROR",
        morph_score: 1,
        document_type: "unknown",
        processing_time_ms: 0,
        detected_issues: [err instanceof Error ? err.message : "Unknown error"],
      });
    } finally {
      setIsLoading(false);
    }
  };

  const deleteTemplate = async (name: string) => {
    if (!confirm(`Delete "${name}" template?`)) return;
    
    try {
      await fetch(`http://localhost:8000/template/delete/${encodeURIComponent(name)}`, {
        method: "DELETE",
      });
      loadTemplates();
    } catch (err) {
      console.error("Failed to delete:", err);
    }
  };

  return (
    <div className="min-h-screen p-4 md:p-8">
      <div className="max-w-2xl mx-auto">
        {/* Header */}
        <header className="text-center mb-8">
          <h1 className="text-3xl font-semibold tracking-tight">DocCheck</h1>
          <p className="text-[var(--text-muted)] mt-1">Document template training & verification</p>
        </header>

        {/* Tabs */}
        <div className="flex gap-2 p-1.5 bg-white rounded-xl border border-[var(--border)] mb-6">
          {(["train", "analyze"] as Tab[]).map((tab) => (
            <button
              key={tab}
              onClick={() => setActiveTab(tab)}
              className={`tab-btn flex-1 py-3 px-4 rounded-lg text-sm font-medium transition-all ${
                activeTab === tab
                  ? "active"
                  : "text-[var(--text-muted)] hover:bg-[var(--bg)]"
              }`}
            >
              {tab.charAt(0).toUpperCase() + tab.slice(1)}
            </button>
          ))}
        </div>

        {/* Train Panel */}
        {activeTab === "train" && (
          <div className="bg-white rounded-2xl p-6 border border-[var(--border)]">
            <div className="space-y-6">
              <div className="grid grid-cols-2 gap-4">
                <div>
                  <label className="block text-sm font-medium mb-2">Document Name</label>
                  <input
                    type="text"
                    value={docName}
                    onChange={(e) => setDocName(e.target.value)}
                    placeholder="e.g., FIU Report"
                    className="w-full px-4 py-3 rounded-xl border border-[var(--border)] bg-[var(--bg)] text-base focus:outline-none focus:border-[var(--accent)]"
                  />
                </div>
                <div>
                  <label className="block text-sm font-medium mb-2">Sample Count</label>
                  <input
                    type="number"
                    value={sampleCount}
                    onChange={(e) => setSampleCount(Math.max(1, parseInt(e.target.value) || 1))}
                    min="1"
                    max="50"
                    className="w-full px-4 py-3 rounded-xl border border-[var(--border)] bg-[var(--bg)] text-base focus:outline-none focus:border-[var(--accent)]"
                  />
                </div>
              </div>

              {/* Progress */}
              <div className="bg-[var(--bg)] rounded-xl p-4">
                <div className="flex justify-between items-center mb-2">
                  <span className="text-sm font-medium">
                    {uploadedCount} / {sampleCount} samples
                  </span>
                  <span className="text-xs text-[var(--text-muted)]">
                    {remaining > 0 ? `${remaining} remaining` : "Complete!"}
                  </span>
                </div>
                <div className="h-2 bg-[var(--border)] rounded-full overflow-hidden">
                  <div 
                    className="h-full bg-[var(--success)] transition-all duration-300"
                    style={{ width: `${(uploadedCount / sampleCount) * 100}%` }}
                  />
                </div>
              </div>

              {/* Uploaded Files */}
              {files.length > 0 && (
                <div>
                  <label className="block text-sm font-medium mb-2">Uploaded Samples</label>
                  <div className="flex flex-wrap gap-3">
                    {files.map((file, i) => (
                      <div key={i} className="relative group">
                        <div className="w-20 h-20 rounded-xl overflow-hidden border-2 border-[var(--success)]">
                          <img
                            src={URL.createObjectURL(file)}
                            alt={`Sample ${i + 1}`}
                            className="w-full h-full object-cover"
                          />
                        </div>
                        <button
                          onClick={() => removeFile(i)}
                          className="absolute -top-2 -right-2 w-6 h-6 bg-[var(--error)] text-white rounded-full text-xs flex items-center justify-center opacity-0 group-hover:opacity-100 transition-opacity"
                        >
                          ×
                        </button>
                        <span className="absolute -bottom-1 left-1/2 -translate-x-1/2 text-[10px] font-medium bg-[var(--success)] text-white px-1.5 py-0.5 rounded">
                          {String(i + 1).padStart(3, "0")}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Upload Area - Only show if not complete */}
              {files.length < sampleCount && (
                <div
                  className="border-2 border-dashed border-[var(--border)] rounded-xl p-8 text-center cursor-pointer hover:border-[var(--text-muted)] transition-colors"
                  onClick={() => document.getElementById("dynamic-file-input")?.click()}
                >
                  <input
                    id="dynamic-file-input"
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (file) {
                        addFile(file);
                        e.target.value = "";
                      }
                    }}
                  />
                  <div className="w-12 h-12 mx-auto mb-3 rounded-full bg-[var(--bg)] flex items-center justify-center">
                    <svg className="w-6 h-6 text-[var(--text-muted)]" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 4v16m8-8H4" />
                    </svg>
                  </div>
                  <p className="text-sm font-medium">Click to add sample</p>
                  <p className="text-xs text-[var(--text-muted)] mt-1">
                    {files.length === 0 ? `Upload ${sampleCount} genuine documents` : `Add ${remaining} more`}
                  </p>
                </div>
              )}

              <button
                onClick={handleTrain}
                disabled={!canTrain || isLoading}
                className="w-full py-4 rounded-xl bg-[var(--accent)] text-white font-medium text-base disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2"
              >
                {isLoading ? (
                  <>
                    <span className="spinner w-5 h-5" />
                    Training...
                  </>
                ) : (
                  "Train Template"
                )}
              </button>

              {trainResult && !trainResult.startsWith("Error") && (
                <button
                  onClick={() => setActiveTab("analyze")}
                  className="w-full py-4 rounded-xl bg-[var(--success)] text-white font-medium text-base flex items-center justify-center gap-2"
                >
                  Next: Analyze Document
                  <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M13 7l5 5m0 0l-5 5m5-5H6" />
                  </svg>
                </button>
              )}

              {trainResult && (
                <div
                  className={`p-4 rounded-xl text-sm ${
                    trainResult.startsWith("Error")
                      ? "bg-red-50 text-[var(--error)]"
                      : "bg-green-50 text-[var(--success)]"
                  }`}
                >
                  {trainResult}
                </div>
              )}
            </div>
          </div>
        )}

        {/* Analyze Panel */}
        {activeTab === "analyze" && (
          <div className="bg-white rounded-2xl p-6 border border-[var(--border)]">
            <div className="space-y-6">
              <div>
                <label className="block text-sm font-medium mb-2">Select Template</label>
                {templates.length > 0 ? (
                  <select
                    value={analyzeTemplate}
                    onChange={(e) => setAnalyzeTemplate(e.target.value)}
                    className="w-full px-4 py-3 rounded-xl border border-[var(--border)] bg-[var(--bg)] text-base focus:outline-none focus:border-[var(--accent)]"
                  >
                    {templates.map((t) => (
                      <option key={t.name} value={t.name}>
                        {t.name.replace(/_/g, " ")} ({t.count} samples)
                      </option>
                    ))}
                  </select>
                ) : (
                  <p className="text-[var(--text-muted)] text-sm py-3">
                    No templates trained yet.{" "}
                    <button onClick={() => setActiveTab("train")} className="underline">
                      Train one first
                    </button>
                  </p>
                )}
              </div>

              <div>
                <label className="block text-sm font-medium mb-2">Upload Document to Verify</label>
                <div
                  className={`border-2 border-dashed rounded-xl p-8 text-center cursor-pointer transition-colors ${
                    analyzeFile
                      ? "border-[var(--success)] bg-green-50"
                      : "border-[var(--border)] hover:border-[var(--text-muted)]"
                  }`}
                  onClick={() => !analyzeFile && analyzeInputRef.current?.click()}
                >
                  <input
                    ref={analyzeInputRef}
                    type="file"
                    accept="image/*,.pdf"
                    className="hidden"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (file) setAnalyzeFile(file);
                    }}
                  />
                  {analyzeFile ? (
                    <div className="flex items-center gap-4">
                      <div className="w-16 h-16 rounded-lg overflow-hidden border border-[var(--border)]">
                        <img
                          src={URL.createObjectURL(analyzeFile)}
                          alt="Document"
                          className="w-full h-full object-contain"
                        />
                      </div>
                      <div className="text-left flex-1">
                        <p className="font-medium text-sm truncate">{analyzeFile.name}</p>
                        <p className="text-xs text-[var(--text-muted)]">
                          {(analyzeFile.size / 1024).toFixed(1)} KB
                        </p>
                      </div>
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          setAnalyzeFile(null);
                        }}
                        className="w-8 h-8 bg-[var(--error)] text-white rounded-full text-sm flex items-center justify-center"
                      >
                        ×
                      </button>
                    </div>
                  ) : (
                    <>
                      <div className="w-12 h-12 mx-auto mb-3 rounded-full bg-[var(--bg)] flex items-center justify-center">
                        <svg className="w-6 h-6 text-[var(--text-muted)]" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M7 16a4 4 0 01-.88-7.903A5 5 0 1115.9 6L16 6a5 5 0 011 9.9M15 13l-3-3m0 0l-3 3m3-3v12" />
                        </svg>
                      </div>
                      <p className="text-sm font-medium">Click to upload document</p>
                      <p className="text-xs text-[var(--text-muted)] mt-1">JPG, PNG, or PDF</p>
                    </>
                  )}
                </div>
              </div>

              <button
                onClick={handleAnalyze}
                disabled={!analyzeFile || !analyzeTemplate || isLoading}
                className="w-full py-4 rounded-xl bg-[var(--accent)] text-white font-medium text-base disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center gap-2"
              >
                {isLoading ? (
                  <>
                    <span className="spinner w-5 h-5" />
                    Analyzing...
                  </>
                ) : (
                  "Analyze Document"
                )}
              </button>

              {result && (
                <div className="mt-6 space-y-4">
                  <div className="flex items-center justify-between p-4 bg-[var(--bg)] rounded-xl">
                    <div>
                      <p className="text-3xl font-semibold">
                        {((1 - result.morph_score) * 100).toFixed(0)}%
                      </p>
                      <p className="text-xs text-[var(--text-muted)] uppercase tracking-wide">Confidence</p>
                    </div>
                    <span
                      className={`px-4 py-2 rounded-full text-sm font-medium ${
                        result.status === "APPROVED"
                          ? "bg-green-100 text-[var(--success)]"
                          : result.status === "REJECTED"
                          ? "bg-red-100 text-[var(--error)]"
                          : "bg-yellow-100 text-[var(--warning)]"
                      }`}
                    >
                      {result.status}
                    </span>
                  </div>

                  {result.detected_issues.length > 0 && (
                    <div>
                      <p className="text-sm font-medium mb-2">Detected Issues</p>
                      <div className="space-y-2">
                        {result.detected_issues.map((issue, i) => (
                          <div key={i} className="p-3 bg-[var(--bg)] rounded-lg text-sm">
                            {issue}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        )}

        {/* Footer */}
        <footer className="mt-8 text-center text-xs text-[var(--text-muted)]">
          <a href="http://localhost:8000/docs" className="underline" target="_blank">
            API Documentation
          </a>
        </footer>
      </div>
    </div>
  );
}
