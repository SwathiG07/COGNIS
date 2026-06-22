"use client";

import { useState, useRef } from "react";
import { useRouter } from "next/navigation";
import { UploadCloud, CheckCircle2, ArrowRight, Loader2 } from "lucide-react";
import { apiClient } from "@/lib/api-client";
import { toast } from "sonner";

export default function LandingPage() {
  const [file, setFile] = useState<File | null>(null);
  const [targetColumn, setTargetColumn] = useState("");
  const [isUploading, setIsUploading] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const router = useRouter();

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file || !targetColumn) {
      toast.error("Please provide both a file and target column.");
      return;
    }

    setIsUploading(true);
    const toastId = toast.loading("Initializing Autonomous Pipeline...");

    try {
      // 1. Create a Project
      const projectData = await apiClient.post<any>("/projects", { 
        name: "Demo Project", 
        description: "Uploaded from UI" 
      });
      const projectId = projectData.id;

      toast.loading("Uploading dataset for profiling...", { id: toastId });

      // 2. Upload Dataset
      const formData = new FormData();
      formData.append("file", file);
      formData.append("target_column", targetColumn);

      const datasetData = await apiClient.post<any>(`/projects/${projectId}/datasets`, formData, true);
      const datasetId = datasetData.id;

      toast.loading("Delegating to AI Manager...", { id: toastId });

      // 3. Start Pipeline
      const pipelineData = await apiClient.post<any>(`/pipelines/${projectId}/consult`, { 
        dataset_id: datasetId, 
        target_column: targetColumn 
      });

      toast.success("Pipeline launched successfully!", { id: toastId });
      router.push(`/pipeline/${pipelineData.run_id}`);
    } catch (err: any) {
      console.error(err);
      toast.error(err.message || "Failed to start pipeline. Please try again.", { id: toastId });
      setIsUploading(false);
    }
  };

  return (
    <main className="min-h-screen flex items-center justify-center bg-[#09090b] relative overflow-hidden">
      {/* Background Glow */}
      <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-[800px] h-[800px] bg-blue-600/10 blur-[120px] rounded-full pointer-events-none" />

      <div className="relative z-10 w-full max-w-4xl px-6 grid md:grid-cols-2 gap-12 items-center">
        {/* Left Column: Copy */}
        <div className="space-y-6">
          <div className="space-y-2">
            <h1 className="text-4xl md:text-5xl font-bold tracking-tight bg-gradient-to-br from-white to-white/60 bg-clip-text text-transparent">
              COGNIS
            </h1>
            <h2 className="text-xl md:text-2xl font-medium text-zinc-400">
              Autonomous Data Science Operating System
            </h2>
          </div>

          <p className="text-zinc-400 leading-relaxed">
            Upload a dataset and Cognis will act as your Senior AI Data Scientist.
          </p>

          <ul className="space-y-3">
            {[
              "Profile Data & Detect Leakage",
              "Provide Expert AI Consultation",
              "Train LightGBM & XGBoost Models",
              "Generate SHAP Explainability",
              "Write Executive Strategy Report",
            ].map((feature, i) => (
              <li key={i} className="flex items-center gap-3 text-sm text-zinc-300">
                <CheckCircle2 className="w-5 h-5 text-blue-500" />
                {feature}
              </li>
            ))}
          </ul>
        </div>

        {/* Right Column: Upload Card */}
        <div className="bg-zinc-900/50 border border-zinc-800 rounded-2xl p-8 backdrop-blur-xl shadow-2xl">
          <form onSubmit={handleUpload} className="space-y-6">
            
            {/* Drag & Drop Zone */}
            <div 
              className="border-2 border-dashed border-zinc-700 rounded-xl p-8 flex flex-col items-center justify-center gap-4 cursor-pointer hover:border-blue-500/50 hover:bg-blue-500/5 transition-all"
              onClick={() => fileInputRef.current?.click()}
            >
              <input 
                type="file" 
                ref={fileInputRef} 
                className="hidden" 
                accept=".csv,.parquet"
                onChange={(e) => setFile(e.target.files?.[0] || null)}
              />
              <div className="w-12 h-12 bg-zinc-800 rounded-full flex items-center justify-center">
                <UploadCloud className="w-6 h-6 text-zinc-400" />
              </div>
              <div className="text-center">
                <p className="text-sm font-medium text-zinc-200">
                  {file ? file.name : "Click to upload dataset"}
                </p>
                <p className="text-xs text-zinc-500 mt-1">CSV or Parquet up to 500MB</p>
              </div>
            </div>

            {/* Target Column Input */}
            <div className="space-y-2">
              <label className="text-sm font-medium text-zinc-300">Target Column</label>
              <input 
                type="text" 
                required
                value={targetColumn}
                onChange={(e) => setTargetColumn(e.target.value)}
                placeholder="e.g. Survived, Price, Target"
                className="w-full bg-zinc-950 border border-zinc-800 rounded-lg px-4 py-3 text-sm text-zinc-100 placeholder:text-zinc-600 focus:outline-none focus:ring-2 focus:ring-blue-500/50 transition-all"
              />
            </div>

            {/* Submit Button */}
            <button 
              type="submit"
              disabled={!file || !targetColumn || isUploading}
              className="w-full bg-white text-black hover:bg-zinc-200 font-medium rounded-lg px-4 py-3 flex items-center justify-center gap-2 transition-all disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {isUploading ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Processing Pipeline...
                </>
              ) : (
                <>
                  Launch Autonomous Agent
                  <ArrowRight className="w-4 h-4" />
                </>
              )}
            </button>
          </form>
        </div>
      </div>
    </main>
  );
}
