"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import { motion } from "framer-motion";
import { CheckCircle2, Circle, Loader2, Sparkles, Terminal, XCircle } from "lucide-react";
import { useParams } from "next/navigation";

type NodeStatus = "pending" | "running" | "completed" | "failed" | "partial_success";

interface TimelineNode {
  id: string;
  label: string;
  status: NodeStatus;
}

const INITIAL_TIMELINE: TimelineNode[] = [
  { id: "PROFILE", label: "Dataset Profiling", status: "pending" },
  { id: "LEAKAGE", label: "Leakage Detection", status: "pending" },
  { id: "CONSULTATION", label: "AI Consultation", status: "pending" },
  { id: "TRAINING", label: "Model Training", status: "pending" },
  { id: "EVALUATION", label: "Evaluation", status: "pending" },
  { id: "EXPLAINABILITY", label: "Explainability", status: "pending" },
  { id: "SUMMARY", label: "Executive Summary", status: "pending" },
];

export default function PipelinePage() {
  const router = useRouter();
  const params = useParams();
  const runId = params.runId as string;

  const [timeline, setTimeline] = useState<TimelineNode[]>(INITIAL_TIMELINE);
  const [commentary, setCommentary] = useState<{ id: string; text: string; time: string }[]>([]);

  const addCommentary = (text: string) => {
    setCommentary((prev) => [
      ...prev,
      {
        id: crypto.randomUUID(),
        text,
        time: new Date().toLocaleTimeString([], { hour12: false, hour: '2-digit', minute:'2-digit', second:'2-digit' }),
      },
    ]);
  };

  const updateNode = (id: string, status: NodeStatus) => {
    setTimeline((prev) =>
      prev.map((node) => (node.id === id ? { ...node, status } : node))
    );
  };

  useEffect(() => {
    if (!runId) return;

    addCommentary("System initialized. Awaiting pipeline start...");

    const sse = new EventSource(`http://localhost:8000/api/v1/pipelines/${runId}/stream`);

    sse.onmessage = (e) => {
      const data = JSON.parse(e.data);
      const type = data.type;
      const payload = typeof data.payload === 'string' ? JSON.parse(data.payload || '{}') : data.payload;

      switch (type) {
        case "PIPELINE_STARTED":
          addCommentary("Pipeline initialized. Starting Dataset Profiling...");
          updateNode("PROFILE", "running");
          break;

        case "PROFILE_COMPLETED":
          updateNode("PROFILE", "completed");
          updateNode("LEAKAGE", "running");
          addCommentary(`Dataset profiled. Detected ${payload?.row_count || '...'} records.`);
          addCommentary("Analyzing features for potential data leakage...");
          break;

        case "LEAKAGE_COMPLETED":
          updateNode("LEAKAGE", "completed");
          updateNode("CONSULTATION", "running");
          addCommentary(`Leakage analysis complete. Risk level: ${payload?.risk_level || 'Low'}.`);
          addCommentary("Delegating dataset to AI Strategy Manager...");
          break;

        case "CONSULTATION_COMPLETED":
          updateNode("CONSULTATION", "completed");
          updateNode("TRAINING", "running");
          addCommentary("AI Manager strategy formulated. Commencing model training...");
          break;

        case "TRAINING_COMPLETED":
        case "EVALUATION_COMPLETED": // They happen together in the current backend
          updateNode("TRAINING", "completed");
          updateNode("EVALUATION", "completed");
          updateNode("EXPLAINABILITY", "running");
          addCommentary("Candidate models evaluated. Compiling Leaderboard.");
          addCommentary("Calculating SHAP feature importance for the winning model...");
          break;

        case "EXPLAINABILITY_COMPLETED":
          updateNode("EXPLAINABILITY", "completed");
          updateNode("SUMMARY", "running");
          addCommentary("SHAP drivers isolated.");
          addCommentary("AI Manager drafting Executive Consulting Report...");
          break;

        case "PIPELINE_COMPLETED":
          updateNode("SUMMARY", "completed");
          addCommentary("Pipeline complete. Redirecting to Results Dashboard...");
          sse.close();
          setTimeout(() => {
            router.push(`/results/${runId}/overview`);
          }, 2000);
          break;

        case "PIPELINE_PARTIAL_SUCCESS":
          updateNode("SUMMARY", "partial_success");
          addCommentary("Pipeline completed with warnings (some reports unavailable). Redirecting...");
          sse.close();
          setTimeout(() => {
            router.push(`/results/${runId}/overview`);
          }, 2000);
          break;

        case "PIPELINE_FAILED":
          addCommentary("CRITICAL ERROR: Pipeline failed. Check logs.");
          sse.close();
          break;
      }
    };

    sse.onerror = () => {
      console.error("SSE Error occurred.");
      addCommentary("Connection lost or stream ended.");
      sse.close();
    };

    return () => {
      sse.close(); // Prevent memory leaks on unmount
    };
  }, [runId, router]);

  return (
    <div className="min-h-screen bg-[#09090b] text-zinc-50 flex flex-col items-center justify-center p-6">
      <div className="w-full max-w-5xl grid grid-cols-1 md:grid-cols-2 gap-8">
        
        {/* Left Pane: Timeline */}
        <div className="bg-zinc-900/40 border border-zinc-800 rounded-2xl p-8 backdrop-blur-xl">
          <h2 className="text-xl font-semibold mb-6 flex items-center gap-2">
            <Sparkles className="w-5 h-5 text-blue-400" />
            Autonomous Pipeline
          </h2>
          
          <div className="space-y-6">
            {timeline.map((node, idx) => (
              <div key={node.id} className="relative flex items-center gap-4">
                {/* Connecting Line */}
                {idx !== timeline.length - 1 && (
                  <div className={`absolute top-8 left-[11px] w-[2px] h-8 -z-10 transition-colors duration-500 ${
                    node.status === "completed" || node.status === "partial_success" ? "bg-blue-500/50" : "bg-zinc-800"
                  }`} />
                )}

                {/* Icon */}
                <div className={`w-6 h-6 rounded-full ${
                  node.status === "completed" || node.status === "partial_success" ? "bg-blue-500/50" : "bg-zinc-800"
                } relative z-10 flex items-center justify-center border border-zinc-800 transition-colors duration-300`}>
                  {(node.status === "completed" || node.status === "partial_success") && (
                    <CheckCircle2 className="w-5 h-5 text-blue-400" />
                  )}
                  {node.status === "running" && (
                    <div className="w-5 h-5 rounded-full border-2 border-blue-400 border-t-transparent animate-spin" />
                  )}
                  {node.status === "pending" && (
                    <div className="w-2 h-2 rounded-full bg-zinc-600" />
                  )}
                  {node.status === "failed" && (
                    <XCircle className="w-5 h-5 text-red-400" />
                  )}
                </div>

                {/* Label */}
                <div className="ml-4">
                  <h3 className={`text-sm font-medium transition-colors duration-300 ${
                  node.status === "completed" || node.status === "partial_success" ? "text-zinc-200" :
                  node.status === "running" ? "text-blue-400" :
                  "text-zinc-600"
                }`}>
                  {node.label}
                </h3>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Right Pane: Live Commentary */}
        <div className="bg-zinc-900/40 border border-zinc-800 rounded-2xl p-8 backdrop-blur-xl flex flex-col">
          <h2 className="text-xl font-semibold mb-6 flex items-center gap-2">
            <Terminal className="w-5 h-5 text-zinc-400" />
            AI Commentary
          </h2>

          <div className="flex-1 overflow-y-auto space-y-4 pr-2 custom-scrollbar">
            {commentary.map((c) => (
              <motion.div 
                key={c.id} 
                initial={{ opacity: 0, x: -10 }} 
                animate={{ opacity: 1, x: 0 }}
                className="text-sm font-mono"
              >
                <span className="text-zinc-600 mr-3">[{c.time}]</span>
                <span className="text-zinc-300">{c.text}</span>
              </motion.div>
            ))}
          </div>
        </div>

      </div>
    </div>
  );
}
