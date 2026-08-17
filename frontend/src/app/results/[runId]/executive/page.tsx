"use client";

import { useParams } from "next/navigation";
import { FileText, Briefcase, AlertTriangle, Lightbulb, CheckCircle2, FileX } from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import { apiClient } from "@/lib/api-client";
import { Skeleton } from "@/components/ui/skeleton";

export default function ExecutiveReportPage() {
  const params = useParams();
  const runId = params.runId as string;

  const { data, isLoading } = useQuery({
    queryKey: ['executive-summary', runId],
    queryFn: () => apiClient.get<any>(`/pipelines/${runId}/executive-summary`),
  });

  if (isLoading) {
    return (
      <div className="space-y-8">
        <Skeleton className="h-16 w-1/2" />
        <Skeleton className="h-64 w-full" />
        <div className="grid md:grid-cols-2 gap-8">
          <Skeleton className="h-96 w-full" />
          <div className="space-y-8">
            <Skeleton className="h-48 w-full" />
            <Skeleton className="h-48 w-full" />
          </div>
        </div>
      </div>
    );
  }

  if (!data?.project_overview) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[60vh] text-center space-y-4">
        <div className="w-16 h-16 bg-zinc-900 border border-zinc-800 rounded-full flex items-center justify-center">
          <FileX className="w-8 h-8 text-zinc-500" />
        </div>
        <h2 className="text-xl font-bold text-white">Report Generation Failed</h2>
        <p className="text-zinc-400">The AI Manager could not synthesize the executive report.</p>
      </div>
    );
  }

  return (
    <div className="space-y-8 animate-in fade-in slide-in-from-bottom-4 duration-700 pb-20">
      <div className="border-b border-zinc-800 pb-6 mb-8">
        <h1 className="text-3xl font-bold text-white tracking-tight flex items-center gap-3">
          <FileText className="w-8 h-8 text-blue-500" />
          Executive Strategy Report
        </h1>
        <p className="text-zinc-400 mt-2 text-lg">Prepared by Cognis Autonomous Data Scientist</p>
      </div>

      {/* OVERVIEW */}
      <div className="bg-zinc-900/20 border border-zinc-800 rounded-2xl p-8 backdrop-blur-xl">
        <h2 className="text-xl font-semibold mb-4 text-zinc-100 flex items-center gap-2">
          <Briefcase className="w-5 h-5 text-blue-400" />
          Project Overview
        </h2>
        <p className="text-zinc-300 leading-relaxed text-lg">{data.project_overview}</p>
        <div className="mt-6 pt-6 border-t border-zinc-800/50">
          <h3 className="text-sm font-medium text-zinc-500 uppercase tracking-wider mb-2">Data Quality & Preprocessing</h3>
          <p className="text-zinc-300">{data.data_quality_and_preprocessing}</p>
        </div>
        <div className="mt-6 pt-6 border-t border-zinc-800/50">
          <h3 className="text-sm font-medium text-zinc-500 uppercase tracking-wider mb-2">Model Performance & ROI</h3>
          <p className="text-zinc-300">{data.model_performance_roi}</p>
        </div>
      </div>

      {/* DRIVERS & TAKEAWAYS */}
      <div className="grid md:grid-cols-2 gap-8">
        <div className="bg-zinc-900/20 border border-zinc-800 rounded-2xl p-8 backdrop-blur-xl">
          <h2 className="text-xl font-semibold mb-6 text-zinc-100 flex items-center gap-2">
            <CheckCircle2 className="w-5 h-5 text-green-400" />
            Executive Takeaways
          </h2>
          <ul className="space-y-4">
            {data.executive_takeaways?.map((takeaway: string, i: number) => (
              <li key={i} className="flex items-start gap-3 text-zinc-300 bg-zinc-900/50 p-4 rounded-lg">
                <span className="w-6 h-6 rounded-full bg-green-500/10 text-green-400 flex items-center justify-center shrink-0 text-sm font-bold mt-0.5">
                  {i + 1}
                </span>
                <span className="leading-relaxed">{takeaway}</span>
              </li>
            ))}
          </ul>
        </div>

        <div className="space-y-8">
          <div className="bg-zinc-900/20 border border-zinc-800 rounded-2xl p-8 backdrop-blur-xl">
            <h2 className="text-lg font-semibold mb-4 text-zinc-100 flex items-center gap-2">
              <AlertTriangle className="w-5 h-5 text-amber-500" />
              Risks & Limitations
            </h2>
            <ul className="space-y-3">
              {data.risks_and_limitations?.map((risk: string, i: number) => (
                <li key={i} className="flex items-start gap-2 text-zinc-300 text-sm">
                  <span className="w-1.5 h-1.5 rounded-full bg-amber-500 mt-1.5 shrink-0" />
                  <span className="leading-relaxed">{risk}</span>
                </li>
              ))}
            </ul>
          </div>

          <div className="bg-zinc-900/20 border border-zinc-800 rounded-2xl p-8 backdrop-blur-xl">
            <h2 className="text-lg font-semibold mb-4 text-zinc-100 flex items-center gap-2">
              <Lightbulb className="w-5 h-5 text-blue-400" />
              Key Business Drivers
            </h2>
            <ul className="space-y-3">
              {data.key_business_drivers?.map((rec: string, i: number) => (
                <li key={i} className="flex items-start gap-2 text-zinc-300 text-sm">
                  <span className="w-1.5 h-1.5 rounded-full bg-blue-500 mt-1.5 shrink-0" />
                  <span className="leading-relaxed">{rec}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}
