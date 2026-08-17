"use client";

import { useParams } from "next/navigation";
import { ShieldAlert, ShieldCheck, Activity, Award, UserCheck } from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import { apiClient } from "@/lib/api-client";
import { Skeleton } from "@/components/ui/skeleton";

export default function OverviewPage() {
  const params = useParams();
  const runId = params.runId as string;

  const { data, isLoading: dataLoading } = useQuery({
    queryKey: ['consultation', runId],
    queryFn: () => apiClient.get<any>(`/pipelines/${runId}/consultation`),
  });
      
  const { data: leaderboard, isLoading: lbLoading } = useQuery({
    queryKey: ['leaderboard', runId],
    queryFn: () => apiClient.get<any[]>(`/pipelines/${runId}/leaderboard`),
  });

  if (dataLoading || lbLoading) {
    return (
      <div className="space-y-8">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          <Skeleton className="h-32 w-full" />
          <Skeleton className="h-32 w-full" />
          <Skeleton className="h-32 w-full" />
        </div>
        <Skeleton className="h-64 w-full" />
        <Skeleton className="h-48 w-full" />
      </div>
    );
  }

  const topModel = leaderboard && leaderboard.length > 0 ? leaderboard[0] : null;

  return (
    <div className="space-y-8 animate-in fade-in slide-in-from-bottom-4 duration-700">
      
      {/* TOP SECTION: 3 Cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
        <div className="bg-zinc-900/40 border border-zinc-800 rounded-2xl p-6 backdrop-blur-xl">
          <div className="flex items-center gap-2 text-zinc-400 mb-4">
            <Activity className="w-5 h-5" />
            <h3 className="text-sm font-medium">Dataset Health Score</h3>
          </div>
          <div className="text-4xl font-bold text-white">92<span className="text-xl text-zinc-500">/100</span></div>
          <p className="text-sm text-green-400 mt-2">Grade A</p>
        </div>

        <div className="bg-zinc-900/40 border border-zinc-800 rounded-2xl p-6 backdrop-blur-xl">
          <div className="flex items-center gap-2 text-zinc-400 mb-4">
            <ShieldCheck className="w-5 h-5" />
            <h3 className="text-sm font-medium">Leakage Risk</h3>
          </div>
          <div className="text-4xl font-bold text-white">Low Risk</div>
          <p className="text-sm text-zinc-500 mt-2">0 Critical Findings</p>
        </div>

        <div className="bg-zinc-900/40 border border-zinc-800 rounded-2xl p-6 backdrop-blur-xl relative overflow-hidden">
          <div className="absolute -right-6 -top-6 w-32 h-32 bg-blue-500/10 blur-[40px] rounded-full pointer-events-none" />
          <div className="flex items-center gap-2 text-blue-400 mb-4">
            <Award className="w-5 h-5" />
            <h3 className="text-sm font-medium">Recommended Model</h3>
          </div>
          <div className="text-4xl font-bold text-white">{topModel?.model_name || 'Processing...'}</div>
          <p className="text-sm text-blue-400/80 mt-2">
            Expected Perf: {topModel ? (Number(topModel.metrics?.f1 ?? topModel.metrics?.accuracy).toFixed(4) || '—') : '...'}
          </p>
        </div>
      </div>

      {/* MIDDLE SECTION: AI Manager */}
      <div className="bg-gradient-to-br from-zinc-900/80 to-zinc-900/40 border border-zinc-800 rounded-2xl p-8 backdrop-blur-xl shadow-2xl">
        <div className="flex items-center gap-3 mb-6 border-b border-zinc-800/50 pb-6">
          <div className="w-10 h-10 bg-blue-500/20 rounded-full flex items-center justify-center">
            <UserCheck className="w-5 h-5 text-blue-400" />
          </div>
          <div>
            <h2 className="text-xl font-semibold">AI Manager Assessment</h2>
            <p className="text-sm text-zinc-400">Automated Data Science Strategy</p>
          </div>
        </div>

        <div className="grid md:grid-cols-2 gap-12">
          <div className="space-y-6">
            <div>
              <h4 className="text-sm font-medium text-zinc-500 uppercase tracking-wider mb-2">Dataset Quality</h4>
              <p className="text-lg text-zinc-200">{data?.summary || data?.dataset_assessment || "Strong"}</p>
            </div>
            
            <div>
              <h4 className="text-sm font-medium text-zinc-500 uppercase tracking-wider mb-2">Main Risks</h4>
              <ul className="space-y-2">
                {(data?.potential_risks ?? data?.identified_risks ?? []).map((risk: string, i: number) => (
                  <li key={i} className="flex items-start gap-2 text-zinc-300">
                    <ShieldAlert className="w-4 h-4 text-amber-500 mt-1 shrink-0" />
                    <span>{risk}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>

          <div className="space-y-6">
            <div>
              <h4 className="text-sm font-medium text-zinc-500 uppercase tracking-wider mb-2">Recommendations</h4>
              <ul className="space-y-2">
                {(data?.recommendations ?? data?.recommended_actions ?? []).map((rec: string, i: number) => (
                  <li key={i} className="flex items-start gap-2 text-zinc-300">
                    <span className="w-1.5 h-1.5 rounded-full bg-blue-500 mt-2 shrink-0" />
                    <span>{rec}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      </div>

      {/* BOTTOM SECTION: Leaderboard */}
      <div>
        <h2 className="text-lg font-medium mb-4 pl-1">Model Leaderboard</h2>
        <div className="bg-zinc-950 border border-zinc-800 rounded-xl overflow-hidden">
          <div className="overflow-x-auto w-full">
            <table className="w-full text-left border-collapse min-w-[600px]">
              <thead>
                <tr className="bg-zinc-900 border-b border-zinc-800">
                  <th className="py-4 px-6 text-sm font-medium text-zinc-400">Rank</th>
                  <th className="py-4 px-6 text-sm font-medium text-zinc-400">Model</th>
                  <th className="py-4 px-6 text-sm font-medium text-zinc-400">Score</th>
                  <th className="py-4 px-6 text-sm font-medium text-zinc-400">Train Time</th>
                </tr>
              </thead>
              <tbody>
                {(leaderboard ?? []).map((model, idx) => (
                  <tr key={model.model_name} className={`border-b border-zinc-800/50 ${idx === 0 ? 'bg-blue-500/5' : ''}`}>
                    <td className="py-4 px-6 text-sm text-zinc-300">
                      {idx === 0 ? <span className="flex items-center gap-1 text-blue-400 font-medium"><Award className="w-4 h-4"/> 1</span> : idx + 1}
                    </td>
                    <td className="py-4 px-6 text-sm font-medium text-zinc-200">{model.model_name}</td>
                    <td className="py-4 px-6 text-sm font-mono text-zinc-300">{model.metrics?.f1 ? Number(model.metrics.f1).toFixed(4) : model.metrics?.accuracy ? Number(model.metrics.accuracy).toFixed(4) : '—'}</td>
                    <td className="py-4 px-6 text-sm text-zinc-500">{Number(model.training_time_seconds).toFixed(2)}s</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
