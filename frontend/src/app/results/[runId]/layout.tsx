"use client";

import Link from "next/link";
import { usePathname, useParams } from "next/navigation";
import { LayoutDashboard, BarChart3, FileText, ArrowLeft, Loader2 } from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import { apiClient } from "@/lib/api-client";

export default function ResultsLayout({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const params = useParams();
  const runId = params.runId as string;

  const { data: pipelineState, isLoading } = useQuery({
    queryKey: ['pipeline-status', runId],
    queryFn: () => apiClient.get<any>(`/pipelines/${runId}`),
  });

  const isRunning = pipelineState && pipelineState.status !== "completed" && pipelineState.status !== "failed" && pipelineState.status !== "partial_success";

  const navItems = [
    { name: "Overview", path: `/results/${runId}/overview`, icon: LayoutDashboard },
    { name: "Explainability", path: `/results/${runId}/explainability`, icon: BarChart3 },
    { name: "Executive Report", path: `/results/${runId}/executive`, icon: FileText },
  ];

  return (
    <div className="min-h-screen bg-[#09090b] text-zinc-50 flex">
      {/* Sidebar */}
      <aside className="w-64 border-r border-zinc-800 bg-zinc-950 flex flex-col">
        <div className="p-6 border-b border-zinc-800">
          <Link href="/" className="flex items-center gap-2 text-zinc-400 hover:text-white transition-colors text-sm font-medium">
            <ArrowLeft className="w-4 h-4" />
            New Analysis
          </Link>
          <h1 className="text-xl font-bold mt-4 tracking-tight">Cognis Results</h1>
          <p className="text-xs text-zinc-500 mt-1 truncate">ID: {runId}</p>
        </div>

        <nav className="flex-1 p-4 space-y-2">
          {navItems.map((item) => {
            const isActive = pathname === item.path;
            const Icon = item.icon;
            return (
              <Link
                key={item.path}
                href={item.path}
                className={`flex items-center gap-3 px-4 py-3 rounded-lg text-sm font-medium transition-colors ${
                  isActive
                    ? "bg-blue-500/10 text-blue-400"
                    : "text-zinc-400 hover:bg-zinc-900 hover:text-zinc-200"
                }`}
              >
                <Icon className="w-5 h-5" />
                {item.name}
              </Link>
            );
          })}
        </nav>
      </aside>

      {/* Main Content */}
      <main className="flex-1 overflow-y-auto relative">
        {isLoading || isRunning ? (
          <div className="absolute inset-0 z-50 flex flex-col items-center justify-center bg-[#09090b]/80 backdrop-blur-sm">
            <Loader2 className="w-10 h-10 text-blue-500 animate-spin mb-4" />
            <h2 className="text-xl font-bold text-white mb-2">Analysis in Progress</h2>
            <p className="text-zinc-400 mb-6">Cognis is currently crunching the data.</p>
            <Link 
              href={`/pipeline/${runId}`}
              className="bg-zinc-900 border border-zinc-800 text-zinc-300 hover:text-white px-4 py-2 rounded-md font-medium text-sm transition-all"
            >
              View Live Pipeline
            </Link>
          </div>
        ) : null}
        
        <div className={`max-w-6xl mx-auto p-8 transition-opacity duration-500 ${isLoading || isRunning ? 'opacity-20 pointer-events-none' : 'opacity-100'}`}>
          {children}
        </div>
      </main>
    </div>
  );
}
