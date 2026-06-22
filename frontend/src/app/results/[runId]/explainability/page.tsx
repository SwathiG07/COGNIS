"use client";

import { useParams } from "next/navigation";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer } from "recharts";
import { TrendingUp, TrendingDown, Database } from "lucide-react";
import { useQuery } from "@tanstack/react-query";
import { apiClient } from "@/lib/api-client";
import { Skeleton } from "@/components/ui/skeleton";

export default function ExplainabilityPage() {
  const params = useParams();
  const runId = params.runId as string;

  const { data, isLoading } = useQuery({
    queryKey: ['explanations', runId],
    queryFn: () => apiClient.get<any>(`/pipelines/${runId}/explanations`),
  });

  if (isLoading) {
    return (
      <div className="space-y-8">
        <Skeleton className="h-16 w-64" />
        <Skeleton className="h-[400px] w-full" />
        <div className="grid md:grid-cols-2 gap-6">
          <Skeleton className="h-64 w-full" />
          <Skeleton className="h-64 w-full" />
        </div>
      </div>
    );
  }

  if (!data?.global_importance || data.global_importance.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[60vh] text-center space-y-4">
        <div className="w-16 h-16 bg-zinc-900 border border-zinc-800 rounded-full flex items-center justify-center">
          <Database className="w-8 h-8 text-zinc-500" />
        </div>
        <h2 className="text-xl font-bold text-white">No Explainability Data</h2>
        <p className="text-zinc-400">SHAP values were not generated for this pipeline run.</p>
      </div>
    );
  }

  // Prepare data for Recharts
  const chartData = [...data.global_importance].slice(0, 10).map((item: any) => ({
    name: item.feature,
    value: item.importance
  })).reverse(); // Reverse so highest is at the top of horizontal chart

  return (
    <div className="space-y-8 animate-in fade-in slide-in-from-bottom-4 duration-700">
      <div>
        <h1 className="text-2xl font-bold text-white tracking-tight">SHAP Explainability</h1>
        <p className="text-zinc-400 mt-1">Understanding the key drivers behind the model's predictions.</p>
      </div>

      {/* TOP SECTION: Feature Importance Plot */}
      <div className="bg-zinc-900/40 border border-zinc-800 rounded-2xl p-8 backdrop-blur-xl">
        <h2 className="text-lg font-medium mb-6">Global Feature Importance (Top 10)</h2>
        <div className="h-[400px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={chartData}
              layout="vertical"
              margin={{ top: 5, right: 30, left: 40, bottom: 5 }}
            >
              <XAxis type="number" hide />
              <YAxis 
                dataKey="name" 
                type="category" 
                axisLine={false}
                tickLine={false}
                tick={{ fill: '#a1a1aa', fontSize: 12 }}
                width={120}
              />
              <Tooltip 
                cursor={{ fill: '#27272a' }}
                contentStyle={{ backgroundColor: '#09090b', borderColor: '#27272a', borderRadius: '8px' }}
                itemStyle={{ color: '#60a5fa' }}
              />
              <Bar 
                dataKey="value" 
                fill="#3b82f6" 
                radius={[0, 4, 4, 0]} 
                barSize={24}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* BOTTOM SECTION: Drivers Lists */}
      <div className="grid md:grid-cols-2 gap-6">
        <div className="bg-zinc-900/40 border border-zinc-800 rounded-2xl p-6 backdrop-blur-xl">
          <div className="flex items-center gap-2 text-green-400 mb-6">
            <TrendingUp className="w-5 h-5" />
            <h3 className="text-lg font-medium text-zinc-100">Top Positive Drivers</h3>
          </div>
          <ul className="space-y-4">
            {data.global_importance.slice(0, 5).map((item: any, i: number) => (
              <li key={i} className="flex justify-between items-center text-sm border-b border-zinc-800/50 pb-3 last:border-0">
                <span className="text-zinc-300 font-mono">{item.feature}</span>
                <span className="text-zinc-500">{Number(item.importance).toFixed(4)}</span>
              </li>
            ))}
          </ul>
        </div>

        <div className="bg-zinc-900/40 border border-zinc-800 rounded-2xl p-6 backdrop-blur-xl">
          <div className="flex items-center gap-2 text-red-400 mb-6">
            <TrendingDown className="w-5 h-5" />
            <h3 className="text-lg font-medium text-zinc-100">Top Negative Drivers</h3>
          </div>
          <p className="text-sm text-zinc-500 mb-4">
            Features pushing predictions towards the negative class or lower values.
          </p>
          <ul className="space-y-4">
            {data.global_importance.slice(-5).reverse().map((item: any, i: number) => (
              <li key={i} className="flex justify-between items-center text-sm border-b border-zinc-800/50 pb-3 last:border-0">
                <span className="text-zinc-300 font-mono">{item.feature}</span>
                <span className="text-zinc-500">{Number(item.importance).toFixed(4)}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
