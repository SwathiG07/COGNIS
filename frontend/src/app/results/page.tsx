"use client";

import { useSearchParams } from "next/navigation";
import { Suspense } from "react";
import { FoldMetricsChart } from "@/components/ui/FoldMetricsChart";
import { ThresholdCurveView } from "@/components/ui/ThresholdCurveView";
import { FeatureImportanceChart } from "@/components/ui/FeatureImportanceChart";
import { ResamplingTimeline } from "@/components/ui/ResamplingTimeline";
import { useBestModel, useRunEvents, useFeatureImportance, usePreprocessingAudit, useConsultation, useExecutiveSummary, useRunStatus } from "@/hooks/usePipelineData";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { motion } from "framer-motion";
import { AlertCircle, CheckCircle2, TrendingUp, AlertTriangle, XCircle } from "lucide-react";

function ResultsDashboard() {
  const searchParams = useSearchParams();
  const runId = searchParams.get("run_id") || "94dc3874-6d96-490e-8e71-c6751563090c";

  const { data: statusData, isLoading: loadingStatus } = useRunStatus(runId);
  const status = statusData?.status;

  const { data: bestModel, isLoading: loadingModel } = useBestModel(runId, status);
  const { data: events, isLoading: loadingEvents } = useRunEvents(runId, status);
  const { data: featureImp, isLoading: loadingImp } = useFeatureImportance(runId, status);
  const { data: prepAudit, isLoading: loadingPrep } = usePreprocessingAudit(runId, status);
  const { data: consultation, isLoading: loadingConsult } = useConsultation(runId, status);
  const { data: execSummary, isLoading: loadingSummary } = useExecutiveSummary(runId, status);

  if (status === "failed") {
    return (
      <div className="flex flex-col items-center justify-center min-h-[60vh] gap-4 w-full max-w-2xl mx-auto p-8 text-center">
        <XCircle className="w-16 h-16 text-red-500 mb-4" />
        <h2 className="text-3xl font-bold text-zinc-100">Pipeline Failed</h2>
        <p className="text-zinc-400 text-lg">
          An error occurred during the pipeline execution for <span className="font-mono text-zinc-300">{runId}</span>. 
          The execution has been halted.
        </p>
      </div>
    );
  }

  if (loadingStatus || ((status === "completed" || status === "partial_success") && (loadingModel || loadingEvents || loadingImp || loadingPrep))) {
    return (
      <div className="flex flex-col gap-8 w-full max-w-6xl mx-auto p-8">
        <Skeleton className="h-12 w-1/3" />
        <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
          <Skeleton className="h-[400px] w-full" />
          <Skeleton className="h-[400px] w-full" />
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-8 w-full max-w-7xl mx-auto p-8 min-h-screen bg-background">
      <motion.div initial={{ opacity: 0, y: -20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5 }}>
        <h1 className="text-4xl font-extrabold tracking-tight lg:text-5xl mb-2 text-transparent bg-clip-text bg-gradient-to-r from-primary to-primary/50">
          Executive Summary
        </h1>
        <p className="text-muted-foreground text-lg">
          Detailed performance breakdown for Model ID: <span className="font-mono text-primary/80">{runId}</span>
        </p>
      </motion.div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-8">
        {execSummary && execSummary.executive_summary && (
          <div className="col-span-1 lg:col-span-3">
            <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5, delay: 0.2 }}>
              <Card className="glass-card border-primary/20 bg-primary/5">
                <CardHeader>
                  <CardTitle className="flex items-center gap-2 text-primary">
                    <CheckCircle2 className="h-5 w-5" /> AI Strategy Consultant
                  </CardTitle>
                </CardHeader>
                <CardContent className="space-y-4">
                  <p className="text-sm leading-relaxed">{execSummary.executive_summary}</p>
                  {execSummary.business_impact && (
                    <div className="bg-background/50 p-4 rounded-lg border border-border/50">
                      <h4 className="font-semibold text-sm mb-2 text-primary/80">Business Impact</h4>
                      <p className="text-sm text-muted-foreground">{execSummary.business_impact}</p>
                    </div>
                  )}
                  {consultation && consultation.assessment && (
                    <div className="bg-background/50 p-4 rounded-lg border border-border/50">
                      <h4 className="font-semibold text-sm mb-2 text-primary/80">Dataset Consultation</h4>
                      <p className="text-sm text-muted-foreground">{consultation.assessment}</p>
                    </div>
                  )}
                </CardContent>
              </Card>
            </motion.div>
          </div>
        )}

        <div className="col-span-1 lg:col-span-2 space-y-8">
          <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
            {bestModel?.fold_metrics && <FoldMetricsChart metrics={bestModel.fold_metrics} />}
            <ThresholdCurveView 
              bestThreshold={bestModel?.best_threshold || 0} 
              f1AtDefault={bestModel?.f1_at_default} 
              f1AtBest={bestModel?.f1_at_best_threshold} 
            />
          </div>
          
          {featureImp && featureImp.length > 0 && (
            <FeatureImportanceChart data={featureImp} />
          )}

          {prepAudit && prepAudit.audit_log && (
            <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5, delay: 0.4 }}>
              <Card className="glass-card">
                <CardHeader>
                  <CardTitle>Data Transformations</CardTitle>
                  <CardDescription>Preprocessing and Feature Engineering audit</CardDescription>
                </CardHeader>
                <CardContent>
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
                    <div className="bg-muted/50 p-3 rounded-lg text-center">
                      <div className="text-xs text-muted-foreground">Original Rows</div>
                      <div className="text-xl font-medium">{prepAudit.original_rows}</div>
                    </div>
                    <div className="bg-muted/50 p-3 rounded-lg text-center">
                      <div className="text-xs text-muted-foreground">Processed Rows</div>
                      <div className="text-xl font-medium">{prepAudit.processed_rows}</div>
                    </div>
                    <div className="bg-muted/50 p-3 rounded-lg text-center">
                      <div className="text-xs text-muted-foreground">Original Cols</div>
                      <div className="text-xl font-medium">{prepAudit.original_cols}</div>
                    </div>
                    <div className="bg-primary/10 p-3 rounded-lg text-center border border-primary/20">
                      <div className="text-xs text-primary/80">Processed Cols</div>
                      <div className="text-xl font-medium text-primary">{prepAudit.processed_cols}</div>
                    </div>
                  </div>
                  <div className="space-y-2">
                    {prepAudit.audit_log.slice(0, 5).map((log, i) => (
                      <div key={i} className="flex items-center justify-between p-3 border-b border-border/50 last:border-0 text-sm">
                        <span className="font-medium">{log.column}</span>
                        <span className="text-muted-foreground">{log.action}</span>
                      </div>
                    ))}
                    {prepAudit.audit_log.length > 5 && (
                      <div className="text-center p-2 text-xs text-muted-foreground">
                        + {prepAudit.audit_log.length - 5} more transformations...
                      </div>
                    )}
                  </div>
                </CardContent>
              </Card>
            </motion.div>
          )}
        </div>

        <div className="col-span-1">
          {events && events.length > 0 && <ResamplingTimeline events={events} />}
        </div>
      </div>
    </div>
  );
}

export default function Page() {
  return (
    <Suspense fallback={<div className="p-8">Loading Dashboard...</div>}>
      <ResultsDashboard />
    </Suspense>
  );
}
