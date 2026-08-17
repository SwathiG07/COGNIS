"use client";

import { RunEvent } from "@/lib/api-client";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { motion } from "framer-motion";
import { CheckCircle2, CircleDashed, ArrowRight } from "lucide-react";

export function ResamplingTimeline({ events }: { events: RunEvent[] }) {
  if (!events || events.length === 0) return null;

  // Filter events that have an audit_log
  const auditEvents = events.filter(e => e.payload && e.payload.audit_log && e.payload.audit_log.length > 0);
  
  if (auditEvents.length === 0) return null;

  return (
    <motion.div initial={{ opacity: 0, x: -20 }} animate={{ opacity: 1, x: 0 }} transition={{ duration: 0.5, delay: 0.3 }}>
      <Card className="glass-card">
        <CardHeader>
          <CardTitle>Training & Resampling Timeline</CardTitle>
          <CardDescription>Event-driven pipeline execution history</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="relative border-l border-primary/20 ml-3 pl-6 space-y-6">
            {auditEvents.map((event, idx) => (
              <motion.div 
                key={idx}
                initial={{ opacity: 0, x: -10 }} 
                animate={{ opacity: 1, x: 0 }} 
                transition={{ delay: 0.4 + idx * 0.1 }}
                className="relative"
              >
                <div className="absolute -left-[35px] top-1 bg-background rounded-full">
                  <CheckCircle2 className="h-5 w-5 text-primary" />
                </div>
                
                <div className="flex flex-col gap-1">
                  <span className="text-sm font-semibold text-primary/90">
                    {event.event_type.replace(/_/g, ' ')}
                  </span>
                  <span className="text-xs text-muted-foreground">
                    {new Date(event.timestamp).toLocaleTimeString()}
                  </span>
                  
                  <div className="mt-2 space-y-2">
                    {event.payload?.audit_log?.map((log: any, lIdx: number) => (
                      <div key={lIdx} className="bg-muted/30 p-3 rounded-lg border border-border/50 text-sm">
                        <div className="flex items-center gap-2 mb-1">
                          <span className="font-medium text-foreground">{log.column || 'Dataset'}</span>
                          <ArrowRight className="h-3 w-3 text-muted-foreground" />
                          <span className="text-primary">{log.action}</span>
                        </div>
                        <p className="text-muted-foreground text-xs leading-relaxed">{log.reason}</p>
                      </div>
                    ))}
                  </div>
                </div>
              </motion.div>
            ))}
          </div>
        </CardContent>
      </Card>
    </motion.div>
  );
}
