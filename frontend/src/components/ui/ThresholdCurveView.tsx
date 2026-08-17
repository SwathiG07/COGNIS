"use client";

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { motion } from "framer-motion";
import { TrendingUp } from "lucide-react";

interface Props {
  bestThreshold: number;
  f1AtDefault?: number;
  f1AtBest?: number;
}

export function ThresholdCurveView({ bestThreshold, f1AtDefault, f1AtBest }: Props) {
  if (f1AtDefault === undefined || f1AtBest === undefined) return null;

  const improvement = f1AtBest - f1AtDefault;
  const isImproved = improvement > 0.001;

  return (
    <motion.div initial={{ opacity: 0, scale: 0.95 }} animate={{ opacity: 1, scale: 1 }} transition={{ duration: 0.5, delay: 0.1 }}>
      <Card className="glass-card relative overflow-hidden bg-gradient-to-br from-background to-primary/5">
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            Threshold Tuning
            {isImproved && <TrendingUp className="h-5 w-5 text-emerald-500" />}
          </CardTitle>
          <CardDescription>Optimized decision boundary for maximum F1</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="flex flex-col gap-6">
            <div className="grid grid-cols-2 gap-4">
              <div className="flex flex-col items-center justify-center p-4 rounded-xl bg-muted/30 border border-border/50 relative group">
                <span className="text-sm text-muted-foreground mb-1">Default (0.50)</span>
                <span className="text-3xl font-light">{f1AtDefault.toFixed(3)}</span>
                <span className="text-xs text-muted-foreground mt-1">F1 Score</span>
                {f1AtDefault === 0 && (
                  <div className="mt-2 text-[10px] text-muted-foreground/80 max-w-[150px] text-center leading-tight">
                    *Severe class imbalance causes 0 positive predictions at the default 0.5 threshold.
                  </div>
                )}
              </div>
              
              <div className="flex flex-col items-center justify-center p-4 rounded-xl bg-primary/10 border border-primary/20 relative">
                {isImproved && (
                  <div className="absolute -top-3 right-2 bg-emerald-500/20 text-emerald-500 text-xs px-2 py-0.5 rounded-full font-medium border border-emerald-500/20">
                    +{(improvement * 100).toFixed(1)}%
                  </div>
                )}
                <span className="text-sm text-primary/80 mb-1">Optimized ({bestThreshold.toFixed(2)})</span>
                <span className="text-3xl font-medium text-primary">{f1AtBest.toFixed(3)}</span>
                <span className="text-xs text-primary/60 mt-1">F1 Score</span>
              </div>
            </div>
            
            <div className="relative h-2 w-full bg-muted rounded-full overflow-hidden">
              <div 
                className="absolute top-0 bottom-0 bg-muted-foreground/30 transition-all duration-1000"
                style={{ width: '50%', left: 0 }}
              />
              <div 
                className="absolute top-0 bottom-0 w-1 bg-primary z-10 transition-all duration-1000 shadow-[0_0_10px_hsl(var(--primary))]"
                style={{ left: `${bestThreshold * 100}%` }}
              />
              <div 
                className="absolute top-0 bottom-0 bg-primary/20 transition-all duration-1000"
                style={{ 
                  left: `${Math.min(50, bestThreshold * 100)}%`, 
                  width: `${Math.abs((bestThreshold * 100) - 50)}%` 
                }}
              />
            </div>
          </div>
        </CardContent>
      </Card>
    </motion.div>
  );
}
