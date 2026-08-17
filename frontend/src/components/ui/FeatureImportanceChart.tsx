"use client";

import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { motion } from "framer-motion";

export function FeatureImportanceChart({ data }: { data: any[] }) {
  if (!data || data.length === 0) return null;

  // Take top 10 features, SHAP values are usually absolute mean impact
  const chartData = [...data]
    .sort((a, b) => b.value - a.value)
    .slice(0, 10)
    .map(d => ({
      name: d.feature.length > 15 ? d.feature.substring(0, 15) + '...' : d.feature,
      fullName: d.feature,
      Impact: Number(d.value.toFixed(4))
    }));

  return (
    <motion.div initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.5, delay: 0.2 }}>
      <Card className="glass-card overflow-hidden">
        <CardHeader>
          <CardTitle>Global Feature Importance (SHAP)</CardTitle>
          <CardDescription>Top 10 features driving model predictions</CardDescription>
        </CardHeader>
        <CardContent>
          <div className="h-[350px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} layout="vertical" margin={{ top: 5, right: 30, left: 40, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" opacity={0.2} horizontal={true} vertical={false} />
                <XAxis type="number" fontSize={12} tickLine={false} axisLine={false} />
                <YAxis dataKey="name" type="category" fontSize={12} tickLine={false} axisLine={false} />
                <Tooltip 
                  cursor={{ fill: "hsl(var(--muted))", opacity: 0.2 }}
                  contentStyle={{ backgroundColor: "hsl(var(--background))", borderColor: "hsl(var(--border))", borderRadius: "8px" }}
                  formatter={(value: any, name: any, props: any) => [value, props.payload.fullName]}
                />
                <Bar dataKey="Impact" fill="hsl(var(--primary))" radius={[0, 4, 4, 0]} barSize={20} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </CardContent>
      </Card>
    </motion.div>
  );
}
