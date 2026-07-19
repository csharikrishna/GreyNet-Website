"use client";

import { useMemo, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  ResponsiveContainer,
  ScatterChart,
  Scatter,
  XAxis,
  YAxis,
  CartesianGrid,
  Cell,
  Tooltip,
} from "recharts";
import { MODELS } from "@/lib/models-data";

export default function CompressionLadder() {
  const [activeId, setActiveId] = useState(MODELS[0].id);
  const active = useMemo(
    () => MODELS.find((m) => m.id === activeId)!,
    [activeId]
  );

  const data = MODELS.map((m) => ({
    ...m,
    x: m.params,
    xLog: Math.log10(m.params),
    y: m.stdAcc,
  }));

  const idx = MODELS.findIndex((m) => m.id === activeId);

  return (
    <section className="px-6 py-24 border-t border-line bg-[#060809] relative overflow-hidden">
      
      {/* Background Glow */}
      <div className="absolute top-1/2 left-1/4 -translate-y-1/2 w-96 h-96 bg-signal/5 blur-[120px] rounded-full pointer-events-none mix-blend-screen" />
      
      <div className="max-w-6xl mx-auto relative z-10">
        <p className="eyebrow mb-4 text-signal">Edge-Ready Scalability</p>
        <h2 className="font-display text-3xl sm:text-5xl text-paper max-w-2xl leading-tight">
          Scaling symmetrically for edge deployment.
        </h2>
        <p className="mt-6 text-dim max-w-2xl leading-relaxed text-lg">
          By adjusting a single scaling parameter (
          <code className="data text-signal text-sm bg-signal/10 px-2 py-0.5 rounded-md border border-signal/20 ml-1 mr-1">width_mult</code>
          ), the entire multi-stage architecture shrinks symmetrically. This eliminates the need to redesign custom networks per hardware tier, allowing GrayNet to scale from an 813K-parameter cloud model down to a 24K-parameter embedded micro-model while maintaining solid diagnostic performance.
        </p>

        <div className="mt-16 grid lg:grid-cols-[1fr_320px] gap-10 items-start">
          
          {/* Scatter Chart Panel */}
          <div className="h-[400px] border border-white/5 rounded-3xl bg-panel/30 backdrop-blur-xl p-6 shadow-2xl relative">
            <ResponsiveContainer width="100%" height="100%">
              <ScatterChart margin={{ top: 20, right: 20, bottom: 20, left: 0 }}>
                <CartesianGrid stroke="rgba(255,255,255,0.05)" strokeDasharray="3 3" />
                <XAxis
                  type="number"
                  dataKey="xLog"
                  domain={[Math.log10(20), Math.log10(900)]}
                  ticks={[20, 50, 100, 200, 500, 900].map(v => Math.log10(v))}
                  tickFormatter={(val) => Math.pow(10, val).toFixed(0)}
                  tick={{ fill: "#8B979C", fontSize: 11, fontFamily: "var(--font-mono)" }}
                  stroke="rgba(255,255,255,0.1)"
                  label={{
                    value: "Parameters (K, log scale)",
                    position: "insideBottom",
                    offset: -15,
                    fill: "#8B979C",
                    fontSize: 11,
                  }}
                />
                <YAxis
                  type="number"
                  dataKey="y"
                  domain={[96.5, 98.5]}
                  ticks={[96.5, 97.0, 97.5, 98.0, 98.5]}
                  tickFormatter={(val) => val.toFixed(1)}
                  tick={{ fill: "#8B979C", fontSize: 11, fontFamily: "var(--font-mono)" }}
                  stroke="rgba(255,255,255,0.1)"
                  width={44}
                />
                <Tooltip content={<CustomTooltip />} cursor={{ stroke: 'rgba(255,255,255,0.1)', strokeWidth: 1, strokeDasharray: "4 4" }} />
                <Scatter data={data} shape="circle" isAnimationActive={false}>
                  {data.map((d, i) => (
                    <Cell
                      key={d.id}
                      r={i === idx ? 8 : 5}
                      fill={i === idx ? "#3ED9C4" : "rgba(255,255,255,0.2)"}
                      stroke={i === idx ? "rgba(62,217,196,0.5)" : "transparent"}
                      strokeWidth={i === idx ? 6 : 0}
                      style={{ transition: "all 0.3s ease", cursor: "pointer" }}
                      onClick={() => setActiveId(d.id)}
                    />
                  ))}
                </Scatter>
              </ScatterChart>
            </ResponsiveContainer>
          </div>

          {/* Stats Panel */}
          <div className="flex flex-col gap-6">
            
            {/* Custom Slider */}
            <div className="bg-panel/20 p-4 rounded-2xl border border-white/5 backdrop-blur-md">
              <label className="flex justify-between font-mono text-[10px] uppercase tracking-widest text-dim mb-3">
                <span>Micro</span>
                <span>Cloud</span>
              </label>
              <input
                type="range"
                min={0}
                max={MODELS.length - 1}
                step={1}
                value={idx}
                onChange={(e) => setActiveId(MODELS[Number(e.target.value)].id)}
                className="w-full h-2 bg-black/50 rounded-lg appearance-none cursor-pointer accent-signal"
                aria-label="Select GrayNet model checkpoint"
              />
            </div>

            {/* Dynamic Stats Card */}
            <div className="border border-white/10 rounded-3xl p-6 bg-gradient-to-b from-panel/60 to-panel/20 backdrop-blur-xl shadow-xl overflow-hidden relative">
              {/* Card top glow */}
              <div className="absolute top-0 left-1/2 -translate-x-1/2 w-32 h-1 bg-signal/50 blur-[2px]" />
              
              <AnimatePresence mode="popLayout">
                <motion.div
                  key={active.id}
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -10 }}
                  transition={{ duration: 0.2 }}
                  className="space-y-6"
                >
                  <div>
                    <p className="eyebrow text-signal mb-1">Active Checkpoint</p>
                    <p className="font-display text-3xl text-paper">{active.name}</p>
                  </div>
                  
                  <div className="grid grid-cols-2 gap-y-6 gap-x-4">
                    <Stat label="width_mult" value={active.widthMult.toFixed(2)} />
                    <Stat label="Params" value={`${active.params}K`} />
                    <Stat label="Size" value={`${(active.sizeKB / 1024).toFixed(2)} MB`} />
                    <Stat label="Accuracy" value={`${active.stdAcc}%`} highlight />
                    <Stat label="CPU (1T)" value={`${active.cpu1t} ms`} />
                    <Stat label="GPU" value={`${active.gpu} ms`} />
                  </div>
                </motion.div>
              </AnimatePresence>
            </div>

          </div>
        </div>
      </div>
    </section>
  );
}

function Stat({
  label,
  value,
  highlight,
}: {
  label: string;
  value: string;
  highlight?: boolean;
}) {
  return (
    <div>
      <p className="font-mono text-[10px] uppercase tracking-widest text-dim mb-1">
        {label}
      </p>
      <p className={`font-mono text-lg ${highlight ? "text-signal drop-shadow-[0_0_8px_rgba(62,217,196,0.4)]" : "text-paper"}`}>
        {value}
      </p>
    </div>
  );
}

// Custom Recharts Tooltip
const CustomTooltip = ({ active, payload }: any) => {
  if (active && payload && payload.length) {
    const data = payload[0].payload;
    return (
      <div className="bg-panel/90 backdrop-blur-md border border-white/10 p-4 rounded-xl shadow-2xl">
        <p className="font-display text-paper mb-2">{data.name}</p>
        <div className="space-y-1">
          <p className="font-mono text-xs text-dim">
            Params: <span className="text-paper">{data.params}K</span>
          </p>
          <p className="font-mono text-xs text-dim">
            Accuracy: <span className="text-signal">{data.stdAcc}%</span>
          </p>
        </div>
      </div>
    );
  }
  return null;
};
