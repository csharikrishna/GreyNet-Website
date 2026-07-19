"use client";

import { useRef } from "react";
import { motion, useInView } from "framer-motion";
import { MODELS } from "@/lib/models-data";
import { Cpu, Zap } from "lucide-react";

export default function BenchmarkTable() {
  const ref = useRef(null);
  const isInView = useInView(ref, { once: true, margin: "-100px" });

  // Max latency for scaling the bars (Master CPU 1T is ~102ms)
  const maxLatency = 105;

  return (
    <section className="px-6 py-24 border-t border-line bg-[#0A0C0E]" ref={ref}>
      <div className="max-w-6xl mx-auto">
        <p className="eyebrow mb-4 text-signal">Real-World Deployment</p>
        <h2 className="font-display text-3xl sm:text-5xl text-paper max-w-3xl leading-tight">
          The Edge Latency Race.
        </h2>
        <p className="mt-5 text-dim max-w-2xl leading-relaxed mb-12 text-lg">
          Inference latency was measured on constrained hardware to simulate real edge environments. See how the Femto model crushes latency bottlenecks while maintaining 97%+ accuracy.
        </p>

        <div className="bg-panel/20 border border-white/5 rounded-3xl overflow-hidden backdrop-blur-md">
          {/* Header row (hidden on mobile, visible on lg) */}
          <div className="hidden lg:grid grid-cols-[1.5fr_1fr_1fr_2.5fr] gap-4 p-6 border-b border-white/5 bg-black/40">
            <span className="font-mono text-[11px] uppercase tracking-widest text-dim">Model & Params</span>
            <span className="font-mono text-[11px] uppercase tracking-widest text-dim text-right">Size (MB)</span>
            <span className="font-mono text-[11px] uppercase tracking-widest text-dim text-right">Accuracy (TTA)</span>
            <span className="font-mono text-[11px] uppercase tracking-widest text-dim pl-8">Latency (CPU 1T vs CPU 4T vs GPU)</span>
          </div>

          <div className="divide-y divide-white/5">
            {MODELS.map((m, i) => (
              <div 
                key={m.id} 
                className={`p-6 lg:p-0 grid lg:grid-cols-[1.5fr_1fr_1fr_2.5fr] gap-6 lg:gap-4 items-center hover:bg-white/[0.02] transition-colors ${i % 2 !== 0 ? 'bg-black/20' : ''}`}
              >
                {/* Meta info */}
                <div className="lg:pl-6 flex flex-col gap-1">
                  <span className="text-paper font-display text-lg">{m.name}</span>
                  <span className="data text-dim">{m.params}K Params</span>
                </div>
                
                <div className="lg:text-right flex justify-between lg:block">
                  <span className="lg:hidden text-dim text-sm">Size</span>
                  <span className="data text-dim">{(m.sizeKB / 1024).toFixed(2)} MB</span>
                </div>
                
                <div className="lg:text-right flex justify-between lg:block">
                  <span className="lg:hidden text-dim text-sm">Accuracy</span>
                  <span className="data text-paper">{m.ttaAcc}%</span>
                </div>

                {/* Animated Race Bars */}
                <div className="flex flex-col gap-2 lg:pr-6 lg:pl-8 lg:py-6">
                  
                  {/* CPU 1T Bar */}
                  <div className="flex items-center gap-3">
                    <span className="font-mono text-[10px] text-dim w-12 text-right">CPU 1T</span>
                    <div className="flex-1 h-3 bg-black/50 rounded-r-full overflow-hidden relative border-l border-white/10">
                      <motion.div 
                        initial={{ scaleX: 0 }}
                        animate={isInView ? { scaleX: m.cpu1t / maxLatency } : { scaleX: 0 }}
                        transition={{ duration: 1.5, delay: i * 0.1, ease: "easeOut" }}
                        style={{ originX: 0 }}
                        className="absolute inset-0 bg-blue-500/80 rounded-r-full transform-gpu"
                      />
                    </div>
                    <span className="font-mono text-[10px] text-paper w-12">{m.cpu1t}ms</span>
                  </div>

                  {/* CPU 4T Bar */}
                  <div className="flex items-center gap-3">
                    <span className="font-mono text-[10px] text-dim w-12 text-right">CPU 4T</span>
                    <div className="flex-1 h-3 bg-black/50 rounded-r-full overflow-hidden relative border-l border-white/10">
                      <motion.div 
                        initial={{ scaleX: 0 }}
                        animate={isInView ? { scaleX: m.cpu4t / maxLatency } : { scaleX: 0 }}
                        transition={{ duration: 1.5, delay: i * 0.1 + 0.1, ease: "easeOut" }}
                        style={{ originX: 0 }}
                        className="absolute inset-0 bg-blue-400/80 rounded-r-full transform-gpu"
                      />
                    </div>
                    <span className="font-mono text-[10px] text-paper w-12">{m.cpu4t}ms</span>
                  </div>

                  {/* GPU Bar */}
                  <div className="flex items-center gap-3">
                    <span className="font-mono text-[10px] text-dim w-12 text-right text-signal/80">GPU</span>
                    <div className="flex-1 h-3 bg-black/50 rounded-r-full overflow-hidden relative border-l border-white/10">
                      <motion.div 
                        initial={{ scaleX: 0 }}
                        animate={isInView ? { scaleX: m.gpu / maxLatency } : { scaleX: 0 }}
                        transition={{ duration: 1.5, delay: i * 0.1 + 0.2, ease: "easeOut" }}
                        style={{ originX: 0 }}
                        className="absolute inset-0 bg-signal rounded-r-full shadow-[0_0_10px_rgba(62,217,196,0.4)] transform-gpu"
                      />
                    </div>
                    <span className="font-mono text-[10px] text-signal w-12">{m.gpu}ms</span>
                  </div>

                </div>
              </div>
            ))}
          </div>
        </div>
        
        <p className="mt-6 font-mono text-xs text-dim bg-black/30 p-4 rounded-xl border border-white/5 inline-block">
          * TTA = test-time augmentation (classical). CPU timings measured single-image, batch size 1.
        </p>
      </div>
    </section>
  );
}
