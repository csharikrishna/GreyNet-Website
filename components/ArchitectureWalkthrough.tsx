"use client";

import { useRef } from "react";
import { motion, useScroll, useTransform } from "framer-motion";
import { STAGES } from "@/lib/models-data";
import { BrainCircuit, Activity, Layers, Database, Network, Search, Focus } from "lucide-react";

// Cycle through these icons for the stages
const ICONS = [BrainCircuit, Activity, Layers, Network, Layers, Database, Search, Focus];

export default function ArchitectureWalkthrough() {
  const containerRef = useRef<HTMLDivElement>(null);
  
  const { scrollYProgress } = useScroll({
    target: containerRef,
    offset: ["start start", "end end"],
  });

  // Calculate the active index (0 to 7) based on scroll progress
  const activeIndex = useTransform(scrollYProgress, [0, 1], [0, STAGES.length - 1]);

  return (
    <section id="architecture" className="border-t border-line bg-[#060809] relative" ref={containerRef}>
      
      {/* Introduction Header */}
      <div className="px-6 py-24 max-w-6xl mx-auto text-center relative z-20">
        <p className="eyebrow mb-4 text-signal">The GrayNet Pipeline</p>
        <h2 className="font-display text-3xl sm:text-5xl text-paper mx-auto leading-tight max-w-3xl">
          Architectural formulation and forward pass.
        </h2>
        <p className="mt-6 text-dim max-w-2xl mx-auto leading-relaxed text-lg">
          Trace the exact inference pathway of a single MRI slice. The architecture leverages early frequency-domain filtering, local statistical pooling, and dynamic channel modulation to isolate diagnostically relevant spatial textures.
        </p>
      </div>

      <div className="max-w-7xl mx-auto px-6 pb-32">
        <div className="grid lg:grid-cols-[1fr_1.2fr] gap-12 lg:gap-24 relative">
          
          {/* Sticky Visual Pipeline (Left side on desktop, top on mobile) */}
          <div className="hidden lg:block relative h-[650px] sticky top-24 rounded-[2rem] border border-white/10 bg-gradient-to-b from-panel/40 to-panel/10 backdrop-blur-xl overflow-hidden shadow-2xl">
            {/* Tech Grid Background */}
            <div className="absolute inset-0 bg-[linear-gradient(rgba(255,255,255,0.03)_1px,transparent_1px),linear-gradient(90deg,rgba(255,255,255,0.03)_1px,transparent_1px)] bg-[size:40px_40px] pointer-events-none" />
            
            {/* Glowing background blob */}
            <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-64 h-64 bg-signal/10 blur-[80px] rounded-full pointer-events-none mix-blend-screen" />
            
            <div className="relative w-full h-full flex flex-col justify-center items-center z-10 py-12">
              <div className="relative h-full w-full flex flex-col justify-between items-center">
                
                {/* Connecting glowing line base */}
                <div className="absolute top-4 bottom-4 left-1/2 -translate-x-1/2 w-[2px] bg-white/5 rounded-full" />
                
                {/* Connecting glowing line active fill */}
                <div className="absolute top-4 bottom-4 left-1/2 -translate-x-1/2 w-[2px] rounded-full overflow-hidden flex flex-col">
                  <motion.div 
                    className="w-full bg-gradient-to-b from-signal via-signal to-transparent shadow-[0_0_10px_rgba(62,217,196,0.8)] origin-top"
                    style={{ scaleY: scrollYProgress }}
                  />
                </div>

                {STAGES.map((s, i) => {
                  const Icon = ICONS[i % ICONS.length];
                  return (
                    <PipelineNode 
                      key={s.id} 
                      index={i} 
                      progress={activeIndex} 
                      Icon={Icon} 
                      label={s.name}
                    />
                  );
                })}
              </div>
            </div>
          </div>

          {/* Scrollable Text Cards (Right side) */}
          <div className="space-y-32 py-10 lg:py-[35vh]">
            {STAGES.map((s, i) => (
              <StageCard key={s.id} stage={s} index={i} progress={activeIndex} />
            ))}
          </div>
          
        </div>
      </div>
    </section>
  );
}

function PipelineNode({ index, progress, Icon, label }: { index: number; progress: any; Icon: any; label: string }) {
  // Only animate GPU-friendly properties continuously on scroll
  const opacity = useTransform(progress, [index - 1.5, index, index + 1.5], [0.3, 1, 0.3]);
  const scale = useTransform(progress, [index - 1, index, index + 1], [0.8, 1.2, 0.8]);
  
  // Use a simpler approach for color/glow: fade in an active overlay
  const activeOpacity = useTransform(progress, [index - 0.5, index, index + 0.5], [0, 1, 0]);
  const labelX = useTransform(progress, [index - 1, index, index + 1], [-20, 0, -20]);

  return (
    <div className="relative flex items-center justify-center w-full z-10">
      {/* Label on the left */}
      <motion.div 
        style={{ opacity: activeOpacity, x: labelX }}
        className="absolute right-[calc(50%+2.5rem)] text-right w-48 hidden lg:block"
      >
        <span className="font-mono text-[10px] text-signal uppercase tracking-widest drop-shadow-[0_0_8px_rgba(62,217,196,0.5)]">
          {label}
        </span>
      </motion.div>

      {/* Main Node */}
      <motion.div 
        style={{ opacity, scale }}
        className="relative w-12 h-12 rounded-full border border-white/20 bg-[#0A0C0E] flex items-center justify-center backdrop-blur-md shadow-xl"
      >
        {/* Pulse Ring (Active State) */}
        <motion.div 
          style={{ opacity: activeOpacity }}
          className="absolute -inset-2 rounded-full border border-signal/30 animate-[ping_3s_cubic-bezier(0,0,0.2,1)_infinite]"
        />

        {/* Active Glowing Overlay (GPU friendly opacity fade) */}
        <motion.div 
          style={{ opacity: activeOpacity }}
          className="absolute inset-0 rounded-full border border-signal bg-signal/10 shadow-[0_0_20px_rgba(62,217,196,0.6)]"
        />
        
        {/* Base Icon */}
        <Icon className="w-5 h-5 text-[#8B979C] absolute" />
        
        {/* Active Icon */}
        <motion.div style={{ opacity: activeOpacity }} className="absolute">
          <Icon className="w-5 h-5 text-signal" />
        </motion.div>
      </motion.div>

      {/* Decorative connection line to label */}
      <motion.div 
        style={{ opacity: activeOpacity, scaleX: activeOpacity }}
        className="absolute right-[calc(50%+1.5rem)] w-4 h-[1px] bg-signal/50 origin-right"
      />
    </div>
  );
}

function StageCard({ stage, index, progress }: { stage: any; index: number; progress: any }) {
  const opacity = useTransform(progress, [index - 1.5, index, index + 1.5], [0.2, 1, 0.2]);
  const scale = useTransform(progress, [index - 1, index, index + 1], [0.95, 1, 0.95]);
  const y = useTransform(progress, [index - 1, index, index + 1], [30, 0, -30]);

  return (
    <motion.div 
      style={{ opacity, scale, y }}
      className="relative rounded-2xl border border-white/5 bg-panel/60 p-8 md:p-10 shadow-2xl backdrop-blur-sm group"
    >
      <div className="absolute -inset-px bg-gradient-to-b from-signal/20 to-transparent opacity-0 group-hover:opacity-100 transition-opacity rounded-2xl pointer-events-none" />
      
      <div className="flex flex-wrap items-baseline justify-between gap-3 mb-6 border-b border-line pb-6">
        <div className="flex items-center gap-4">
          <span className="flex items-center justify-center w-8 h-8 rounded-full bg-signal/10 text-signal font-mono text-sm border border-signal/30">
            {String(stage.index).padStart(2, "0")}
          </span>
          <h3 className="font-display text-2xl text-paper">
            {stage.name}
          </h3>
        </div>
        <span className="font-mono text-xs uppercase tracking-widest text-dim bg-black/40 px-3 py-1.5 rounded-sm border border-white/5">
          {stage.tag}
        </span>
      </div>
      
      <p className="text-paper/90 text-lg leading-relaxed mb-6 font-body">
        {stage.summary}
      </p>
      
      <div className="bg-black/30 rounded-xl p-5 border border-white/5">
        <p className="text-dim leading-relaxed text-[15px]">
          {stage.detail}
        </p>
      </div>

      {stage.costNote && (
        <div className="mt-6 font-mono text-xs text-signal/80 flex items-center gap-2">
          <Activity className="w-3.5 h-3.5" />
          <span>{stage.costNote}</span>
        </div>
      )}
    </motion.div>
  );
}
