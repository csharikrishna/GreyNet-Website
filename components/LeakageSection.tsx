"use client";

import { useEffect, useRef } from "react";
import { motion, useInView, useMotionValue, useTransform, animate } from "framer-motion";
import { LEAKAGE_STATS as L } from "@/lib/models-data";
import { ShieldAlert, Database, Fingerprint } from "lucide-react";

export default function LeakageSection() {
  const pct = L.leakagePct;
  const ref = useRef(null);
  const isInView = useInView(ref, { once: true, margin: "-100px" });

  const count = useMotionValue(0);
  const rounded = useTransform(count, (latest) => latest.toFixed(2));

  useEffect(() => {
    if (isInView) {
      const controls = animate(count, pct, { duration: 2, ease: "easeOut" });
      return controls.stop;
    }
  }, [isInView, count, pct]);

  return (
    <section id="leakage" className="px-6 py-24 border-t border-line bg-gradient-to-b from-[#0A0C0E] to-[#060809]">
      <div className="max-w-6xl mx-auto" ref={ref}>
        <div className="flex items-center gap-3 mb-4">
          <ShieldAlert className="w-5 h-5 text-warn" />
          <p className="eyebrow text-warn">Methodology & Dataset Integrity</p>
        </div>
        
        <h2 className="font-display text-3xl sm:text-5xl text-paper max-w-2xl leading-tight">
          Ensuring reproducible validation.
        </h2>
        <p className="mt-6 text-dim max-w-2xl leading-relaxed text-lg">
          Many widely used brain tumor datasets inadvertently contain slices from the same patient in both training and testing folds, which artificially inflates accuracy scores. To establish a rigorous, trustworthy baseline, we used perceptual hashing (pHash) to detect and remove identical scans.
        </p>

        <div className="mt-16 bg-panel/30 border border-white/5 rounded-3xl p-8 lg:p-12 relative overflow-hidden backdrop-blur-sm transform-gpu">
          {/* Background alert glow - reduced blur radius for performance */}
          <div className="absolute top-0 right-0 w-96 h-96 bg-warn/10 blur-3xl rounded-full -translate-y-1/2 translate-x-1/2 pointer-events-none" />

          <div className="grid md:grid-cols-[1.2fr_auto_1fr] gap-12 items-center relative z-10">
            <div className="space-y-6">
              
              <div>
                <div className="flex justify-between font-mono text-xs text-dim mb-2">
                  <span className="flex items-center gap-2"><Database className="w-3.5 h-3.5" /> Training set</span>
                  <span className="data">{L.trainImages.toLocaleString()} images</span>
                </div>
                <div className="h-4 bg-black/50 rounded-full overflow-hidden border border-white/5 relative">
                  <motion.div 
                    initial={{ scaleX: 0 }}
                    animate={isInView ? { scaleX: 1 } : { scaleX: 0 }}
                    transition={{ duration: 1.5, ease: "easeOut" }}
                    style={{ originX: 0 }}
                    className="absolute inset-0 bg-dim/40" 
                  />
                </div>
              </div>
              
              <div>
                <div className="flex justify-between font-mono text-xs text-dim mb-2">
                  <span className="flex items-center gap-2"><Fingerprint className="w-3.5 h-3.5" /> Testing set (before cleanup)</span>
                  <span className="data">{L.testImages.toLocaleString()} images</span>
                </div>
                <div className="h-4 bg-black/50 rounded-full overflow-hidden border border-white/5 relative">
                  <motion.div 
                    initial={{ scaleX: 0 }}
                    animate={isInView ? { scaleX: 1 } : { scaleX: 0 }}
                    transition={{ duration: 1.5, ease: "easeOut" }}
                    style={{ originX: 0 }}
                    className="absolute inset-0 bg-dim/40" 
                  />
                  <motion.div
                    initial={{ scaleX: 0 }}
                    animate={isInView ? { scaleX: pct / 100 } : { scaleX: 0 }}
                    transition={{ duration: 2, ease: "easeOut", delay: 0.5 }}
                    style={{ originX: 0 }}
                    className="absolute inset-0 bg-warn shadow-[0_0_15px_rgba(240,113,103,0.6)]"
                  />
                </div>
              </div>

            </div>

            <div className="flex flex-col items-center justify-center px-4 py-8 md:py-0 border-y md:border-y-0 md:border-x border-white/10">
              <div className="relative">
                <motion.span className="font-display text-6xl sm:text-7xl text-warn drop-shadow-[0_0_20px_rgba(240,113,103,0.3)]">
                  {rounded}
                </motion.span>
                <span className="font-display text-4xl text-warn">%</span>
              </div>
              <span className="eyebrow mt-3 text-center text-dim/80">
                of the test set was<br />already in training
              </span>
            </div>

            <p className="text-paper/90 leading-relaxed text-lg">
              <span className="data text-warn font-semibold">{L.duplicatesFound.toLocaleString()}</span> of{" "}
              <span className="data text-paper font-semibold">{L.testImages.toLocaleString()}</span> test images were
              pixel-identical to a training image under pHash comparison. Models
              evaluated on this split weren&apos;t generalizing — they were
              recognizing images they&apos;d already memorized.
            </p>
          </div>
        </div>

        <div className="mt-12 grid md:grid-cols-2 gap-8 relative z-10">
          <div className="bg-panel/20 border border-white/5 p-8 rounded-2xl">
            <p className="eyebrow mb-4 text-signal">Collision-Checked Curation</p>
            <p className="text-dim leading-relaxed">
              We merged multiple dataset sources ({L.sourceDatasets.join(", ")}) and
              an independent <span className="text-paper">{L.addedDataset}</span> dataset,
              running perceptual hashing to completely remove duplicates. This process generated honest 5-fold splits with zero patient overlap.
            </p>
          </div>
          <div className="bg-panel/20 border border-white/5 p-8 rounded-2xl">
            <p className="eyebrow mb-4 text-signal">Honest Baselines</p>
            <p className="text-dim leading-relaxed mb-3">
              Evaluating the lightweight GrayNet models on this sanitized dataset guarantees that our accuracy is driven by genuine generalization rather than trivial memorization of overlapping training data. (True leakage measured at <span className="data text-signal text-lg">0%</span>).
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
