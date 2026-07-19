"use client";

// Note: Page metadata is defined in app/lab/layout.tsx

import { useCallback, useMemo, useRef, useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import Nav from "@/components/Nav";
import { MODELS, ModelStat } from "@/lib/models-data";
import ScatterSelector from "@/components/ScatterSelector";
import MagneticButton from "@/components/MagneticButton";
import { Upload, Activity, Cpu, Zap, Beaker, BrainCircuit, EyeOff, ChevronDown, Shield } from "lucide-react";
import {
  runEdgeInference,
  renderCamToBase64,
  EdgeInferenceResult,
} from "@/utils/edgeInference";

type DisplayResult = EdgeInferenceResult & { camBase64: string | null };

const SIZE = 256; // matches every published checkpoint's trained input_size

function drawCenterCroppedImage(
  ctx: CanvasRenderingContext2D,
  img: HTMLImageElement,
  size: number
) {
  const sourceWidth = img.naturalWidth || img.width;
  const sourceHeight = img.naturalHeight || img.height;
  const cropSize = Math.min(sourceWidth, sourceHeight);
  const sourceX = (sourceWidth - cropSize) / 2;
  const sourceY = (sourceHeight - cropSize) / 2;
  ctx.drawImage(img, sourceX, sourceY, cropSize, cropSize, 0, 0, size, size);
}

export default function LabPage() {
  const [selected, setSelected] = useState<string[]>([MODELS[0].id]);
  const [imageDataUrl, setImageDataUrl] = useState<string | null>(null);
  const [processedImageDataUrl, setProcessedImageDataUrl] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState<DisplayResult[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showCam, setShowCam] = useState(false);
  const [showHowItWorks, setShowHowItWorks] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const pixelDataRef = useRef<Uint8ClampedArray | null>(null);

  const [progressStage, setProgressStage] = useState(0);
  const [progressMessage, setProgressMessage] = useState("");
  const [progressModelIdx, setProgressModelIdx] = useState(0);

  const toggleModel = (id: string) => {
    setSelected((prev) =>
      prev.includes(id) ? prev.filter((m) => m !== id) : [...prev, id]
    );
  };

  const handleFile = useCallback((file: File) => {
    if (!file.type.startsWith("image/")) {
      setError("Please upload an image file (PNG or JPG MRI slice).");
      return;
    }
    setError(null);
    setFileName(file.name);
    const reader = new FileReader();
    reader.onload = () => setImageDataUrl(reader.result as string);
    reader.readAsDataURL(file);
    setProcessedImageDataUrl(null);
    pixelDataRef.current = null; // invalidate cached pixel data
    setResults(null);
  }, []);

  const onDrop = useCallback(
    (e: React.DragEvent<HTMLDivElement>) => {
      e.preventDefault();
      const file = e.dataTransfer.files?.[0];
      if (file) handleFile(file);
    },
    [handleFile]
  );

  const runInference = async () => {
    if (!imageDataUrl) {
      setError("Upload an MRI slice first.");
      return;
    }
    if (selected.length === 0) {
      setError("Select at least one model.");
      return;
    }
    setLoading(true);
    setError(null);
    setResults(null);
    setProgressStage(0);
    setProgressModelIdx(0);

    try {
      let pixelData = pixelDataRef.current;
      if (!pixelData) {
        // Build the exact 256x256 grayscale-ready canvas that gets sent to
        // every model — this is genuinely what's run, not a cosmetic
        // preview: pixel data is read from this same canvas below.
        const img = new window.Image();
        await new Promise((resolve, reject) => {
          img.onload = resolve;
          img.onerror = reject;
          img.src = imageDataUrl;
        });

        const canvas = document.createElement("canvas");
        canvas.width = SIZE;
        canvas.height = SIZE;
        const ctx = canvas.getContext("2d")!;
        drawCenterCroppedImage(ctx, img, SIZE);
        setProcessedImageDataUrl(canvas.toDataURL("image/png"));

        pixelData = ctx.getImageData(0, 0, SIZE, SIZE).data;
        pixelDataRef.current = pixelData;
      }

      const collected: DisplayResult[] = [];
      for (let i = 0; i < selected.length; i++) {
        const modelId = selected[i];
        setProgressModelIdx(i + 1);
        const r = await runEdgeInference(
          modelId,
          pixelData,
          SIZE,
          SIZE,
          (stage, message) => {
            setProgressStage(stage);
            setProgressMessage(message);
          }
        );
        const camBase64 =
          r.camAvailable && r.camGrid
            ? renderCamToBase64(r.camGrid, r.camSize, SIZE)
            : null;
        collected.push({ ...r, camBase64 });
      }

      setResults(collected);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Something went wrong running inference."
      );
    } finally {
      setLoading(false);
      setProgressStage(0);
    }
  };

  const modelsById = useMemo(
    () => Object.fromEntries(MODELS.map((m) => [m.id, m])) as Record<string, ModelStat>,
    []
  );

  const totalStages = 3;
  const currentProgress = progressStage / totalStages;

  return (
    <main className="min-h-screen lg:h-screen lg:max-h-screen lg:overflow-hidden bg-[#060809] flex flex-col text-paper selection:bg-signal selection:text-ink">
      <div className="absolute inset-0 bg-radial-fade opacity-30 pointer-events-none z-0" />
      <Nav />

      <div className="flex-none px-6 pt-24 pb-0 border-b border-white/5 z-10 bg-[#060809]/80 backdrop-blur-md sticky top-0 lg:static">
        <div className="flex items-center justify-between pb-4">
          <div className="flex items-center gap-3">
            <Beaker className="w-5 h-5 text-signal" />
            <h1 className="font-display text-xl text-paper tracking-tight drop-shadow-md">
              Inference &amp; Explainability Lab
            </h1>
          </div>
          <button
            onClick={() => setShowHowItWorks((v) => !v)}
            className="hidden md:flex items-center gap-2 text-dim font-body text-sm hover:text-signal transition-colors group cursor-pointer"
            aria-expanded={showHowItWorks}
            aria-controls="how-it-works-panel"
          >
            <Shield className="w-3.5 h-3.5" />
            <span className="border-b border-dashed border-dim/40 group-hover:border-signal/60 pb-px">
              Runs entirely on this device — no server round trip.
            </span>
            <motion.span animate={{ rotate: showHowItWorks ? 180 : 0 }} transition={{ duration: 0.2 }}>
              <ChevronDown className="w-3.5 h-3.5" />
            </motion.span>
          </button>
        </div>

        <AnimatePresence>
          {showHowItWorks && (
            <motion.div
              id="how-it-works-panel"
              initial={{ height: 0, opacity: 0 }}
              animate={{ height: "auto", opacity: 1 }}
              exit={{ height: 0, opacity: 0 }}
              transition={{ duration: 0.3, ease: "easeInOut" }}
              className="overflow-hidden"
            >
              <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4 pb-5 pt-1">
                <div className="rounded-xl border border-white/5 bg-white/[0.02] p-4">
                  <p className="font-mono text-[10px] text-signal uppercase tracking-widest mb-2">100% On-Device</p>
                  <p className="text-dim text-[13px] leading-relaxed">
                    The AI model runs entirely in your browser via WebAssembly. No server, no API call, no upload.
                  </p>
                </div>
                <div className="rounded-xl border border-white/5 bg-white/[0.02] p-4">
                  <p className="font-mono text-[10px] text-signal uppercase tracking-widest mb-2">Zero Data Leakage</p>
                  <p className="text-dim text-[13px] leading-relaxed">
                    Your MRI image never leaves this tab. There is literally no backend server to send it to.
                  </p>
                </div>
                <div className="rounded-xl border border-white/5 bg-white/[0.02] p-4">
                  <p className="font-mono text-[10px] text-signal uppercase tracking-widest mb-2">Local Compute</p>
                  <p className="text-dim text-[13px] leading-relaxed">
                    Preprocessing, neural network inference, and Grad-CAM explainability all run on your CPU via a background thread.
                  </p>
                </div>
                <div className="rounded-xl border border-white/5 bg-white/[0.02] p-4">
                  <p className="font-mono text-[10px] text-signal uppercase tracking-widest mb-2">Works Offline</p>
                  <p className="text-dim text-[13px] leading-relaxed">
                    After the first visit, models are cached locally. Inference works without any internet connection.
                  </p>
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      <div className="flex-1 w-full max-w-[1800px] mx-auto p-4 lg:p-6 grid lg:grid-cols-[400px_1fr] gap-6 lg:gap-8 lg:overflow-hidden z-10">
        
        {/* Left Panel */}
        <div className="flex flex-col lg:h-full lg:overflow-hidden relative gap-6 lg:gap-0">
          
          {/* Scrollable Content */}
          <div className="flex flex-col gap-6 lg:flex-1 lg:overflow-y-auto custom-scrollbar overflow-x-hidden lg:pr-2 lg:pb-4">
            <motion.div
              initial={{ opacity: 0, x: -20 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ duration: 0.5, delay: 0.1 }}
              className="rounded-2xl border border-white/5 bg-panel/40 backdrop-blur-xl p-4 lg:p-6 shadow-2xl"
            >
              <div className="flex items-center justify-between mb-4">
                <h3 className="font-mono text-sm tracking-wide text-paper flex items-center gap-2">
                  <Upload className="w-4 h-4 text-dim" /> Data Source
                </h3>
              </div>

              <div
                onDrop={onDrop}
                onDragOver={(e) => e.preventDefault()}
                onClick={() => fileInputRef.current?.click()}
                className="group relative h-32 lg:h-48 rounded-xl border border-dashed border-white/10 bg-black/20 flex flex-col items-center justify-center cursor-pointer overflow-hidden transition-all hover:border-signal/50 hover:bg-signal/5"
              >
                {imageDataUrl ? (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img
                    src={imageDataUrl}
                    alt="MRI slice"
                    className="max-h-full max-w-full object-contain z-10 transition-transform duration-500 group-hover:scale-105"
                  />
                ) : (
                  <div className="text-center z-10 flex flex-col items-center">
                    <div className="w-10 h-10 rounded-full bg-white/5 flex items-center justify-center mb-3 group-hover:scale-110 transition-transform">
                      <Upload className="w-4 h-4 text-dim group-hover:text-signal transition-colors" />
                    </div>
                    <p className="font-mono text-xs text-dim group-hover:text-paper transition-colors">
                      Drag &amp; Drop MRI Slice<br />or Click to Browse
                    </p>
                  </div>
                )}
              </div>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) handleFile(file);
                  e.target.value = ""; // allow re-selecting the same file
                }}
              />
              {fileName && (
                <p className="mt-3 font-mono text-[11px] text-dim truncate flex items-center gap-2">
                  <span className="w-2 h-2 rounded-full bg-signal" /> {fileName}
                </p>
              )}
            </motion.div>

            <motion.div
              initial={{ opacity: 0, x: -20 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ duration: 0.5, delay: 0.2 }}
            >
              <div className="flex items-center justify-between mb-4 px-2">
                <h3 className="font-mono text-sm tracking-wide text-paper flex items-center gap-2 group">
                  <Cpu className="w-4 h-4 text-dim transition-transform duration-700 group-hover:rotate-180" /> Architecture Scale
                </h3>
              </div>
              <ScatterSelector models={MODELS} selected={selected} onToggle={toggleModel} />
            </motion.div>
          </div>

          {/* Fixed Footer Button */}
          <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.3 }}
            className="flex-none pt-4 pb-4 lg:pb-0 z-20 bg-[#060809] lg:bg-transparent"
          >
            <MagneticButton
              onClick={runInference}
              disabled={loading}
              className={`w-full py-4 rounded-xl font-mono text-sm uppercase tracking-widest transition-all overflow-hidden relative ${loading
                ? "bg-line text-dim cursor-wait"
                : "bg-signal text-ink hover:shadow-[0_0_40px_-5px_rgba(62,217,196,0.6)] active:scale-[0.98] before:absolute before:inset-0 before:-translate-x-full before:animate-[shimmer_2s_infinite] before:bg-gradient-to-r before:from-transparent before:via-white/30 before:to-transparent"
                }`}
            >
              <div className="flex items-center justify-center gap-2">
                {loading ? (
                  <motion.div
                    animate={{ rotate: 360 }}
                    transition={{ repeat: Infinity, duration: 1, ease: "linear" }}
                  >
                    <Activity className="w-4 h-4" />
                  </motion.div>
                ) : (
                  <Zap className="w-4 h-4" />
                )}
                {loading ? "Computing..." : "Run on this device"}
              </div>
            </MagneticButton>

            {error && (
              <motion.p
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                className="mt-4 font-mono text-xs text-alert border border-alert/30 bg-alert/10 rounded-lg px-4 py-3"
              >
                {error}
              </motion.p>
            )}
          </motion.div>
        </div>

        <div className="min-h-[500px] lg:min-h-0 lg:h-full flex flex-col bg-panel/10 rounded-2xl border border-white/5 overflow-hidden relative">
          <AnimatePresence mode="wait">
            {!results && !loading && (
              <motion.div
                key="empty"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="flex-1 flex flex-col items-center justify-center text-dim min-h-[500px]"
              >
                <BrainCircuit className="w-16 h-16 opacity-20 mb-4" />
                <p className="font-mono text-sm tracking-widest uppercase">Waiting for input</p>
              </motion.div>
            )}

            {loading && (
              <motion.div
                key="loading"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="flex-1 flex flex-col items-center justify-center bg-signal/5 min-h-[500px] gap-6"
              >
                <div className="w-64 space-y-3">
                  <div className="h-1.5 bg-black/50 rounded-full overflow-hidden">
                    <motion.div
                      className="h-full bg-signal rounded-full shadow-[0_0_10px_rgba(62,217,196,0.6)]"
                      initial={{ width: "2%" }}
                      animate={{ width: `${Math.max(5, currentProgress * 100)}%` }}
                      transition={{ duration: 0.3, ease: "easeOut" }}
                    />
                  </div>
                  <div className="flex justify-between items-center">
                    <p className="font-mono text-[10px] text-signal tracking-widest uppercase">
                      {progressMessage}
                    </p>
                    <p className="font-mono text-[10px] text-dim">
                      {progressModelIdx}/{selected.length}
                    </p>
                  </div>
                </div>
                <div className="flex gap-2 items-end h-8">
                  {[0, 1, 2, 3, 4].map((i) => (
                    <motion.div
                      key={i}
                      className="w-1.5 bg-signal rounded-full"
                      animate={{ height: ["20%", "100%", "20%"] }}
                      transition={{ repeat: Infinity, duration: 1, delay: i * 0.1 }}
                    />
                  ))}
                </div>
              </motion.div>
            )}

            {results && (
              <motion.div
                key="results"
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                className="flex-1 overflow-y-auto custom-scrollbar p-6 space-y-6"
              >
                <div className="flex items-center justify-between border-b border-white/10 pb-4">
                  <div>
                    <h2 className="font-display text-2xl text-paper">Inference Telemetry</h2>
                    <p className="font-mono text-[10px] text-signal mt-1 uppercase tracking-widest">
                      On-device (WASM) — nothing left this browser
                    </p>
                  </div>
                  <div className="flex items-center gap-3">
                    <span className="font-mono text-xs text-dim">CAM overlay</span>
                    <button
                      onClick={() => setShowCam(!showCam)}
                      role="switch"
                      aria-checked={showCam}
                      aria-label={showCam ? "Hide CAM overlay" : "Show CAM overlay"}
                      className={`relative w-10 h-5 rounded-full transition-colors ${showCam ? "bg-signal" : "bg-line"}`}
                    >
                      <motion.div
                        className="absolute top-1 w-3 h-3 bg-white rounded-full"
                        animate={{ left: showCam ? "calc(100% - 16px)" : "4px" }}
                        transition={{ type: "spring", stiffness: 500, damping: 30 }}
                      />
                    </button>
                  </div>
                </div>

                <div className="grid gap-6">
                  {results.map((r, i) => {
                    const meta = modelsById[r.modelId];
                    const topClass = r.label;

                    return (
                      <motion.div
                        key={r.modelId}
                        initial={{ opacity: 0, scale: 0.95 }}
                        animate={{ opacity: 1, scale: 1 }}
                        transition={{ delay: i * 0.1, duration: 0.4 }}
                        className="rounded-2xl border border-white/10 bg-panel/60 p-5 overflow-hidden relative group"
                      >
                        <div className="grid md:grid-cols-[1fr_240px] gap-6">
                          <div>
                            <div className="flex items-baseline justify-between mb-6">
                              <div>
                                <h3 className="font-display text-xl text-paper">
                                  {meta?.name ?? r.modelId}
                                </h3>
                                <p className="font-mono text-xs text-dim mt-1">
                                  Latency: <span className="text-paper">{r.latencyMs.toFixed(1)} ms</span>
                                </p>
                              </div>
                              <div className="text-right">
                                <span className="block font-mono text-2xl text-signal capitalize">
                                  {topClass}
                                </span>
                                <span className="font-mono text-[10px] text-dim uppercase tracking-widest">
                                  Prediction
                                </span>
                              </div>
                            </div>

                            <div className="space-y-4">
                              <p className="font-mono text-[10px] text-dim uppercase tracking-widest mb-2">
                                Confidence Distribution
                              </p>
                              {Object.entries(r.classProbs)
                                .sort((a, b) => b[1] - a[1])
                                .map(([cls, p]) => (
                                  <div key={cls} className="flex items-center gap-4">
                                    <span className="w-24 font-mono text-[11px] text-dim capitalize shrink-0">
                                      {cls}
                                    </span>
                                    <div className="flex-1 h-1 bg-black/50 rounded-full overflow-hidden relative">
                                      <motion.div
                                        initial={{ width: 0 }}
                                        animate={{ width: `${p * 100}%` }}
                                        transition={{ duration: 1, delay: 0.2 + i * 0.1, ease: "easeOut" }}
                                        className={`absolute inset-y-0 left-0 ${cls === topClass ? "bg-signal shadow-[0_0_10px_rgba(62,217,196,0.8)]" : "bg-white/20"}`}
                                      />
                                    </div>
                                    <span className={`w-12 font-mono text-[11px] text-right ${cls === topClass ? "text-signal" : "text-dim"}`}>
                                      {(p * 100).toFixed(1)}%
                                    </span>
                                  </div>
                                ))}
                            </div>
                          </div>

                          <div className="relative h-48 md:h-full min-h-[180px] rounded-xl overflow-hidden border border-white/5 bg-black/40 flex items-center justify-center">
                            {processedImageDataUrl && (
                              <motion.img
                                initial={{ opacity: 0 }}
                                animate={{ opacity: 1 }}
                                src={processedImageDataUrl}
                                alt="Exact model input (256x256, center-cropped)"
                                className="absolute inset-0 h-full w-full object-contain bg-black"
                              />
                            )}

                            {r.camBase64 && showCam && (
                              <motion.img
                                initial={{ opacity: 0 }}
                                animate={{ opacity: 1 }}
                                src={r.camBase64}
                                alt="Class activation map overlay"
                                className="absolute inset-0 h-full w-full object-contain"
                              />
                            )}

                            {!r.camAvailable && (
                              <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 bg-black/75 px-4 text-center">
                                <EyeOff className="h-5 w-5 text-dim" />
                                <p className="font-mono text-[10px] uppercase tracking-widest text-dim">
                                  CAM unavailable — model not yet re-exported with head_features output
                                </p>
                              </div>
                            )}

                            {r.camAvailable && (
                              <div className="absolute top-2 right-2 px-2 py-1 bg-black/80 backdrop-blur-md rounded border border-white/10 font-mono text-[9px] uppercase tracking-widest text-signal">
                                {showCam ? "Exact CAM" : "Raw MRI"}
                              </div>
                            )}
                          </div>
                        </div>
                      </motion.div>
                    );
                  })}
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>
    </main>
  );
}
