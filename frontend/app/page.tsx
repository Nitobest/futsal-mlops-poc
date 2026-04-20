"use client";

import React, { useState } from 'react';
import { Target, RefreshCw, AlertCircle } from 'lucide-react';
import { useShotAnalysis } from '../hooks/useShotAnalysis';
import { Dropzone } from '../components/organisms/Dropzone';
import { ProcessTerminal } from '../components/organisms/ProcessTerminal';
import { GoalGrid } from '../components/organisms/GoalGrid';
import { Scoreboard } from '../components/organisms/Scoreboard';
import { CoachingAI } from '../components/organisms/CoachingAI';
import { BiomechanicsGrid } from '../components/organisms/BiomechanicsGrid';
import { RAGEvaluationPanel } from '../components/organisms/RAGEvaluationPanel';
import { Button } from '../components/atoms/Button';

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [selectedZone, setSelectedZone] = useState<string | null>(null);
  const { analyze, simulate, setZone, status, result, error, progressMessage, reset } = useShotAnalysis();

  const isIdle = status === 'idle';
  const isProcessing = ['uploading', 'processing', 'analyzed', 'finalizing'].includes(status);
  const isCompleted = status === 'completed';

  const handleScrollToTop = () => {
    if (typeof window !== 'undefined') window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleZoneSelect = (zone: string) => {
    setSelectedZone(zone);
    setZone(zone);
  };

  const handleReset = () => {
    setFile(null);
    setSelectedZone(null);
    reset();
  };

  return (
    <div className="min-h-screen bg-background border-slate-200/60 transition-colors duration-500 overflow-x-hidden selection:bg-brand-100">
      <div className="fixed inset-0 pointer-events-none bg-[radial-gradient(ellipse_at_top,_var(--tw-gradient-stops))] from-slate-100 via-white to-white z-0" />
      <div className="fixed top-[-20%] left-[-10%] w-[50%] h-[50%] bg-brand-200/20 blur-[100px] rounded-full mix-blend-multiply pointer-events-none z-0 auto" />

      {/* Compact Navbar */}
      <nav className="sticky top-0 z-50 glass border-b border-slate-200/50 px-6 py-3">
        <div className="max-w-7xl mx-auto flex justify-between items-center">
          <div className="flex items-center gap-3 group cursor-pointer" onClick={handleScrollToTop}>
            <div className="bg-slate-900 p-2 rounded-xl group-hover:rotate-[360deg] transition-transform duration-700 shadow-xl shadow-slate-900/10">
              <Target className="text-white" size={16} />
            </div>
            <div className="flex flex-col">
              <span className="font-extrabold text-lg tracking-tighter text-slate-900 leading-none">FIBA-UAO</span>
              <span className="text-[9px] font-bold text-brand-500 uppercase tracking-widest mt-0.5">Intelligence Lab</span>
            </div>
          </div>
        </div>
      </nav>

      {/* Main Layout: Reduced gaps, tighter grid */}
      <main className="max-w-7xl mx-auto px-4 py-8 relative z-10 w-full">
        <div className="flex flex-col lg:flex-row gap-6 items-start w-full">

          {/* Controller Panel (Left) */}
          <div className="w-full lg:w-[320px] lg:sticky lg:top-24 space-y-5">
            <header className="space-y-2">
              <div className="inline-flex items-center gap-1.5 px-2.5 py-1 bg-brand-50 text-brand-600 rounded-lg border border-brand-100">
                <div className="w-1.5 h-1.5 rounded-full bg-brand-500 animate-pulse" />
                <span className="text-[9px] font-black uppercase tracking-widest">YOLOv11-Pose + RAG</span>
              </div>
              <h1 className="text-4xl font-black text-slate-900 tracking-tighter leading-none">
                Futsal Precision <span className="text-brand-600">Analytics</span>
              </h1>
              <p className="text-slate-500 text-sm leading-relaxed font-medium">
                Evalúa técnica, biomecánica y efectividad de tiro mediante IA generativa.
              </p>
            </header>

            <div className="space-y-5">
              {isCompleted ? (
                <div className="space-y-4 animate-in zoom-in-95 duration-500">
                  <div className="p-4 bg-white rounded-2xl border border-slate-200 shadow-sm text-center space-y-3">
                    <div className="w-10 h-10 bg-brand-50 text-brand-500 rounded-full flex items-center justify-center mx-auto shadow-inner">
                      <RefreshCw size={20} />
                    </div>
                    <div>
                      <h3 className="text-sm font-bold text-slate-900">Análisis Concluido</h3>
                      <p className="text-slate-400 text-xs mt-0.5">Carga un nuevo vector de video MP4.</p>
                    </div>
                    <Button onClick={handleReset} className="w-full">Nuevo Análisis</Button>
                  </div>

                  <div className="p-4 bg-white rounded-2xl border border-slate-200 shadow-sm">
                    <GoalGrid onSelect={handleZoneSelect} selectedZone={selectedZone} disabled={false} />
                  </div>
                </div>
              ) : isProcessing ? (
                <div className="space-y-4 flex flex-col items-center animate-in slide-in-from-bottom-8 duration-700 w-full">
                  <ProcessTerminal message={progressMessage} status={status} />
                  <div className="p-4 bg-white rounded-2xl border border-slate-200 shadow-sm opacity-50 pointer-events-none w-full">
                    <GoalGrid onSelect={() => { }} selectedZone={null} disabled={true} />
                  </div>
                </div>
              ) : (
                <div className="animate-in slide-in-from-bottom-8 duration-700 w-full relative z-20">
                  <Dropzone
                    file={file}
                    onFileSelect={setFile}
                    onClear={() => setFile(null)}
                    onAnalyze={() => file && analyze(file)}
                    onSimulate={simulate}
                    disabled={!isIdle}
                  />
                </div>
              )}

              {error && (
                <div className="p-3 bg-red-50 border border-red-100 rounded-xl flex gap-2 text-red-600 animate-in fade-in duration-300">
                  <AlertCircle size={14} className="shrink-0" />
                  <p className="text-[11px] font-bold">{error}</p>
                </div>
              )}
            </div>
          </div>

          {/* Results Dashboard (Right) */}
          <div className="flex-1 w-full min-h-[500px]">
            {!result ? (
              <div className="h-full w-full rounded-2xl border border-dashed border-slate-200 bg-slate-50/50 flex flex-col items-center justify-center p-8 text-center group min-h-[500px]">
                <div className="p-5 bg-white rounded-full shadow-lg shadow-slate-200/50 text-slate-200 group-hover:scale-105 transition-transform mb-5 border border-slate-100">
                  <Target size={30} strokeWidth={1.5} />
                </div>
                <div className="max-w-sm space-y-2">
                  <h3 className="text-sm font-bold text-slate-400 uppercase tracking-widest">Esperando Video...</h3>
                  <p className="text-slate-400/80 text-[11px] font-medium leading-relaxed">
                    El panel de resultados mostrará métricas cinemáticas, puntuación predictiva y retroalimentación táctica autogenerada por el ecosistema híbrido (Rules + LLM).
                  </p>
                </div>
              </div>
            ) : (
              <div className="space-y-5 animate-in fade-in slide-in-from-right-8 duration-1000 origin-left">
                <Scoreboard result={result} />
                
                <BiomechanicsGrid biomechanics={result.biomechanics} />

                <CoachingAI recommendation={result.recommendation} />

                <RAGEvaluationPanel evaluation={result.evaluation} />
              </div>
            )}
          </div>

        </div>
      </main>
    </div>
  );
}
