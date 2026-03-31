"use client";

import React, { useState } from 'react';
import { Target, RefreshCw, Github, AlertCircle } from 'lucide-react';
import { useShotAnalysis } from '../hooks/useShotAnalysis';
import { Dropzone } from '../components/upload/Dropzone';
import { ProcessTerminal } from '../components/analysis/ProcessTerminal';
import { GoalGrid } from '../components/analysis/GoalGrid';
import { Scoreboard, CoachingAI, BiomechanicsGrid, RAGEvaluationPanel } from '../components/analysis/Dashboard';
import { Button, Badge } from '../components/ui/base';

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [selectedZone, setSelectedZone] = useState<string | null>(null);
  const { analyze, setZone, status, result, error, progressMessage, reset } = useShotAnalysis();

  const isIdle = status === 'idle';
  const isProcessing = ['uploading', 'processing', 'analyzed', 'finalizing'].includes(status);
  const isCompleted = status === 'completed';

  const handleScrollToTop = () => {
    if (typeof window !== 'undefined') {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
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
      {/* Background Graphic */}
      <div className="fixed inset-0 pointer-events-none bg-[radial-gradient(ellipse_at_top,_var(--tw-gradient-stops))] from-slate-100 via-white to-white z-0" />
      <div className="fixed top-[-20%] left-[-10%] w-[50%] h-[50%] bg-brand-200/20 blur-[120px] rounded-full mix-blend-multiply pointer-events-none z-0 animate-pulse" />

      {/* Navbar */}
      <nav className="sticky top-0 z-50 glass border-b border-slate-200/50 px-6 py-4">
        <div className="max-w-7xl mx-auto flex justify-between items-center">
          <div className="flex items-center gap-3 group cursor-pointer" onClick={handleScrollToTop}>
            <div className="bg-slate-900 p-2 rounded-[1rem] group-hover:rotate-[360deg] transition-transform duration-700 shadow-xl shadow-slate-900/10">
              <Target className="text-white" size={20} />
            </div>
            <div className="flex flex-col">
              <span className="font-extrabold text-xl tracking-tighter text-slate-900 leading-none">FIBA-UAO</span>
              <span className="text-[10px] font-bold text-brand-500 uppercase tracking-widest mt-1">Intelligence Lab</span>
            </div>
          </div>

          <div className="flex items-center gap-6">
            <div className="hidden md:flex gap-6 text-[11px] font-black text-slate-400 uppercase tracking-widest">
              <span className="hover:text-brand-500 cursor-pointer transition-colors">Metodología</span>
              <span className="hover:text-brand-500 cursor-pointer transition-colors">Proyecto de Grado</span>
            </div>
          </div>
        </div>
      </nav>

      <main className="max-w-[90rem] mx-auto px-6 py-12 lg:py-20 relative z-10">
        <div className="flex flex-col xl:flex-row gap-16 items-start">

          {/* Controller Panel (Left) */}
          <div className="w-full xl:w-[460px] xl:sticky xl:top-32 space-y-10">
            <header className="space-y-4">
              <div className="inline-flex items-center gap-2 px-3 py-1 bg-brand-50 text-brand-600 rounded-full border border-brand-100">
                <div className="w-1.5 h-1.5 rounded-full bg-brand-500 animate-pulse" />
                <span className="text-[10px] font-black uppercase tracking-widest">YOLOv11-Pose + LLM RAG</span>
              </div>
              <h1 className="text-5xl lg:text-6xl font-black text-slate-900 tracking-tighter leading-[0.9]">
                Futsal Precision <span className="text-brand-600">Analytics</span>
              </h1>
              <p className="text-slate-500 text-lg leading-relaxed font-medium">
                Evalúa técnica, biomecánica y efectividad de tiro mediante IA generativa.
              </p>
            </header>

            <div className="space-y-6">
              {isCompleted ? (
                <div className="space-y-4 animate-in zoom-in-95 duration-500">
                  <div className="p-8 bg-white rounded-[2.5rem] border border-slate-200 shadow-sm text-center space-y-6 text-slate-900">
                    <div className="w-20 h-20 bg-brand-50 text-brand-500 rounded-full flex items-center justify-center mx-auto shadow-inner">
                      <RefreshCw size={32} />
                    </div>
                    <div className="space-y-2">
                      <h3 className="text-xl font-bold">Análisis Completado</h3>
                      <p className="text-slate-400 text-sm leading-relaxed px-4">
                        Sube otro video para procesar un nuevo lanzamiento de futsal.
                      </p>
                    </div>
                    <Button onClick={handleReset} className="w-full h-14 rounded-2xl" variant="primary">
                      Nuevo Análisis
                    </Button>
                  </div>
                  
                  <div className="p-8 bg-white rounded-[2.5rem] border border-slate-200 shadow-sm">
                    <GoalGrid onSelect={handleZoneSelect} selectedZone={selectedZone} disabled={false} />
                  </div>
                </div>
              ) : isProcessing ? (
                <div className="space-y-6 animate-in slide-in-from-bottom-8 duration-700 w-full">
                  <ProcessTerminal message={progressMessage} status={status} />
                  <div className="p-8 bg-white rounded-[2.5rem] border border-slate-200 shadow-sm opacity-60 pointer-events-none">
                    <GoalGrid onSelect={() => {}} selectedZone={null} disabled={true} />
                  </div>
                </div>
              ) : (
                <div className="animate-in slide-in-from-bottom-8 duration-700 w-full relative z-20">
                  <Dropzone
                    file={file}
                    onFileSelect={setFile}
                    onClear={() => setFile(null)}
                    onAnalyze={() => file && analyze(file)}
                    disabled={!isIdle}
                  />
                </div>
              )}

              {error && (
                <div className="p-4 bg-red-50 border border-red-100 rounded-2xl flex gap-3 text-red-600 animate-in fade-in duration-300">
                  <AlertCircle size={20} className="shrink-0" />
                  <p className="text-sm font-bold">{error}</p>
                </div>
              )}
            </div>
          </div>

          {/* Results Dashboard (Right) */}
          <div className="flex-1 w-full min-h-[600px]">
            {!result ? (
              <div className="h-full rounded-[3rem] border-2 border-dashed border-slate-200/80 bg-slate-50/50 flex flex-col items-center justify-center p-12 text-center group min-h-[700px]">
                <div className="p-10 bg-white rounded-full shadow-xl shadow-slate-200/50 text-slate-200 group-hover:scale-110 transition-transform duration-500 mb-8 border border-slate-100">
                  <Target size={80} strokeWidth={1} />
                </div>
                <div className="max-w-md space-y-4">
                  <h3 className="text-xl font-bold text-slate-400 uppercase tracking-widest">Esperando Video...</h3>
                  <p className="text-slate-400/80 font-medium leading-relaxed">
                    El panel de resultados mostrará métricas cinemáticas, puntuación predictiva y retroalimentación táctica autogenerada por el ecosistema híbrido (Rules + LLM).
                  </p>
                </div>
              </div>
            ) : (
              <div className="space-y-8 animate-in fade-in slide-in-from-right-8 duration-1000 origin-left">
                {/* Scoreboard and Prediction */}
                <Scoreboard result={result} />

                {/* Main Analysis Grid */}
                <div className="grid grid-cols-1 2xl:grid-cols-12 gap-8 items-stretch">
                  <div className="2xl:col-span-7 space-y-8">
                    <CoachingAI recommendation={result.recommendation} />
                    <RAGEvaluationPanel evaluation={result.evaluation} />
                  </div>
                  
                  <div className="2xl:col-span-5 flex flex-col gap-8">
                    <div className="flex-1">
                      <BiomechanicsGrid biomechanics={result.biomechanics} />
                    </div>
                    {/* Telemetry info box */}
                    <div className="p-8 bg-slate-900 rounded-[2.5rem] shadow-xl text-slate-300 space-y-4">
                      <h4 className="font-bold text-white mb-2 uppercase tracking-widest text-xs">Especificaciones del Análisis</h4>
                      <p className="text-sm font-mono leading-relaxed opacity-80">
                        Sección transversal de 17 vectores de pose.<br/>
                        Umbral de confianza biomecánica OK ({'>'}0.75).<br/>
                        Interpolación espacial interpolada spline C3.<br/>
                      </p>
                    </div>
                  </div>
                </div>

                {/* System Footnote */}
                <div className="px-8 py-6 bg-white rounded-[2rem] flex flex-col sm:flex-row items-center justify-between gap-6 border border-slate-200 shadow-sm text-slate-900">
                  <div className="flex items-center gap-4">
                    <div className="w-12 h-12 bg-slate-900 rounded-xl flex items-center justify-center text-white font-black text-xs uppercase tracking-tighter">UAO</div>
                    <div>
                      <p className="text-[10px] font-black text-slate-400 uppercase tracking-widest mb-0.5">Módulo Académico</p>
                      <p className="text-sm font-bold">Tesis de Maestría IA — Daniela Gómez Ayalde</p>
                    </div>
                  </div>
                  <Badge variant="success">Pipeline unificado v2.0</Badge>
                </div>
              </div>
            )}
          </div>

        </div>
      </main>
    </div>
  );
}
