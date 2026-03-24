"use client";

import React, { useState } from 'react';
import { Target, RefreshCw, Github, AlertCircle } from 'lucide-react';
import { useShotAnalysis } from '../hooks/useShotAnalysis';
import { Dropzone } from '../components/upload/Dropzone';
import { ProcessTerminal } from '../components/analysis/ProcessTerminal';
import { GoalGrid } from '../components/analysis/GoalGrid';
import { Scoreboard, CoachingAI, BiomechanicsGrid } from '../components/analysis/Dashboard';
import { Button, Badge } from '../components/ui/base';

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [selectedZone, setSelectedZone] = useState<string | null>(null);
  const { analyze, setZone, status, result, error, progressMessage, reset } = useShotAnalysis();

  const isIdle = status === 'idle';
  const isProcessing = ['uploading', 'processing', 'finalizing'].includes(status);
  const isCompleted = status === 'completed';

  const handleScrollToTop = () => {
    if (typeof window !== 'undefined') {
      window.scrollTo({ top: 0, behavior: 'smooth' });
    }
  };

  const onStartAnalysis = () => {
    if (file) {
      analyze(file);
    }
  };

  const handleZoneSelect = (zone: string) => {
    setSelectedZone(zone);
    setZone(zone);
  };

  const handleReset = () => {
    setSelectedZone(null);
    reset();
  };

  return (
    <div className="min-h-screen bg-slate-50/50 bg-grid selection:bg-brand-100">
      {/* Dynamic Navbar */}
      <nav className="sticky top-0 z-50 glass border-b border-slate-200/60 px-6 py-4">
        <div className="max-w-7xl mx-auto flex justify-between items-center">
          <div className="flex items-center gap-3 group cursor-pointer" onClick={handleScrollToTop}>
            <div className="bg-slate-900 p-2 rounded-xl group-hover:rotate-[360deg] transition-transform duration-700 shadow-lg shadow-slate-900/20">
              <Target className="text-brand-400" size={20} />
            </div>
            <div className="flex flex-col">
              <span className="font-black text-xl tracking-tighter text-slate-900 leading-none">FIBA-UAO</span>
              <span className="text-[10px] font-bold text-slate-400 uppercase tracking-widest mt-1">Intelligence Lab</span>
            </div>
          </div>

          <div className="flex items-center gap-6">
            <div className="hidden md:flex gap-6 text-[11px] font-black text-slate-400 uppercase tracking-widest">
              <span className="hover:text-brand-500 cursor-pointer transition-colors">Metodología</span>
              <span className="hover:text-brand-500 cursor-pointer transition-colors">Dataset</span>
              <span className="hover:text-brand-500 cursor-pointer transition-colors">Documentación</span>
            </div>
            <div className="h-4 w-[1px] bg-slate-200" />
            <a href="https://github.com" target="_blank" rel="noopener noreferrer" className="text-slate-400 hover:text-slate-900 transition-colors">
              <Github size={20} />
            </a>
          </div>
        </div>
      </nav>

      <main className="max-w-7xl mx-auto px-6 py-12 lg:py-20">
        <div className="flex flex-col lg:flex-row gap-16 items-start">

          {/* Left Side: Controller */}
          <div className="w-full lg:w-[420px] lg:sticky lg:top-32 space-y-10">
            <header className="space-y-4">
              <div className="inline-flex items-center gap-2 px-3 py-1 bg-brand-50 text-brand-600 rounded-full border border-brand-100">
                <div className="w-1.5 h-1.5 rounded-full bg-brand-500 animate-pulse" />
                <span className="text-[10px] font-black uppercase tracking-widest">IA en Tiempo Real</span>
              </div>
              <h1 className="text-5xl lg:text-6xl font-black text-slate-900 tracking-tighter leading-[0.9]">
                Análisis de <span className="text-brand-600">Precisión</span>
              </h1>
              <p className="text-slate-500 text-lg leading-relaxed font-medium">
                Optimiza tu técnica de tiro con métricas avanzadas y feedback biomecánico profesional.
              </p>
            </header>

            <div className="space-y-6">
              {isCompleted ? (
                <div className="space-y-4 animate-in zoom-in-95 duration-500">
                  <div className="p-8 bg-white rounded-[2.5rem] border border-slate-200 shadow-sm text-center space-y-6 text-slate-900">
                    <div className="w-20 h-20 bg-emerald-50 text-emerald-500 rounded-full flex items-center justify-center mx-auto shadow-inner">
                      <RefreshCw size={32} />
                    </div>
                    <div className="space-y-2">
                      <h3 className="text-xl font-bold">¿Analizar otro tiro?</h3>
                      <p className="text-slate-400 text-sm leading-relaxed">
                        Puedes subir un nuevo video para comparar resultados y seguir mejorando.
                      </p>
                    </div>
                    <Button onClick={handleReset} className="w-full h-14 rounded-2xl" variant="primary">
                      Nuevo Análisis
                    </Button>
                  </div>
                  
                  {/* Grid during results to allow correction/verification */}
                  <div className="p-8 bg-white rounded-[2.5rem] border border-slate-200 shadow-sm">
                    <GoalGrid onSelect={handleZoneSelect} selectedZone={selectedZone} disabled={false} />
                  </div>
                </div>
              ) : isProcessing ? (
                <div className="space-y-6 animate-in slide-in-from-bottom-8 duration-700 w-full">
                  <ProcessTerminal message={progressMessage} status={status} />
                  <div className="p-8 bg-white rounded-[2.5rem] border border-slate-200 shadow-sm">
                    <GoalGrid onSelect={handleZoneSelect} selectedZone={selectedZone} disabled={false} />
                  </div>
                </div>
              ) : (
                <div className="animate-in slide-in-from-bottom-8 duration-700 w-full">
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

          {/* Right Side: Dashboard */}
          <div className="flex-1 w-full min-h-[600px]">
            {!result ? (
              <div className="h-full bg-white/40 rounded-[3rem] border-2 border-dashed border-slate-200 flex flex-col items-center justify-center p-12 text-center group min-h-[500px]">
                <div className="p-10 bg-white rounded-full shadow-2xl shadow-slate-200/50 text-slate-200 group-hover:scale-110 transition-transform duration-500 mb-8">
                  <Target size={80} strokeWidth={1} />
                </div>
                <div className="max-w-xs space-y-3">
                  <h3 className="text-2xl font-black text-slate-300 tracking-tight italic uppercase text-slate-900">Data Awaiting</h3>
                  <p className="text-slate-400/60 font-medium leading-relaxed">
                    Inicia el procesamiento para desbloquear el panel de telemetría avanzada.
                  </p>
                </div>
              </div>
            ) : (
              <div className="space-y-8 animate-in fade-in slide-in-from-right-8 duration-1000">
                <Scoreboard result={result} />

                <div className="grid grid-cols-1 xl:grid-cols-12 gap-8 items-stretch">
                  <div className="xl:col-span-7">
                    <CoachingAI recommendation={result.recommendation} />
                  </div>
                  <div className="xl:col-span-5">
                    <BiomechanicsGrid biomechanics={result.biomechanics} />
                  </div>
                </div>

                {/* Technical Footnote */}
                <div className="px-8 py-6 glass rounded-3xl flex items-center justify-between gap-6 border-slate-200/40 shadow-sm text-slate-900">
                  <div className="flex items-center gap-4">
                    <div className="w-10 h-10 bg-slate-900 rounded-xl flex items-center justify-center text-white font-bold text-xs uppercase">UAO</div>
                    <div>
                      <p className="text-[10px] font-black text-slate-400 uppercase tracking-widest mb-0.5">Validación de Modelo</p>
                      <p className="text-xs font-bold">Random Forest Baseline Classifier v1.0.2</p>
                    </div>
                  </div>
                  <Badge variant="success">Sistema Estable</Badge>
                </div>
              </div>
            )}
          </div>
        </div>
      </main>

      <footer className="max-w-7xl mx-auto px-6 py-20 border-t border-slate-200/60 flex flex-col md:flex-row justify-between items-center gap-8 text-center md:text-left text-slate-900">
        <div className="space-y-2">
          <p className="font-black tracking-tighter">FIBA-UAO PRECISION LAB</p>
          <p className="text-xs text-slate-400 font-medium leading-relaxed max-w-sm">
            Diseñado para la excelencia deportiva mediante la convergencia de Visión por Computador y LLMs.
          </p>
        </div>
        <div className="text-[10px] font-black text-slate-300 uppercase tracking-[0.2em] space-y-1">
          <p>© 2026 Universidad Autónoma de Occidente</p>
          <p>Facultad de Ingeniería - Maestría en IA</p>
        </div>
      </footer>
    </div>
  );
}
