import React from 'react';
import { Activity, Terminal, Loader2 } from 'lucide-react';
import { AnalysisStatus } from '../../hooks/useShotAnalysis';

export const ProcessTerminal = ({ message, status }: { message: string, status: AnalysisStatus }) => {
  const getLogs = () => {
    switch(status) {
      case 'uploading':
        return [
          "> [SYSTEM] Conectado a GPU Cluster UAO...",
          "> [DATA] Transferencia de buffer MP4 iniciada..."
        ];
      case 'processing':
        return [
          "> [SYSTEM] Conectado a GPU Cluster UAO.",
          "> [DATA] Transferencia completada. Buffer sincronizado.",
          "> [CV] Inicializando modelo YOLO11x-Pose...",
          "> [CV] Detectando keypoints biomecánicos frame a frame..."
        ];
      case 'analyzed':
        return [
          "> [CV] Extracción de keypoints finalizada: 17 nodos articulares.",
          "> [ML] Computando vectores de características cinemáticas...",
          "> [ML] Random Forest Classifier: Inferencia en progreso...",
          "> [RULES] Umbrales determinísticos: evaluando fallos..."
        ];
      case 'finalizing':
        return [
          "> [ML] Clasificación técnica exitosa.",
          "> [RAG] Recuperando fragmentos de Base de Conocimiento (ChromaDB)...",
          "> [LLM] Sintetizando recomendación interactiva con GPT-5-mini...",
          "> [EVAL] Generando métricas n-gram faithfulness & relevancy..."
        ];
      case 'completed':
        return [
          "> [SYSTEM] Pipeline finalizado exitosamente. Mostrando telemetría."
        ];
      case 'failed':
        return [
          "> [ERROR] Excepción crítica durante la inferencia.",
          "> [SYSTEM] Volcado de memoria guardado en log."
        ];
      default:
        return ["> [IDLE] Esperando stream de datos..."];
    }
  };

  const logs = getLogs();

  return (
    <div className="glass-dark rounded-[2.5rem] p-8 shadow-2xl space-y-6 relative overflow-hidden border-brand-500/20">
      <div className="absolute top-0 right-0 p-8 opacity-10">
        <Activity size={120} className="text-brand-400" />
      </div>
      
      <div className="flex items-center justify-between relative z-10">
        <div className="flex items-center gap-3">
          <div className="p-2 bg-brand-500 rounded-xl shadow-[0_0_20px_rgba(59,130,246,0.5)]">
            <Terminal size={20} className="text-white" />
          </div>
          <h3 className="font-bold text-white text-lg tracking-tight">Consola del Engine</h3>
        </div>
        <div className="flex items-center gap-2 px-3 py-1 bg-white/5 rounded-full border border-white/10">
          <div className={`w-2 h-2 rounded-full ${status === 'failed' ? 'bg-red-500' : 'bg-emerald-500'} animate-pulse`} />
          <span className="text-[10px] font-bold text-white/60 uppercase tracking-widest">
            {status === 'failed' ? 'Error del Sistema' : 'Motor Activo'}
          </span>
        </div>
      </div>

      <div className="space-y-4 relative z-10">
        <div className="flex items-center gap-4 p-4 bg-white/5 rounded-2xl border border-white/10 backdrop-blur-md">
          {status !== 'failed' && status !== 'completed' ? (
             <Loader2 className="text-brand-400 animate-spin" size={24} />
          ) : status === 'failed' ? (
            <Activity className="text-red-500" size={24} />
          ) : (
            <Activity className="text-emerald-500" size={24} />
          )}
          <div className="flex-1">
            <p className="text-white font-medium mb-2">{message || 'Inicializando...'}</p>
            <div className="w-full h-1 bg-white/10 rounded-full overflow-hidden">
              <div 
                className={`h-full ${status === 'failed' ? 'bg-red-500' : 'bg-brand-500'} ${status !== 'failed' && status !== 'completed' ? 'animate-[shimmer_2s_infinite]' : ''}`}
                style={{ width: status === 'completed' || status === 'failed' ? '100%' : '60%' }} 
              />
            </div>
          </div>
        </div>

        <div className="font-mono text-xs text-brand-300/60 p-4 space-y-2 h-40 overflow-y-auto italic leading-relaxed border border-white/5 rounded-xl bg-black/20">
          {logs.map((log, idx) => (
            <p key={idx} className={log.includes('[ERROR]') ? 'text-red-400' : ''}>
              {log}
            </p>
          ))}
          {status !== 'failed' && status !== 'completed' && (
            <p className="animate-pulse">_</p>
          )}
        </div>
      </div>
    </div>
  );
};
