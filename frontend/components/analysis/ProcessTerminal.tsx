import React from 'react';
import { Activity, Terminal, Loader2 } from 'lucide-react';

export const ProcessTerminal = ({ message, status }: any) => {
  return (
    <div className="glass-dark rounded-[2.5rem] p-8 shadow-2xl space-y-6 relative overflow-hidden border-brand-500/20">
      <div className="absolute top-0 right-0 p-8 opacity-10">
        <Activity size={120} className="text-brand-400" />
      </div>
      
      <div className="flex items-center justify-between relative z-10">
        <div className="flex items-center gap-3">
          <div className="p-2 bg-brand-500 rounded-xl shadow-lg shadow-brand-500/40">
            <Terminal size={20} className="text-white" />
          </div>
          <h3 className="font-bold text-white text-lg tracking-tight">Telemetría de Análisis</h3>
        </div>
        <div className="flex items-center gap-2 px-3 py-1 bg-white/5 rounded-full border border-white/10">
          <div className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
          <span className="text-[10px] font-bold text-white/60 uppercase tracking-widest">Servidor Activo</span>
        </div>
      </div>

      <div className="space-y-4 relative z-10">
        <div className="flex items-center gap-4 p-4 bg-white/5 rounded-2xl border border-white/10 backdrop-blur-md">
          <Loader2 className="text-brand-400 animate-spin" size={24} />
          <div className="flex-1">
            <p className="text-white font-medium mb-1">{message}</p>
            <div className="w-full h-1 bg-white/10 rounded-full overflow-hidden">
              <div className="h-full bg-brand-500 animate-shimmer" style={{ width: '100%' }} />
            </div>
          </div>
        </div>

        <div className="font-mono text-xs text-brand-300/60 p-4 space-y-2 max-h-32 overflow-hidden italic leading-relaxed">
          <p className="">{`> [INFO] Inicializando motores YOLO11x...`}</p>
          <p className="">{`> [SYSTEM] Conectado a GPU Cluster UAO.`}</p>
          <p className="">{`> [CV] Detectando player_id y keypoints de referencia...`}</p>
          <p className="">{`> [DATA] Buffer de frames sincronizado exitosamente.`}</p>
        </div>
      </div>
    </div>
  );
};
