import React from 'react';
import { Trophy, Target, Zap, BrainCircuit, CheckCircle2, Ruler, Thermometer, Gauge } from 'lucide-react';
import { Card, Badge } from '../ui/base';

export const Scoreboard = ({ result }: any) => (
  <Card className="relative overflow-hidden border-none shadow-2xl">
    <div className="absolute top-0 right-0 p-8">
      <Trophy className="text-brand-500 opacity-5" size={160} />
    </div>
    
    <div className="relative z-10 flex flex-col md:flex-row justify-between items-start md:items-center gap-8">
      <div className="space-y-2">
        <Badge variant="brand">Resultado de Ejecución</Badge>
        <h2 className="text-6xl font-black text-slate-900 tracking-tighter capitalize leading-tight">
          {result.impact_zone?.replace('_', ' ')}
        </h2>
        <div className="flex items-center gap-2 text-slate-400 font-medium">
          <Target size={16} /> Precision Zone Analysis
        </div>
      </div>

      <div className="bg-brand-50 rounded-3xl p-8 text-center min-w-[180px] border border-brand-100 shadow-inner">
        <p className="text-[10px] font-black text-brand-400 uppercase tracking-[0.2em] mb-2">Efectividad</p>
        <div className="flex items-baseline justify-center">
          <span className="text-7xl font-black text-brand-600 tracking-tighter">{result.effectiveness?.numeric_value}</span>
          <span className="text-2xl font-bold text-brand-300 ml-1">/5</span>
        </div>
      </div>
    </div>

    <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mt-10">
      <div className="p-4 bg-slate-50 rounded-2xl border border-slate-100">
        <p className="text-[10px] font-bold text-slate-400 uppercase mb-1 tracking-widest">Técnica</p>
        <p className="font-bold text-slate-800 capitalize">{result.classification?.predicted_label?.replace('_', ' ')}</p>
      </div>
      <div className="p-4 bg-slate-50 rounded-2xl border border-slate-100">
        <p className="text-[10px] font-bold text-slate-400 uppercase mb-1 tracking-widest">Confianza</p>
        <p className="font-bold text-slate-800">{(result.classification?.confidence * 100).toFixed(0)}%</p>
      </div>
      <div className="p-4 bg-slate-50 rounded-2xl border border-slate-100">
        <p className="text-[10px] font-bold text-slate-400 uppercase mb-1 tracking-widest">Categoría</p>
        <p className="font-bold text-slate-800 capitalize">{result.effectiveness?.category?.replace('_', ' ')}</p>
      </div>
      <div className="p-4 bg-slate-50 rounded-2xl border border-slate-100">
        <p className="text-[10px] font-bold text-slate-400 uppercase mb-1 tracking-widest">Referencia</p>
        <p className="font-mono text-xs text-slate-500 truncate">{result.id.substring(0, 12)}</p>
      </div>
    </div>
  </Card>
);

export const CoachingAI = ({ recommendation }: any) => (
  <div className="glass-dark rounded-[2.5rem] p-10 shadow-2xl space-y-8 relative overflow-hidden group">
    <div className="absolute top-0 right-0 w-64 h-64 bg-brand-500/10 rounded-full blur-[100px] -translate-y-1/2 translate-x-1/2" />
    
    <div className="flex items-center justify-between relative z-10">
      <div className="flex items-center gap-4">
        <div className="bg-brand-500 p-3 rounded-2xl shadow-xl shadow-brand-500/20 group-hover:rotate-12 transition-transform duration-500">
          <BrainCircuit size={28} className="text-white" />
        </div>
        <div>
          <h3 className="text-2xl font-bold text-white tracking-tight">Reporte de Coaching AI</h3>
          <p className="text-brand-400/60 text-xs font-bold uppercase tracking-widest">Motor RAG Integrado</p>
        </div>
      </div>
      <div className="hidden md:flex items-center gap-2 px-4 py-2 bg-white/5 rounded-2xl border border-white/10">
        <CheckCircle2 size={14} className="text-brand-400" />
        <span className="text-[10px] font-bold text-white/80 uppercase tracking-widest italic">Análisis Certificado</span>
      </div>
    </div>

    <div className="space-y-6 relative z-10">
      <div className="space-y-3">
        <p className="text-[10px] font-black text-brand-400 uppercase tracking-[0.3em]">Diagnóstico</p>
        <p className="text-xl font-medium text-white/90 leading-relaxed italic border-l-4 border-brand-500 pl-6">
          "{recommendation?.summary}"
        </p>
      </div>

      <div className="p-8 bg-white/5 rounded-[2rem] border border-white/10 space-y-4 backdrop-blur-sm group-hover:bg-white/[0.07] transition-colors">
        <p className="text-[10px] font-black text-brand-400 uppercase tracking-[0.3em]">Acción Sugerida</p>
        <p className="text-2xl font-bold text-white leading-snug tracking-tight">
          {recommendation?.feedback_text}
        </p>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-4 pt-6 border-t border-white/10">
        <div className="flex items-center gap-2">
          <Badge variant="brand">Grounded Analysis</Badge>
          <span className="text-[10px] font-mono text-white/30 truncate max-w-[200px]">
            Log: {recommendation?.rationale}
          </span>
        </div>
        <div className="text-[10px] font-bold text-white/20 uppercase tracking-tighter">
          Confidence: {(recommendation?.confidence * 100).toFixed(1)}%
        </div>
      </div>
    </div>
  </div>
);

export const BiomechanicsGrid = ({ biomechanics }: any) => {
  const stats = [
    { label: 'Altura Promedio', val: biomechanics?.mean_height?.toFixed(1) + ' cm', icon: <Ruler size={18}/> },
    { label: 'Máx Ángulo Rodilla', val: biomechanics?.max_knee_angle?.toFixed(1) + '°', icon: <Gauge size={18}/> },
    { label: 'Estabilidad (COM)', val: biomechanics?.com_stability_x?.toFixed(2), icon: <Thermometer size={18}/> },
    { label: 'Ángulo Promedio', val: biomechanics?.mean_knee_angle?.toFixed(1) + '°', icon: <Zap size={18}/> }
  ];

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
      {stats.map((s, i) => (
        <Card key={i} className="flex flex-col justify-between items-start gap-4 p-6 hover:border-brand-200 group">
          <div className="p-2 bg-slate-50 rounded-lg text-slate-400 group-hover:bg-brand-50 group-hover:text-brand-500 transition-colors">
            {s.icon}
          </div>
          <div>
            <p className="text-[10px] font-bold text-slate-400 uppercase tracking-widest mb-1">{s.label}</p>
            <p className="text-2xl font-black text-slate-800 tracking-tighter">{s.val}</p>
          </div>
        </Card>
      ))}
    </div>
  );
};
