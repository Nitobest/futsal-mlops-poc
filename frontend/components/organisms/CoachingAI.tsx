import React from 'react';
import { BrainCircuit, Sparkles } from 'lucide-react';
import { Badge } from '../atoms/Badge';
import { RecommendationData } from '../../types/shot';

export const CoachingAI = ({ recommendation }: { recommendation?: RecommendationData }) => {
  if (!recommendation) return null;

  return (
    <div className="glass-dark rounded-2xl p-6 shadow-xl space-y-5 relative overflow-hidden group">
      <div className="absolute top-0 right-0 w-60 h-60 bg-brand-500/10 rounded-full blur-[80px] -translate-y-1/2 translate-x-1/3" />

      <div className="flex items-center justify-between relative z-10">
        <div className="flex items-center gap-3">
          <div className="bg-brand-500 p-2 rounded-xl shadow-[0_0_20px_rgba(59,130,246,0.3)]">
            <BrainCircuit size={18} className="text-white" />
          </div>
          <div>
            <h3 className="text-lg font-bold text-white tracking-tight">Reporte Coaching RAG</h3>
            <p className="text-brand-400/60 text-[9px] font-bold uppercase tracking-widest">Generación Aumentada (LLM)</p>
          </div>
        </div>
        <div className="hidden md:flex items-center gap-1.5 px-3 py-1.5 bg-white/5 rounded-xl border border-white/10">
          <Sparkles size={12} className="text-brand-400" />
          <span className="text-[9px] font-bold text-white/80 uppercase tracking-widest italic flex items-center gap-1.5">
            AI Generated
            {recommendation.is_mock && <span className="text-brand-400">(Mock)</span>}
          </span>
        </div>
      </div>

      <div className="space-y-4 relative z-10">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div className="p-3 bg-white/5 rounded-xl border border-white/[0.05]">
            <p className="text-[9px] font-black text-brand-400 uppercase tracking-widest mb-1.5">Diagnóstico Biomecánico</p>
            <p className="text-xs font-medium text-white/90 leading-relaxed italic">
              "{recommendation.summary}"
            </p>
          </div>
          <div className="p-3 bg-white/5 rounded-xl border border-white/[0.05]">
            <p className="text-[9px] font-black text-brand-400 uppercase tracking-widest mb-1.5">Prioridad a Corregir</p>
            <p className="text-sm font-bold text-white">
              {recommendation.key_issue.replace(/_/g, ' ').toLowerCase().replace(/^\w/, c => c.toUpperCase())}
            </p>
          </div>
        </div>

        <div className="p-5 bg-white/5 rounded-xl border border-white/10 space-y-2 backdrop-blur-sm">
          <p className="text-[9px] font-black text-emerald-400 uppercase tracking-[0.2em]">Consejo Técnico</p>
          <p className="text-sm md:text-base font-bold text-white leading-relaxed tracking-tight">
            {recommendation.feedback_text}
          </p>
        </div>

        {recommendation.drill_suggestion && (
          <div className="p-4 bg-brand-500/10 rounded-xl border border-brand-500/20">
            <p className="text-[9px] font-black text-brand-400 uppercase tracking-widest mb-1.5">Ejercicio Sugerido</p>
            <p className="text-xs font-medium text-brand-100/90 leading-relaxed">
              {recommendation.drill_suggestion}
            </p>
          </div>
        )}

        <div className="flex items-center justify-between pt-4 border-t border-white/10">
          <Badge variant="brand" className="scale-90 origin-left">Grounded Synthesis</Badge>
          <div className="text-[9px] font-bold text-white/40 uppercase tracking-tighter">
            LLM Confidence: {(recommendation.confidence * 100).toFixed(1)}%
          </div>
        </div>
      </div>
    </div>
  );
};
