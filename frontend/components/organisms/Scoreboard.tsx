import React from 'react';
import { Trophy, Target } from 'lucide-react';
import { Card } from '../atoms/Card';
import { Badge } from '../atoms/Badge';
import { ShotDetail } from '../../types/shot';

export const Scoreboard = ({ result }: { result: ShotDetail }) => {
  const isGoal = result.effectiveness?.is_goal;

  return (
    <Card className="relative overflow-hidden border-none shadow-sm h-full">
      <div className="absolute top-0 right-0 p-4">
        <Trophy className="text-brand-500 opacity-5" size={100} />
      </div>

      <div className="relative z-10 flex flex-col md:flex-row justify-between items-start md:items-center gap-6">
        <div className="space-y-2">
          <Badge variant={isGoal ? 'success' : (isGoal === false ? 'warning' : 'brand')}>
            {isGoal ? 'GOL REGISTRADO' : (isGoal === false ? 'FUERA O ATAJADA' : 'ZONA DE IMPACTO')}
          </Badge>
          <h2 className="text-3xl md:text-4xl font-black text-slate-900 tracking-tighter capitalize leading-tight">
            {result.impact_zone ? result.impact_zone.replace(/_/g, ' ') : 'Procesando...'}
          </h2>
          <div className="flex items-center gap-2 text-slate-400 font-medium text-xs">
            <Target size={14} /> Futsal Precision Analytics
          </div>
        </div>

        <div className="bg-brand-50 rounded-xl p-4 text-center min-w-[130px] border border-brand-100 shadow-inner">
          <p className="text-[10px] font-black text-brand-400 uppercase tracking-widest mb-1">Efectividad Global</p>
          <div className="flex items-baseline justify-center">
            <span className="text-5xl font-black text-brand-600 tracking-tighter">
              {result.effectiveness?.numeric_value ?? '-'}
            </span>
            <span className="text-lg font-bold text-brand-300 ml-1">/5</span>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mt-6">
        <div className="p-3 bg-slate-50/80 rounded-xl border border-slate-100">
          <p className="text-[9px] font-bold text-slate-400 uppercase tracking-widest">Predicción ML</p>
          <p className="text-sm font-bold text-slate-800 capitalize truncate">
            {result.classification?.predicted_label?.replace(/_/g, ' ') || 'N/A'}
          </p>
        </div>
        <div className="p-3 bg-slate-50/80 rounded-xl border border-slate-100">
          <p className="text-[9px] font-bold text-slate-400 uppercase tracking-widest">Confianza Modelo</p>
          <p className="text-sm font-bold text-slate-800">
            {result.classification ? (result.classification.confidence * 100).toFixed(0) + '%' : 'N/A'}
          </p>
        </div>
        <div className="p-3 bg-slate-50/80 rounded-xl border border-slate-100">
          <p className="text-[9px] font-bold text-slate-400 uppercase tracking-widest">Evaluación Categoría</p>
          <p className="text-sm font-bold text-slate-800 capitalize truncate">
            {result.effectiveness?.category?.replace(/_/g, ' ') || 'N/A'}
          </p>
        </div>
      </div>
    </Card>
  );
};
