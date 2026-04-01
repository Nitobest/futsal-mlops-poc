import React from 'react';
import { Database } from 'lucide-react';
import { Card } from '../atoms/Card';
import { Badge } from '../atoms/Badge';
import { EvaluationData } from '../../types/shot';

export const RAGEvaluationPanel = ({ evaluation }: { evaluation?: EvaluationData }) => {
  if (!evaluation) return null;

  const metrics = [
    { name: 'Faithfulness', score: evaluation.faithfulness },
    { name: 'Answer Relevance', score: evaluation.answer_relevance },
    { name: 'Context Util', score: evaluation.context_utilization }
  ];

  const getScoreColor = (score: number) => {
    if (score >= 0.8) return 'bg-emerald-500';
    if (score >= 0.6) return 'bg-brand-500';
    if (score >= 0.4) return 'bg-amber-500';
    return 'bg-red-500';
  };

  return (
    <Card className="border border-slate-200 !p-5">
      <div className="flex items-center gap-3 mb-5">
        <div className="p-2 bg-brand-50 text-brand-600 rounded-lg">
          <Database size={16} />
        </div>
        <div>
          <h4 className="font-bold text-sm text-slate-800 tracking-tighter">Evaluación Sistemática RAG</h4>
          <p className="text-[10px] font-medium text-slate-500 uppercase tracking-widest">Métricas Semánticas de Calidad</p>
        </div>
      </div>

      <div className="space-y-4">
        {metrics.map((m, i) => (
          <div key={i} className="space-y-1.5">
            <div className="flex justify-between items-end">
              <span className="text-[9px] font-bold text-slate-600 uppercase tracking-widest">{m.name}</span>
              <span className="text-[10px] font-black text-slate-800">{(m.score * 100).toFixed(1)}%</span>
            </div>
            <div className="h-1.5 w-full bg-slate-100 rounded-full overflow-hidden">
              <div 
                className={`h-full rounded-full ${getScoreColor(m.score)} transition-all duration-1000 ease-out`}
                style={{ width: `${Math.max(0, Math.min(100, m.score * 100))}%` }}
              />
            </div>
          </div>
        ))}
      </div>

      <div className="mt-5 pt-4 border-t border-slate-100 flex items-center justify-between">
        <div className="flex items-baseline gap-2">
          <p className="text-[10px] font-bold text-slate-400 uppercase tracking-widest">Global</p>
          <p className="text-xl font-black text-slate-900">{(evaluation.overall_score * 100).toFixed(1)}%</p>
        </div>
        <Badge variant={evaluation.overall_score >= 0.6 ? 'success' : 'warning'}>
          {evaluation.interpretation}
        </Badge>
      </div>
    </Card>
  );
};
