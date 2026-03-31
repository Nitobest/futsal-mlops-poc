import React from 'react';
import { Trophy, Target, Zap, BrainCircuit, CheckCircle2, Gauge, Activity, Database, Sparkles } from 'lucide-react';
import { Card, Badge } from '../ui/base';
import { ShotDetail, BiomechanicsData, RecommendationData, EvaluationData } from '../../types/shot';

export const Scoreboard = ({ result }: { result: ShotDetail }) => {
  const isGoal = result.effectiveness?.is_goal;
  const isGoalPredicted = result.classification?.predicted_label === 'good_technique';

  return (
    <Card className="relative overflow-hidden border-none shadow-[0_20px_50px_rgba(8,_112,_184,_0.07)]">
      <div className="absolute top-0 right-0 p-8">
        <Trophy className="text-brand-500 opacity-5" size={160} />
      </div>
      
      <div className="relative z-10 flex flex-col md:flex-row justify-between items-start md:items-center gap-8">
        <div className="space-y-3">
          <Badge variant={isGoal ? 'success' : (isGoal === false ? 'warning' : 'brand')}>
            {isGoal ? 'GOL REGISTRADO' : (isGoal === false ? 'FUERA O ATAJADA' : 'ZONA DE IMPACTO')}
          </Badge>
          <h2 className="text-5xl md:text-6xl font-black text-slate-900 tracking-tighter capitalize leading-tight">
            {result.impact_zone ? result.impact_zone.replace(/_/g, ' ') : 'Procesando...'}
          </h2>
          <div className="flex items-center gap-2 text-slate-400 font-medium">
            <Target size={16} /> Futsal Precision Analytics
          </div>
        </div>

        <div className="bg-brand-50 rounded-[2rem] p-8 text-center min-w-[180px] border border-brand-100 shadow-inner">
          <p className="text-[10px] font-black text-brand-400 uppercase tracking-[0.2em] mb-2">Efectividad Global</p>
          <div className="flex items-baseline justify-center">
            <span className="text-7xl font-black text-brand-600 tracking-tighter">
              {result.effectiveness?.numeric_value ?? '-'}
            </span>
            <span className="text-2xl font-bold text-brand-300 ml-1">/5</span>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mt-10">
        <div className="p-4 bg-slate-50/80 rounded-2xl border border-slate-100">
          <p className="text-[10px] font-bold text-slate-400 uppercase mb-1 tracking-widest">Predicción ML</p>
          <p className="font-bold text-slate-800 capitalize truncate">
            {result.classification?.predicted_label?.replace(/_/g, ' ') || 'N/A'}
          </p>
        </div>
        <div className="p-4 bg-slate-50/80 rounded-2xl border border-slate-100">
          <p className="text-[10px] font-bold text-slate-400 uppercase mb-1 tracking-widest">Confianza Modelo</p>
          <p className="font-bold text-slate-800">
            {result.classification ? (result.classification.confidence * 100).toFixed(0) + '%' : 'N/A'}
          </p>
        </div>
        <div className="p-4 bg-slate-50/80 rounded-2xl border border-slate-100">
          <p className="text-[10px] font-bold text-slate-400 uppercase mb-1 tracking-widest">Evaluación Categoría</p>
          <p className="font-bold text-slate-800 capitalize truncate">
            {result.effectiveness?.category?.replace(/_/g, ' ') || 'N/A'}
          </p>
        </div>
        <div className="p-4 bg-slate-50/80 rounded-2xl border border-slate-100">
          <p className="text-[10px] font-bold text-slate-400 uppercase mb-1 tracking-widest">Hash Ejecución</p>
          <p className="font-mono text-xs text-slate-500 truncate">{result.id.substring(0, 12)}</p>
        </div>
      </div>
    </Card>
  );
};

export const CoachingAI = ({ recommendation }: { recommendation?: RecommendationData }) => {
  if (!recommendation) return null;

  return (
    <div className="glass-dark rounded-[2.5rem] p-8 md:p-10 shadow-2xl space-y-8 relative overflow-hidden group">
      <div className="absolute top-0 right-0 w-80 h-80 bg-brand-500/10 rounded-full blur-[100px] -translate-y-1/2 translate-x-1/3" />
      
      <div className="flex items-center justify-between relative z-10">
        <div className="flex items-center gap-4">
          <div className="bg-brand-500 p-3 rounded-2xl shadow-[0_0_30px_rgba(59,130,246,0.3)]">
            <BrainCircuit size={28} className="text-white" />
          </div>
          <div>
            <h3 className="text-2xl font-bold text-white tracking-tight">Reporte Coaching RAG</h3>
            <p className="text-brand-400/60 text-xs font-bold uppercase tracking-widest">Generación Aumentada (LLM)</p>
          </div>
        </div>
        <div className="hidden md:flex items-center gap-2 px-4 py-2 bg-white/5 rounded-2xl border border-white/10">
          <Sparkles size={14} className="text-brand-400" />
          <span className="text-[10px] font-bold text-white/80 uppercase tracking-widest italic flex items-center gap-2">
            AI Generated
            {recommendation.is_mock && <span className="text-brand-400">(Mock Mode)</span>}
          </span>
        </div>
      </div>

      <div className="space-y-6 relative z-10">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          <div className="p-5 bg-white/5 rounded-2xl border border-white/[0.05]">
            <p className="text-[10px] font-black text-brand-400 uppercase tracking-widest mb-2">Diagnóstico Biomecánico</p>
            <p className="text-sm font-medium text-white/90 leading-relaxed italic">
              "{recommendation.summary}"
            </p>
          </div>
          <div className="p-5 bg-white/5 rounded-2xl border border-white/[0.05]">
            <p className="text-[10px] font-black text-brand-400 uppercase tracking-widest mb-2">Prioridad a Corregir</p>
            <p className="text-sm font-bold text-white capitalize">
              {recommendation.key_issue.replace(/_/g, ' ')}
            </p>
          </div>
        </div>

        <div className="p-6 md:p-8 bg-white/5 rounded-[2rem] border border-white/10 space-y-4 backdrop-blur-sm">
          <p className="text-[10px] font-black text-emerald-400 uppercase tracking-[0.3em]">Consejo Técnico</p>
          <p className="text-xl md:text-2xl font-bold text-white leading-snug tracking-tight">
            {recommendation.feedback_text}
          </p>
        </div>

        {recommendation.drill_suggestion && (
          <div className="p-5 bg-brand-500/10 rounded-[1.5rem] border border-brand-500/20">
            <p className="text-[10px] font-black text-brand-400 uppercase tracking-widest mb-2">Ejercicio Sugerido</p>
            <p className="text-sm font-medium text-brand-100/90 leading-relaxed">
              {recommendation.drill_suggestion}
            </p>
          </div>
        )}

        <div className="flex items-center justify-between pt-6 border-t border-white/10">
          <Badge variant="brand">Grounded Synthesis</Badge>
          <div className="text-[10px] font-bold text-white/30 uppercase tracking-tighter">
            LLM Confidence: {(recommendation.confidence * 100).toFixed(1)}%
          </div>
        </div>
      </div>
    </div>
  );
};

export const BiomechanicsGrid = ({ biomechanics }: { biomechanics?: BiomechanicsData }) => {
  // Helpers
  const formatRadToDeg = (rad: number | undefined) => rad ? (rad * (180 / Math.PI)).toFixed(1) + '°' : 'N/A';
  const formatNum = (num: number | undefined, decimals = 2) => num ? num.toFixed(decimals) : 'N/A';

  const stats = [
    { 
      label: 'Ángulo Rodilla (Impacto)', 
      val: formatRadToDeg(biomechanics?.impact_right_knee_angle), 
      icon: <Gauge size={18}/> 
    },
    { 
      label: 'Velocidad Pierna Máxima', 
      val: biomechanics?.peak_vel_delta_right_leg_angle ? formatNum(biomechanics.peak_vel_delta_right_leg_angle, 1) + ' rad/s' : 'N/A', 
      icon: <Zap size={18}/> 
    },
    { 
      label: 'Estabilidad (Swing F)', 
      val: formatNum(biomechanics?.swing_center_mass_y_norm, 3), 
      icon: <Activity size={18}/> 
    },
    { 
      label: 'Rango Ángulo Torso', 
      val: formatRadToDeg(biomechanics?.rom_torso_angle), 
      icon: <CheckCircle2 size={18}/> 
    }
  ];

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
      {stats.map((s, i) => (
        <Card key={i} className="flex flex-col justify-between items-start gap-4 p-6 border border-slate-100 hover:border-brand-200 group">
          <div className="p-2 bg-slate-50 rounded-lg text-slate-400 group-hover:bg-brand-50 group-hover:text-brand-500 transition-colors">
            {s.icon}
          </div>
          <div>
            <p className="text-[10px] font-bold text-slate-400 uppercase tracking-widest mb-1">{s.label}</p>
            <p className="text-xl font-black text-slate-800 tracking-tighter">{s.val}</p>
          </div>
        </Card>
      ))}
    </div>
  );
};

export const RAGEvaluationPanel = ({ evaluation }: { evaluation?: EvaluationData }) => {
  if (!evaluation) return null;

  const metrics = [
    { name: 'Faithfulness', score: evaluation.faithfulness, tooltip: 'Alineación con el Base de Conocimiento' },
    { name: 'Answer Relevance', score: evaluation.answer_relevance, tooltip: 'Relevancia frente al problema clave' },
    { name: 'Context Util', score: evaluation.context_utilization, tooltip: 'Uso de fragmentos recuperados' }
  ];

  const getScoreColor = (score: number) => {
    if (score >= 0.8) return 'bg-emerald-500';
    if (score >= 0.6) return 'bg-brand-500';
    if (score >= 0.4) return 'bg-amber-500';
    return 'bg-red-500';
  };

  return (
    <Card className="p-8 border border-slate-200">
      <div className="flex items-center gap-3 mb-8">
        <div className="p-2 bg-brand-50 text-brand-600 rounded-xl">
          <Database size={20} />
        </div>
        <div>
          <h4 className="font-bold text-slate-800">Evaluación de Calidad RAG</h4>
          <p className="text-xs font-medium text-slate-500">Métricas Semánticas de Pipeline</p>
        </div>
      </div>

      <div className="space-y-6">
        {metrics.map((m, i) => (
          <div key={i} className="space-y-2">
            <div className="flex justify-between items-end">
              <span className="text-[11px] font-bold text-slate-600 uppercase tracking-widest">{m.name}</span>
              <span className="text-xs font-black text-slate-800">{(m.score * 100).toFixed(1)}%</span>
            </div>
            <div className="h-2 w-full bg-slate-100 rounded-full overflow-hidden">
              <div 
                className={`h-full rounded-full ${getScoreColor(m.score)} transition-all duration-1000 ease-out`}
                style={{ width: `${Math.max(0, Math.min(100, m.score * 100))}%` }}
              />
            </div>
          </div>
        ))}
      </div>

      <div className="mt-8 pt-6 border-t border-slate-100 flex items-center justify-between">
        <div className="space-y-1">
          <p className="text-[10px] font-bold text-slate-400 uppercase tracking-widest">Score Global</p>
          <p className="text-2xl font-black text-slate-900">{(evaluation.overall_score * 100).toFixed(1)}%</p>
        </div>
        <Badge variant={evaluation.overall_score >= 0.6 ? 'success' : 'warning'}>
          {evaluation.interpretation}
        </Badge>
      </div>
    </Card>
  );
};
