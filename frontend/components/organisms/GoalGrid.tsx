import React from 'react';
import { Target, CheckCircle2 } from 'lucide-react';

const ZONES = [
  { id: 'upper_left', label: 'Ángulo Izq' },
  { id: 'upper_center', label: 'Superior Centro' },
  { id: 'upper_right', label: 'Ángulo Der' },
  { id: 'middle_left', label: 'Lateral Izq' },
  { id: 'center', label: 'Centro' },
  { id: 'middle_right', label: 'Lateral Der' },
  { id: 'lower_left', label: 'Bajo Izq' },
  { id: 'lower_center', label: 'Bajo Centro' },
  { id: 'lower_right', label: 'Bajo Der' },
];

export const GoalGrid = ({ onSelect, selectedZone, disabled }: any) => {
  return (
    <div className="space-y-4 animate-in fade-in slide-in-from-bottom-4 duration-500 w-full">
      <div className="flex items-center justify-between">
        <div className="space-y-0.5">
          <h3 className="text-base font-bold text-slate-800 tracking-tight">Registro de Impacto</h3>
          <p className="text-xs text-slate-400 font-medium tracking-tight">Marca en el arco dónde pegó el balón</p>
        </div>
        {selectedZone && (
          <div className="flex items-center gap-1.5 text-emerald-500 font-bold text-[9px] uppercase tracking-widest">
            <CheckCircle2 size={12} /> Confirmado
          </div>
        )}
      </div>

      <div className="grid grid-cols-3 gap-1.5 bg-slate-200 p-1.5 rounded-xl border-2 border-slate-800 shadow-xl aspect-[3/2] relative group">
        <div className="absolute inset-0 opacity-[0.03] pointer-events-none" 
             style={{backgroundImage: 'radial-gradient(#000 1px, transparent 0)', backgroundSize: '8px 8px'}} />
        
        {ZONES.map((zone) => (
          <button
            key={zone.id}
            disabled={disabled}
            onClick={() => onSelect(zone.id)}
            className={`
              relative flex flex-col items-center justify-center rounded-lg transition-all duration-300 group/btn
              ${selectedZone === zone.id 
                ? 'bg-brand-500 text-white shadow-md scale-[0.98] ring-2 ring-brand-200 z-10' 
                : 'bg-white hover:bg-brand-50 text-slate-400 hover:text-brand-500'}
              ${disabled ? 'cursor-not-allowed opacity-80' : ''}
            `}
          >
            <Target size={16} className={`mb-1 transition-transform ${selectedZone === zone.id ? 'scale-110' : 'group-hover/btn:scale-125'}`} />
            <span className="text-[7px] font-black uppercase tracking-tighter text-center px-1">
              {zone.label}
            </span>
          </button>
        ))}
      </div>
      
      <button
        disabled={disabled}
        onClick={() => onSelect('out_of_goal')}
        className={`
          w-full py-2 rounded-lg font-bold text-xs uppercase tracking-widest transition-all
          ${selectedZone === 'out_of_goal' 
            ? 'bg-red-500 text-white shadow-md' 
            : 'bg-slate-100 text-slate-400 hover:bg-red-50 hover:text-red-500'}
          ${disabled ? 'cursor-not-allowed opacity-80' : ''}
        `}
      >
        Fuera del Arco (0 pts)
      </button>
    </div>
  );
};
