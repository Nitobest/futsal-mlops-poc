import React, { useState } from 'react';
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
    <div className="space-y-6 animate-in fade-in slide-in-from-bottom-4 duration-500">
      <div className="flex items-center justify-between">
        <div className="space-y-1">
          <h3 className="text-xl font-bold text-slate-800 tracking-tight">Registro de Impacto</h3>
          <p className="text-sm text-slate-400 font-medium">Marca en el arco dónde pegó el balón</p>
        </div>
        {selectedZone && (
          <div className="flex items-center gap-2 text-emerald-500 font-bold text-xs uppercase tracking-widest">
            <CheckCircle2 size={14} /> Confirmado
          </div>
        )}
      </div>

      <div className="grid grid-cols-3 gap-2 bg-slate-200 p-2 rounded-2xl border-4 border-slate-800 shadow-2xl aspect-[3/2] relative group">
        {/* Net pattern overlay */}
        <div className="absolute inset-0 opacity-[0.03] pointer-events-none" 
             style={{backgroundImage: 'radial-gradient(#000 1px, transparent 0)', backgroundSize: '10px 10px'}} />
        
        {ZONES.map((zone) => (
          <button
            key={zone.id}
            disabled={disabled}
            onClick={() => onSelect(zone.id)}
            className={`
              relative flex flex-col items-center justify-center rounded-lg transition-all duration-300 group/btn
              ${selectedZone === zone.id 
                ? 'bg-brand-500 text-white shadow-lg scale-[0.98] ring-4 ring-brand-200 z-10' 
                : 'bg-white hover:bg-brand-50 text-slate-300 hover:text-brand-500'}
              ${disabled ? 'cursor-not-allowed opacity-80' : ''}
            `}
          >
            <Target size={20} className={`mb-1 transition-transform ${selectedZone === zone.id ? 'scale-110' : 'group-hover/btn:scale-125'}`} />
            <span className="text-[8px] font-black uppercase tracking-tighter text-center px-1">
              {zone.label}
            </span>
          </button>
        ))}
      </div>
      
      <button
        onClick={() => onSelect('out_of_goal')}
        className={`
          w-full py-3 rounded-xl font-bold text-sm uppercase tracking-widest transition-all
          ${selectedZone === 'out_of_goal' 
            ? 'bg-red-500 text-white shadow-lg' 
            : 'bg-slate-100 text-slate-400 hover:bg-red-50 hover:text-red-500'}
        `}
      >
        Fuera del Arco (0 pts)
      </button>
    </div>
  );
};
