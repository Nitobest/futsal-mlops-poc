import React from 'react';
import { Gauge, Zap, Activity, CheckCircle2 } from 'lucide-react';
import { Card } from '../atoms/Card';
import { BiomechanicsData } from '../../types/shot';

export const BiomechanicsGrid = ({ biomechanics }: { biomechanics?: BiomechanicsData }) => {
  const formatRadToDeg = (rad: number | undefined) => rad ? (rad * (180 / Math.PI)).toFixed(1) + '°' : 'N/A';
  const formatNum = (num: number | undefined, decimals = 2) => num ? num.toFixed(decimals) : 'N/A';

  const stats = [
    { label: 'Ángulo Rodilla (Imp)', val: formatRadToDeg(biomechanics?.impact_right_knee_angle), icon: <Gauge size={16}/> },
    { label: 'Velocidad Pierna Máx', val: biomechanics?.peak_vel_delta_right_leg_angle ? formatNum(biomechanics.peak_vel_delta_right_leg_angle, 1) + ' rad/s' : 'N/A', icon: <Zap size={16}/> },
    { label: 'Estabilidad (Swing)', val: formatNum(biomechanics?.swing_center_mass_y_norm, 3), icon: <Activity size={16}/> },
    { label: 'Ángulo Torso', val: formatRadToDeg(biomechanics?.rom_torso_angle), icon: <CheckCircle2 size={16}/> }
  ];

  return (
    <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
      {stats.map((s, i) => (
        <Card key={i} className="flex flex-col justify-center items-start gap-3 border border-slate-100 hover:border-brand-200 group !p-4">
          <div className="p-2 bg-slate-50 rounded-lg text-slate-400 group-hover:bg-brand-50 group-hover:text-brand-500 transition-colors">
            {s.icon}
          </div>
          <div>
            <p className="text-[9px] font-bold text-slate-400 uppercase tracking-widest mb-0.5">{s.label}</p>
            <p className="text-lg font-black text-slate-800 tracking-tighter">{s.val}</p>
          </div>
        </Card>
      ))}
    </div>
  );
};
