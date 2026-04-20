import React from 'react';
import { Upload, FileVideo, X } from 'lucide-react';
import { Button } from '../atoms/Button';

export const Dropzone = ({ onFileSelect, file, onClear, onAnalyze, onSimulate, disabled }: any) => {
  return (
    <div className="space-y-4">
      <div className={`relative group transition-all duration-500 ${disabled ? 'opacity-50 grayscale' : ''}`}>
        <label className={`
          flex flex-col items-center justify-center w-full h-56 
          border-2 border-dashed rounded-2xl bg-white
          transition-all duration-300 cursor-pointer overflow-hidden
          ${file ? 'border-brand-500 bg-brand-50/30' : 'border-slate-200 hover:border-brand-400 hover:bg-slate-50/50'}
        `}>
          <div className="flex flex-col items-center justify-center p-6 text-center">
            <div className={`
              p-4 rounded-2xl mb-4 transition-all duration-500
              ${file ? 'bg-brand-500 text-white scale-110 shadow-lg shadow-brand-500/20' : 'bg-slate-50 text-slate-400 group-hover:bg-brand-50 group-hover:text-brand-500'}
            `}>
              {file ? <FileVideo size={32} /> : <Upload size={32} />}
            </div>
            
            <div className="space-y-1">
              <h3 className="text-base font-bold text-slate-800">
                {file ? file.name : "Subir video de ejecución"}
              </h3>
              <p className="text-slate-400 text-xs max-w-[200px] mx-auto leading-relaxed">
                {file 
                  ? `Tamaño: ${(file.size / (1024 * 1024)).toFixed(2)} MB`
                  : "Arrastra y suelta tu archivo MP4 aquí o haz clic para explorar"
                }
              </p>
            </div>
          </div>
          {!file && <input type="file" className="hidden" onChange={(e) => onFileSelect(e.target.files?.[0])} accept="video/*" />}
        </label>

        {file && !disabled && (
          <button 
            onClick={(e) => { e.preventDefault(); onClear(); }}
            className="absolute top-4 right-4 p-1.5 bg-white/80 backdrop-blur rounded-full text-slate-400 hover:text-red-500 hover:bg-white transition-all shadow-sm"
          >
            <X size={16} />
          </button>
        )}
      </div>

      {file && !disabled && (
        <Button onClick={onAnalyze} className="w-full h-12 uppercase tracking-wide">
          Iniciar Análisis Biomecánico
        </Button>
      )}

      {/* Simulator Interface */}
      {!file && !disabled && (
        <div className="pt-6 border-t border-slate-100 flex flex-col gap-3">
            <h4 className="text-[10px] uppercase text-slate-400 font-bold tracking-widest text-center">Inyectar Casos Clínicos Simulados</h4>
            <div className="grid grid-cols-2 md:grid-cols-3 gap-2">
                <Button className="text-xs bg-slate-100 text-slate-600 hover:bg-slate-200" onClick={() => onSimulate('perfect_technique')}>✨ Técnica Perfecta</Button>
                <Button className="text-xs bg-red-50 text-red-600 hover:bg-red-100" onClick={() => onSimulate('over_flexion')}>Rodilla Flectada</Button>
                <Button className="text-xs bg-orange-50 text-orange-600 hover:bg-orange-100" onClick={() => onSimulate('poor_balance')}>Inestabilidad</Button>
                <Button className="text-xs bg-yellow-50 text-yellow-600 hover:bg-yellow-100" onClick={() => onSimulate('low_power')}>Sin Fuerza</Button>
                <Button className="text-xs bg-amber-50 text-amber-600 hover:bg-amber-100" onClick={() => onSimulate('torso_rotation')}>Giro Excesivo</Button>
            </div>
        </div>
      )}
    </div>
  );
};
