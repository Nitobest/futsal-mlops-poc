import React from 'react';
import { Upload, FileVideo, X } from 'lucide-react';
import { Button } from '../ui/base';

export const Dropzone = ({ onFileSelect, file, onClear, onAnalyze, disabled }: any) => {
  return (
    <div className="space-y-6">
      <div className={`relative group transition-all duration-500 ${disabled ? 'opacity-50 grayscale' : ''}`}>
        <label className={`
          flex flex-col items-center justify-center w-full h-80 
          border-2 border-dashed rounded-[2.5rem] bg-white
          transition-all duration-300 cursor-pointer overflow-hidden
          ${file ? 'border-brand-500 bg-brand-50/30' : 'border-slate-200 hover:border-brand-400 hover:bg-slate-50/50'}
        `}>
          <div className="flex flex-col items-center justify-center p-8 text-center">
            <div className={`
              p-6 rounded-3xl mb-6 transition-all duration-500
              ${file ? 'bg-brand-500 text-white scale-110 shadow-xl shadow-brand-500/20' : 'bg-slate-50 text-slate-400 group-hover:bg-brand-50 group-hover:text-brand-500'}
            `}>
              {file ? <FileVideo size={40} /> : <Upload size={40} />}
            </div>
            
            <div className="space-y-2">
              <h3 className="text-xl font-bold text-slate-800">
                {file ? file.name : "Subir video de ejecución"}
              </h3>
              <p className="text-slate-400 text-sm max-w-[240px] mx-auto leading-relaxed">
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
            onClick={onClear}
            className="absolute top-6 right-6 p-2 bg-white/80 backdrop-blur rounded-full text-slate-400 hover:text-red-500 hover:bg-white transition-all shadow-sm"
          >
            <X size={20} />
          </button>
        )}
      </div>

      {file && !disabled && (
        <Button onClick={onAnalyze} className="w-full h-16 text-lg tracking-tight">
          Iniciar Análisis Biomecánico
        </Button>
      )}
    </div>
  );
};
