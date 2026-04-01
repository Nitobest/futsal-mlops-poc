import React from 'react';
import { cn } from '../../lib/utils';

export const Button = ({ children, onClick, disabled, className, variant = 'primary' }: any) => {
  const base = "px-4 py-2 rounded-lg text-sm font-bold transition-all flex items-center justify-center gap-2 active:scale-95 disabled:opacity-50 disabled:active:scale-100";
  const variants: any = {
    primary: "bg-slate-900 text-white hover:bg-brand-600 shadow-sm",
    secondary: "bg-white text-slate-900 border border-slate-200 hover:bg-slate-50",
    outline: "bg-transparent border border-brand-600 text-brand-600 hover:bg-brand-50"
  };
  return (
    <button onClick={onClick} disabled={disabled} className={cn(base, variants[variant], className)}>
      {children}
    </button>
  );
};
