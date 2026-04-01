import React from 'react';
import { cn } from '../../lib/utils';

export const Card = ({ children, className }: { children: React.ReactNode, className?: string }) => (
  <div className={cn("glass rounded-xl p-4 transition-all duration-300", className)}>
    {children}
  </div>
);
