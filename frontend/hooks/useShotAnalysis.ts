import { useState, useEffect, useCallback } from 'react';
import axios from 'axios';

const API_BASE = "http://localhost:8000/api/v1";

export type AnalysisStatus = 'idle' | 'uploading' | 'processing' | 'finalizing' | 'completed' | 'error';

export function useShotAnalysis() {
  const [status, setStatus] = useState<AnalysisStatus>('idle');
  const [shotId, setShotId] = useState<string | null>(null);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [progressMessage, setProgressMessage] = useState<string>('');

  const analyze = async (file: File) => {
    setStatus('uploading');
    setProgressMessage('Transfiriendo archivo al laboratorio...');
    setError(null);
    
    const formData = new FormData();
    formData.append("file", file);

    try {
      const resp = await axios.post(`${API_BASE}/shots/upload`, formData);
      setShotId(resp.data.id);
      setStatus('processing');
      setProgressMessage('Iniciando procesamiento de visión por computador...');
    } catch (err: any) {
      console.error(err);
      setStatus('error');
      setError('Error al subir el archivo. Verifique el formato.');
    }
  };

  const reset = () => {
    setStatus('idle');
    setShotId(null);
    setResult(null);
    setError(null);
    setProgressMessage('');
  };

  useEffect(() => {
    let interval: any;
    if (status === 'processing' && shotId) {
      interval = setInterval(async () => {
        try {
          const resp = await axios.get(`${API_BASE}/shots/${shotId}`);
          
          if (resp.data.status === 'analyzed') {
            setProgressMessage('Calculando métricas biomecánicas...');
          } else if (resp.data.status === 'recommendation_ready') {
            setStatus('finalizing');
            setProgressMessage('Finalizando reporte de rendimiento...');

            // Just trigger the recommendation generation if it wasn't done
            await axios.post(`${API_BASE}/recommendation/generate/${shotId}`);

            const finalResp = await axios.get(`${API_BASE}/shots/${shotId}`);
            setResult(finalResp.data);
            setStatus('completed');
            setProgressMessage('Análisis finalizado con éxito.');
            clearInterval(interval);
          } else if (resp.data.status === 'failed') {
            setStatus('error');
            setError('El procesamiento del video falló en el servidor.');
            clearInterval(interval);
          }
        } catch (err) {
          console.error('Polling error:', err);
        }
      }, 3000);
    }
    return () => clearInterval(interval);
  }, [status, shotId]);

  const setZone = async (zone: string) => {
    if (!shotId) return;
    try {
      await axios.patch(`${API_BASE}/shots/${shotId}/zone?zone=${zone}`);
      // Refresh local results if we already have them
      if (status === 'completed') {
        const resp = await axios.get(`${API_BASE}/shots/${shotId}`);
        setResult(resp.data);
      }
    } catch (err) {
      console.error("Error setting zone:", err);
    }
  };

  return { analyze, setZone, status, result, error, progressMessage, reset };
}
