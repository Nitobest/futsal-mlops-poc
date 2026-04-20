import { useState, useEffect } from 'react';
import axios from 'axios';
import { ShotDetail, ShotStatus } from '../types/shot';

const API_BASE = "http://localhost:8000/api/v1";

export type AnalysisStatus = 'idle' | 'uploading' | 'processing' | 'analyzed' | 'finalizing' | 'completed' | 'failed';

export function useShotAnalysis() {
  const [status, setStatus] = useState<AnalysisStatus>('idle');
  const [shotId, setShotId] = useState<string | null>(null);
  const [result, setResult] = useState<ShotDetail | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [progressMessage, setProgressMessage] = useState<string>('');

  const analyze = async (file: File) => {
    setStatus('uploading');
    setProgressMessage('Transfiriendo archivo de video a laboratorio UAO...');
    setError(null);
    
    const formData = new FormData();
    formData.append("file", file);

    try {
      const resp = await axios.post(`${API_BASE}/shots/upload`, formData);
      setShotId(resp.data.id);
      setStatus('processing');
      setProgressMessage('Iniciando inferencia mediante YOLOv11-Pose...');
    } catch (err: any) {
      console.error(err);
      setStatus('failed');
      setError('Error al subir el archivo. Verifique el formato.');
    }
  };

  const simulate = async (profileId: string) => {
    setStatus('uploading');
    setProgressMessage('Inyectando vector biomecánico simulado...');
    setError(null);
    try {
      const resp = await axios.post(`${API_BASE}/shots/simulate?profile_id=${profileId}`);
      setShotId(resp.data.id);
      setStatus('processing');
      setProgressMessage('Revisando reglas e inyectando al LLM (Modo Simulación)...');
    } catch (err: any) {
      console.error(err);
      setStatus('failed');
      setError('Error al inyectar el simulador.');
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
    let interval: ReturnType<typeof setInterval>;
    
    if (status === 'processing' || status === 'analyzed') {
      interval = setInterval(async () => {
        try {
          const resp = await axios.get(`${API_BASE}/shots/${shotId}`);
          const shotData: ShotDetail = resp.data;
          
          if (shotData.status === 'analyzed') {
            setStatus('analyzed');
            setProgressMessage('Extrayendo descriptores biomecánicos y evaluando motor de reglas...');
          } else if (shotData.status === 'recommendation_ready') {
            setStatus('finalizing');
            setProgressMessage('Generando feedback RAG personalizado y evaluando fidelidad...');

            setResult(shotData);
            setStatus('completed');
            setProgressMessage('Análisis finalizado con éxito.');
            clearInterval(interval);
          } else if (shotData.status === 'failed') {
            setStatus('failed');
            setError('El análisis del video falló en los servidores.');
            clearInterval(interval);
          }
        } catch (err) {
          console.error('Polling error:', err);
          clearInterval(interval);
        }
      }, 2500);
    }
    
    return () => {
      if (interval) clearInterval(interval);
    };
  }, [status, shotId]);

  const setZone = async (zone: string) => {
    if (!shotId) return;
    try {
      // Ponemos el frontend en estado 'analyzed' temporalmente para reactivar el polling
      setStatus('analyzed');
      setProgressMessage('Recalculando efectividad y solicitando al LLM una nueva recomendación...');
      await axios.patch(`${API_BASE}/shots/${shotId}/zone?zone=${zone}`);
      // El servidor responderá con status 'analyzed' y procesará el RAG en background.
      // El useEffect de polling (que corre cada 2.5s) lo atrapará y continuará la secuencia normal.
    } catch (err) {
      console.error("Error setting zone:", err);
      setStatus('completed'); // Si falla volvemos al estado completado previo
    }
  };

  return { analyze, simulate, setZone, status, result, error, progressMessage, reset };
}
