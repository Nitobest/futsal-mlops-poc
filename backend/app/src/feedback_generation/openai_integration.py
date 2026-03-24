"""
Módulo para integración con OpenAI (preparación)
Este módulo estará listo para integrar el modelo de lenguaje
sin necesidad de base de datos vectorial inicialmente
"""
import os
import json
from openai import OpenAI
from dotenv import load_dotenv
from typing import Dict, List, Optional

load_dotenv()

class FeedbackGenerator:
    """
    Genera feedback personalizado usando OpenAI GPT
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Inicializa el generador de feedback
        
        Args:
            api_key: API key de OpenAI (si no se proporciona, se lee de variable de entorno)
        """
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        
        if self.api_key:
            self.client = OpenAI(api_key=self.api_key)
        else:
            self.client = None
    
    def generate_personalized_feedback(
        self, 
        pose_analysis: Dict,
        shot_result: Dict,
        player_context: Optional[Dict] = None
    ) -> Dict:
        """
        Genera feedback personalizado basado en el análisis de pose y resultado del tiro
        
        Args:
            pose_analysis: Análisis de pose del video
            shot_result: Resultado del tiro (cuadrante, si fue gol)
            player_context: Contexto adicional del jugador (historial, nivel, etc.)
            
        Returns:
            Dict con el feedback generado
        """
        if not self.client:
            return self._generate_mock_feedback(pose_analysis, shot_result)
        
        # Preparar el prompt para OpenAI
        prompt = self._build_prompt(pose_analysis, shot_result, player_context)
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-5-mini",
                messages=[
                    {
                        "role": "system",
                        "content": self._get_system_prompt()
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=1,
                max_tokens=800
            )
            
            feedback_text = response.choices[0].message.content
            
            
            return {
                'success': True,
                'feedback': feedback_text,
                'enhanced': True
            }
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'fallback': self._generate_mock_feedback(pose_analysis, shot_result)
            }
    
    def _get_system_prompt(self) -> str:
        """
        Retorna el prompt del sistema para OpenAI
        """
        return """Eres un entrenador experto de futsal especializado en análisis biomecánico y técnico.
Tu objetivo es analizar la técnica de tiro de jugadores y proporcionar feedback constructivo y personalizado.

Debes:
1. Analizar las métricas biomecánicas proporcionadas
2. Relacionar la técnica con el resultado del tiro
3. Proporcionar recomendaciones específicas y accionables
4. Ser motivador pero honesto
5. Usar terminología técnica pero explicada de forma clara
6. Priorizar los aspectos más importantes a mejorar

Tu respuesta debe ser estructurada, clara y enfocada en la mejora continua del jugador."""
    
    def _build_prompt(
        self,
        pose_analysis: Dict,
        shot_result: Dict,
        player_context: Optional[Dict] = None
    ) -> str:
        """
        Construye el prompt para OpenAI basado en los datos del análisis
        """
        prompt_parts = []
        
        # Información básica del tiro
        prompt_parts.append("ANÁLISIS DE TIRO DE FUTSAL\n")
        prompt_parts.append(f"Duración del video: {pose_analysis.get('duration', 0):.2f}s\n")
        
        # Resultado del tiro
        if shot_result:
            if shot_result.get('is_goal'):
                prompt_parts.append(f"Resultado: GOL en cuadrante {shot_result.get('quadrant')}\n")
            else:
                prompt_parts.append("Resultado: Tiro fallado\n")
        
        # Métricas biomecánicas
        if pose_analysis.get('poses'):
            last_pose = pose_analysis['poses'][-1]
            biomechanics = last_pose.get('biomechanics', {})
            
            prompt_parts.append("\nMÉTRICAS BIOMECÁNICAS:\n")
            
            if 'knee_angle_right' in biomechanics:
                prompt_parts.append(f"- Ángulo de rodilla: {biomechanics['knee_angle_right']:.1f}°\n")
            
            if 'torso_angle' in biomechanics:
                prompt_parts.append(f"- Inclinación del torso: {biomechanics['torso_angle']:.1f}°\n")
            
            if 'hip_balance' in biomechanics:
                prompt_parts.append(f"- Balance de caderas: {biomechanics['hip_balance']:.1f}px\n")
        
        # Contexto del jugador (si está disponible)
        if player_context:
            prompt_parts.append("\nCONTEXTO DEL JUGADOR:\n")
            if 'level' in player_context:
                prompt_parts.append(f"- Nivel: {player_context['level']}\n")
            if 'position' in player_context:
                prompt_parts.append(f"- Posición: {player_context['position']}\n")
        
        prompt_parts.append("\nProporciona un análisis detallado y recomendaciones específicas para mejorar.")
        
        return "".join(prompt_parts)
    
    def _generate_mock_feedback(self, pose_analysis: Dict, shot_result: Dict) -> Dict:
        """
        Genera feedback simulado cuando OpenAI no está disponible
        """
        return {
            'success': True,
            'feedback': """
## Análisis Técnico

Tu tiro muestra algunos aspectos positivos, pero hay áreas clave de mejora:

### Puntos Fuertes:
- Se detectó una postura relativamente estable
- El movimiento fue capturado correctamente

### Áreas de Mejora:
1. **Ángulo de rodilla**: Trabaja en la extensión de la pierna durante el contacto
2. **Balance**: Mantén un mejor equilibrio en el pie de apoyo
3. **Postura del torso**: Evita inclinarte demasiado hacia adelante o atrás

### Recomendaciones Específicas:
- Practica el movimiento en cámara lenta para sentir la técnica correcta
- Fortalece los músculos estabilizadores de cadera y core
- Trabaja en la flexibilidad de los flexores de cadera
- Realiza ejercicios de balance en un pie

*Nota: Este es un análisis básico. La integración con IA avanzada proporcionará feedback más personalizado.*
""",
            'enhanced': False,
            'mock': True
        }


class RAGAssistant:
    """
    Asistente RAG (Retrieval-Augmented Generation) para consultas sobre técnica de futsal
    (Preparado para integración futura con base de datos vectorial)
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        self.client = None
        self.knowledge_base = self._load_knowledge_base()
    
    def _load_knowledge_base(self) -> Dict:
        """
        Carga una base de conocimientos básica sobre técnica de futsal
        En el futuro, esto se reemplazará con una base de datos vectorial
        """
        return {
            'shooting_technique': {
                'knee_angle': {
                    'optimal_range': (130, 150),
                    'tips': [
                        'La rodilla debe estar ligeramente flexionada en el momento del impacto',
                        'Una rodilla muy rígida reduce la potencia',
                        'Una rodilla muy flexionada compromete la precisión'
                    ]
                },
                'torso_position': {
                    'optimal_range': (0, 15),
                    'tips': [
                        'Mantén el torso ligeramente sobre el balón',
                        'Evita inclinarte demasiado hacia atrás (pérdida de control)',
                        'Evita inclinarte demasiado hacia adelante (pérdida de potencia)'
                    ]
                },
                'support_foot': {
                    'tips': [
                        'El pie de apoyo debe estar junto al balón',
                        'Apunta con el pie de apoyo hacia el objetivo',
                        'Mantén la rodilla del pie de apoyo ligeramente flexionada'
                    ]
                }
            },
            'common_mistakes': [
                'No seguir el movimiento después del contacto',
                'Mirar el balón en lugar del objetivo',
                'Pie de apoyo mal posicionado',
                'Falta de rotación de caderas',
                'Tensión excesiva en los músculos'
            ]
        }
    
    def query(self, question: str, context: Optional[Dict] = None) -> Dict:
        """
        Responde a una pregunta usando el conocimiento disponible
        
        Args:
            question: Pregunta del usuario
            context: Contexto adicional (análisis actual, etc.)
            
        Returns:
            Dict con la respuesta
        """
        # TODO: Implementar búsqueda en base de datos vectorial
        # Por ahora, retorna información básica
        
        return {
            'answer': 'Sistema de consultas RAG en desarrollo. Próximamente podrás hacer preguntas específicas sobre técnica de futsal.',
            'sources': [],
            'confidence': 0.0
        }


# Funciones de utilidad para la API
def get_feedback_generator() -> FeedbackGenerator:
    """Retorna una instancia del generador de feedback"""
    return FeedbackGenerator()


def get_rag_assistant() -> RAGAssistant:
    """Retorna una instancia del asistente RAG"""
    return RAGAssistant()
