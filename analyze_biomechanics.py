#!/usr/bin/env python3
"""
Script para ejecutar análisis biomecánico completo
"""
import sys
import logging
import argparse
from pathlib import Path

# Add src to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.classification.biomechanical_analysis import BiomechanicalAnalysis

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s'  # Solo mensaje, sin timestamp para análisis
)

def main():
    """Main function for biomechanical analysis"""
    parser = argparse.ArgumentParser(description="Análisis biomecánico de tiros de futsal")
    parser.add_argument("--export", help="Exportar resultados a archivo", action="store_true")
    parser.add_argument("--output", help="Archivo de salida", default="biomechanical_report.txt")
    
    args = parser.parse_args()
    
    print("🔬 ANÁLISIS BIOMECÁNICO DE TIROS DE FUTSAL")
    print("=" * 80)
    
    # Setup file logging if export requested
    if args.export:
        file_handler = logging.FileHandler(args.output)
        file_handler.setLevel(logging.INFO)
        file_formatter = logging.Formatter('%(message)s')
        file_handler.setFormatter(file_formatter)
        logging.getLogger().addHandler(file_handler)
        print(f"📄 Exportando resultados a: {args.output}")
    
    analyzer = BiomechanicalAnalysis()
    zone_stats = analyzer.analyze_optimal_biomechanics()
    
    if zone_stats:
        print(f"\n✅ Análisis completado exitosamente!")
        print(f"📊 {len(zone_stats)} zonas analizadas")
        
        total_samples = sum(stats['count'] for stats in zone_stats.values())
        print(f"🎯 {total_samples} muestras biomecánicas procesadas")
        
        if args.export:
            print(f"📁 Reporte guardado en: {args.output}")
    else:
        print("❌ Error en el análisis.")
        return 1
    
    return 0

if __name__ == "__main__":
    sys.exit(main())