import argparse
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Flocking Tractography & Training")

    # --- Rutas de datos e imágenes (requeridas o pasadas por parámetro) ---
    parser.add_argument("--path_train_data", type=str, default="./cache",
                        help="Directorio donde se guardan/leen los datasets .npz")
    parser.add_argument("--path_models", type=str, default="./",
                        help="Directorio para guardar o cargar modelos entrenados")
    parser.add_argument("--model_name", type=str, default="model_100.pt",
                        help="Nombre del archivo de pesos del modelo")
    parser.add_argument("--path_semillas", type=str, default=None,
                        help="Volumen NIfTI de semillas")
    parser.add_argument("--path_white_mask", type=str, default=None,
                        help="Máscara de materia blanca")
    parser.add_argument("--path_mask2", type=str, default=None,
                        help="Máscara de destino opcional")
    parser.add_argument("--path_peaks", type=str, default=None,
                        help="Archivo de picos (salida de sh2peaks)")
    parser.add_argument("--salida", type=str,
                        default=str(Path(__file__).parent / "output_maquina/fibras_cc.trk"),
                        help="Archivo de salida (.trk, .tck o .dpy)")
    parser.add_argument("--checkpoint_path", type=str, default=None)



    # --- Modos de ejecución ---
    parser.add_argument("--usar_modelo", action="store_true",
                        help="Usar MaquinaFlocking en lugar del muestreo estocástico")
    parser.add_argument("--save_info_semillas", action="store_true",
                        help="Guardar tensores (X, y) en .npz durante el rastreo")
    parser.add_argument("--gen_info_semillas", action="store_true",
                        help="Guardar tensores (X, y) en .npz durante el rastreo")
    # --- Parámetros de tractografía ---
    parser.add_argument("--promedio", action="store_true",
                        help="Usar interacción Promedio en vez de Gravedad")
    parser.add_argument("--particulas", type=int, default=128,
                        help="Número de partículas por vóxel semilla y por sentido")
    parser.add_argument("--paso", type=float, default=0.5,
                        help="Tamaño de paso en unidades de vóxel")
    parser.add_argument("--inercia", type=float, default=0.4,
                        help="Factor de inercia (entre 0 y 1)")
    parser.add_argument("--intensidad_interaccion", type=float, default=1e-3,
                        help="Intensidad de la fuerza de interacción")
    parser.add_argument("--filtrado", choices=("none", "legacy", "paper"), default="legacy",
                        help="Método de agrupamiento y filtrado")
    parser.add_argument("--guardar_cada_semillas", type=int, default=2,
                        help="Guardar por bloques de N semillas (0 guarda todo al final)")
    parser.add_argument("--semilla_aleatoria", type=int, default=42,
                        help="Semilla para reproducibilidad")
    parser.add_argument("--guardar_semilla", action="store_true")
    parser.add_argument("--devolver_raw", action="store_true")
    parser.add_argument("--limit_flocking_seeds", type=int, default=0)
    # --- Ajustes físicos y de picos ---
    parser.add_argument("--radio_minimo", type=float, default=1.0)
    parser.add_argument("--radio_maximo", type=float, default=5.0)
    parser.add_argument("--max_pasos", type=int, default=2000)
    parser.add_argument("--min_puntos", type=int, default=6)
    parser.add_argument("--umbral_peaks", type=float, default=0.1)
    parser.add_argument("--escala_distancia", type=float, default=0.5)
    parser.add_argument("--exponente_alineacion", type=float, default=8.0)
    parser.add_argument("--exponente_colinealidad", type=float, default=4.0)

    # --- Hiperparámetros del modelo ---
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--hidden_neurons", type=int, default=128)

    # --- Parámetros de entrenamiento ---
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--limit_train_data", type=int, default=10, help="Limitar la cantidad de semillas que carga el modelo durante el entrenamiento")
    parser.add_argument("--save_every", type=int, default=50, help="Guardar cada n epocas los checkpoints durante el entrenamiento")



    return parser.parse_args(argv)