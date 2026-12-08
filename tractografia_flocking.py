"""Ejecutar tractografía con las imágenes de RUTAS y la configuración de PARAMETROS."""

#%%
import argparse
from pathlib import Path
import numpy as np
from dipy.io.image import load_nifti
from dipy.io.stateful_tractogram import StatefulTractogram, Space, Origin
from dipy.io.streamline import save_tractogram
from interacciones import Gravedad, Promedio
from tractografia import Tractografia

import os
from dotenv import load_dotenv
from args import parse_args


    
load_dotenv()
#%%
# ENTRADAS Y CONFIGURACIÓN
# Aquí se indican las imágenes y los parámetros generales de la ejecución.
# Las opciones de terminal pueden sustituir los valores de PARAMETROS.

PATH_MASK = os.getenv("PATH_MASK")
PATH_PEAKS = os.getenv("PATH_PEAKS")
PATH_SEEDS = os.getenv("PATH_SEEDS")


RUTAS = {
    'mask': PATH_MASK,
    'peaks': PATH_PEAKS,  # Salida de sh2peaks de MRtrix.
    'semillas': PATH_SEEDS,
    # 'mask2': 'datos/destino.nii.gz',  # Opcional.
}

PARAMETROS = {
    'particulas': 128,  # Por vóxel semilla y por sentido.
    'paso': 0.5,
    'inercia': 0.4,
    'intensidad_interaccion': 1e-3,  # Fuerza de gravedad; 0 desactiva la atracción.
    'filtrado': 'legacy',  # None: sin filtrado; 'legacy' o 'paper': agrupar y filtrar.
    'guardar_cada_semillas': 0,  # Guardar y vaciar cada N semillas; 0 guarda todo al final.
    'salida': str(Path(__file__).parent / 'output_maquina/fibras_cc.trk'),

    'semilla_aleatoria': 42,

}

# Ajustes secundarios: distancias en unidades de vóxel y umbral en amplitud FOD.
OTROS_PARAMETROS = {
    'radio_minimo': 1.0,  # para la fuerza constante de interacción a corta distancia
    'radio_maximo': 5.0,  # Alcance de la interacción.
    'max_pasos': 2000,
    'min_puntos': 6,

    'umbral_peaks': 0.1, # o menor

    # NO TOCAR
    # Cercanía de los vóxeles al elegir la dirección del medio, en unidades de vóxel.    
    'escala_distancia': 0.5, # Menor valor: mayor preferencia por los cercanos; mayor valor: pesos más uniformes.
    'exponente_alineacion': 8.0,
    'exponente_colinealidad': 4.0,
    
}



import torch
from model import MaquinaFlocking

device = "cuda" if torch.cuda.is_available() else "cpu"
# PATH_MODEL = "models/model_299_lenData_1878.pt"



#%%

def preparar_peaks(peaks, affine, umbral=0.1):
    """MRtrix (X,Y,Z,3*K), vectores scanner -> PDD, amplitudes y conteos.

    Cada tripleta es (x,y,z); su norma original es la amplitud del pico.
    NaN y vectores cero representan picos ausentes. No se permutan vóxeles.
    """
    # Validar el formato de MRtrix y la transformación espacial antes de preparar las direcciones.
    peaks = np.asarray(peaks, dtype=float)
    if peaks.ndim != 4 or peaks.shape[-1] < 3 or peaks.shape[-1] % 3:
        raise ValueError('peaks debe tener forma (X,Y,Z,3*K), como la salida de sh2peaks')
    
    if not np.isfinite(umbral) or umbral < 0:
        raise ValueError('El umbral de amplitud debe ser finito y no negativo')
    
    if np.any(np.isinf(peaks)):
        raise ValueError('peaks contiene valores infinitos')
    
    affine = np.asarray(affine, dtype=float)
    if affine.shape != (4, 4) or not np.all(np.isfinite(affine)):
        raise ValueError('La afín debe ser una matriz finita de forma (4,4)')
    try:
        inversa = np.linalg.inv(affine[:3, :3])
    except np.linalg.LinAlgError as error:
        raise ValueError('La afín espacial no es invertible') from error

    # Separar los picos y obtener sus amplitudes; los picos ausentes se dejan con peso cero.
    vectores = peaks.reshape(peaks.shape[:3] + (-1, 3))
    vectores = np.where(np.all(np.isfinite(vectores), axis=-1, keepdims=True), vectores, 0)
    amplitudes = np.linalg.norm(vectores, axis=-1)
    amplitudes = np.where(amplitudes > umbral, amplitudes, 0)
    
    # El rastreador avanza en índices de vóxel: A^-1 transforma el vector,
    # sin traslación. Conservar amplitudes ANTES de transformar/normalizar.
    pdd = vectores @ inversa.T
    normas = np.linalg.norm(pdd, axis=-1, keepdims=True)
    pdd = np.divide(pdd, normas, out=np.zeros_like(pdd), where=normas > 0)
    pdd = np.where(amplitudes[..., None] > 0, pdd, 0)
    # Los componentes válidos deben ocupar los primeros n_tensors lugares.
    orden = np.argsort(-amplitudes, axis=-1, kind='stable')
    amplitudes = np.take_along_axis(amplitudes, orden, axis=-1)
    pdd = np.take_along_axis(pdd, orden[..., None], axis=-2)
    n_tensors = np.count_nonzero(amplitudes, axis=-1)
    return pdd, amplitudes, n_tensors


def cargar_imagenes(rutas, umbral_peaks=0.0):
    """Lee NIfTI con DIPY, sin permutar ejes, y comprueba la rejilla."""
    # Cargar los volúmenes y conservar la máscara como referencia espacial para la salida.
    datos, afines = {}, {}
    referencia = None
    for nombre, ruta in rutas.items():
        datos[nombre], afines[nombre], imagen = load_nifti(str(ruta), return_img=True)
        if nombre == 'mask':
            referencia = imagen
        if nombre != 'peaks' and not np.all(np.isfinite(datos[nombre])):
            raise ValueError(f'Valores no finitos en {nombre}')
    if referencia is None:
        raise ValueError('Se necesita la imagen mask como referencia')
    # Comprobar que las imágenes describen la misma rejilla, sin remuestrearlas.
    for nombre, arreglo in datos.items():
        if arreglo.shape[:3] != referencia.shape[:3] or not np.allclose(
                afines[nombre], referencia.affine, atol=1e-5, rtol=0):
            raise ValueError(f'{nombre}: la rejilla no coincide con mask')
    for nombre in ('mask', 'semillas', 'mask2'):
        if nombre in datos and datos[nombre].ndim != 3:
            raise ValueError(f'{nombre} debe ser un volumen 3D')
    # Adaptar los picos de MRtrix a los arreglos que utiliza el rastreador.
    if 'peaks' in datos:
        if any(nombre in rutas for nombre in ('pdd', 'weights', 'n_tensors')):
            raise ValueError('Usar peaks o las entradas antiguas, no ambas a la vez')
        datos['pdd'], datos['weights'], datos['n_tensors'] = preparar_peaks(
            datos.pop('peaks'), afines['peaks'], umbral_peaks)
    return datos, referencia


def guardar(fibras, referencia, archivo):
    """DIPY transforma centros de vóxel a coordenadas físicas al escribir."""
    # Crear el tractograma en coordenadas de vóxel; DIPY aplica la afín al guardarlo.
    archivo = Path(archivo)
    if archivo.suffix not in ('.trk', '.tck', '.dpy'):
        raise ValueError('Usar salida .trk, .tck o .dpy')
    archivo.parent.mkdir(parents=True, exist_ok=True)
    fibras = [np.asarray(p, dtype=np.float32) for p in fibras]
    tractograma = StatefulTractogram(fibras, referencia, Space.VOX, origin=Origin.NIFTI)
    save_tractogram(tractograma, str(archivo), bbox_valid_check=True)


def tractografia_flocking(args):
    """Ejecuta el rastreo de tractografía usando la configuración centralizada en `args`."""
    # 1. Validaciones básicas de argumentos
    if args.guardar_cada_semillas < 0:
        raise ValueError("guardar_cada_semillas debe ser un entero no negativo")
    if not np.isfinite(args.intensidad_interaccion) or args.intensidad_interaccion < 0:
        raise ValueError("La intensidad de interacción debe ser finita y no negativa")
    if args.particulas < 1:
        raise ValueError("El número de partículas debe ser positivo")

    filtrado = None if args.filtrado == "none" else args.filtrado

    # 2. Construir diccionario de rutas a partir de args
    rutas = {
        "mask": args.path_white_mask,
        "peaks": args.path_peaks,
        "semillas": args.path_semillas,
    }
    if args.path_mask2 is not None:
        rutas["mask2"] = args.path_mask2

    datos, referencia = cargar_imagenes(rutas, umbral_peaks=args.umbral_peaks)

    # 3. Configurar interacción colectiva
    if args.promedio:
        interaccion = Promedio(
            intensidad=args.intensidad_interaccion,
            radio=args.radio_maximo
        )
    else:
        interaccion = Gravedad(
            intensidad=args.intensidad_interaccion,
            radio=args.radio_maximo,
            distancia_minima=args.radio_minimo
        )

    # 4. Cargar modelo neuronal solo si --usar_modelo está activo
    model = None
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.usar_modelo:
        # checkpoint = torch.load(args.checkpoint_path, map_location=device)


        model = MaquinaFlocking(
            embed_dim=args.embed_dim,
            n_features=196,
            dim_espacio=3,
            out_dim=724,
            num_heads=args.num_heads,
            hidden_neurons=args.hidden_neurons
        )
        model_full_path = Path(args.path_models) / args.model_name

        model_data = torch.load(model_full_path, map_location=device)
        model.load_state_dict(model_data['model_state_dict'])
        model.to(device)
        model.eval()

    # 5. Instanciar el rastreador
    metodo = Tractografia(
        datos["mask"], datos["n_tensors"], datos["pdd"], datos["weights"],
        interaccion=interaccion,
        particulas=args.particulas,
        paso=args.paso,
        inercia=args.inercia,
        max_pasos=args.max_pasos,
        min_puntos=args.min_puntos,
        semilla_aleatoria=args.semilla_aleatoria,
        mask2=datos.get("mask2"),
        escala_distancia=args.escala_distancia,
        exponente_alineacion=args.exponente_alineacion,
        exponente_colinealidad=args.exponente_colinealidad,
        save_informacion_semillas=args.save_info_semillas,
        save_path_informacion_semillas=args.path_train_data,
        model=model,
        args=args
    )

    # 6. Filtrar semillas válidas
    seleccion = datos["semillas"] > 0.5
    validas = seleccion & (datos["mask"] > 0) & (datos["n_tensors"] > 0)
    omitidas = np.count_nonzero(seleccion & ~validas)
    if omitidas:
        print(f"{omitidas} semillas omitidas: fuera de mask o sin picos válidos")

    semillas = np.argwhere(validas)
    if not len(semillas):
        raise ValueError("No hay semillas seleccionadas")

    if  (0 != args.limit_flocking_seeds) and (args.limit_flocking_seeds < len(semillas)):
        rng = np.random.default_rng(args.semilla_aleatoria)
        indices = rng.choice(len(semillas), size=args.limit_train_data, replace=False)
        semillas = [semillas[i] for i in indices]

    # 7. Función de guardado por bloques o completo
    salida = Path(args.salida)

    def guardar_resultado(raw, filtradas, finalizadas=None):
        sufijo = "" if finalizadas is None else f"_{finalizadas}"
        salida_raw = salida.with_name(salida.stem + "_raw" + sufijo + salida.suffix)
        guardar(raw, referencia, salida_raw)
        print(f"{len(raw)} fibras raw guardadas en {salida_raw}")
        if filtradas is not None:
            salida_filtrada = salida.with_name(salida.stem + "_filtrada" + sufijo + salida.suffix)
            guardar(filtradas, referencia, salida_filtrada)
            print(f"{len(filtradas)} fibras filtradas guardadas en {salida_filtrada}")

    if args.guardar_cada_semillas:
        metodo.ejecutar(
            semillas,
            agrupar=filtrado,
            devolver_raw=args.devolver_raw,
            guardar_cada_semillas=args.guardar_cada_semillas,
            guardar_bloque=guardar_resultado
        )
    else:
        raw, filtradas = metodo.ejecutar(semillas, agrupar=filtrado, devolver_raw=args.devolver_raw)
        guardar_resultado(raw, filtradas)

if __name__ == '__main__':
    args = parse_args()
    tractografia_flocking(args)
