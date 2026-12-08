"""Reglas de interacción. Cada calcular() devuelve un vector por partícula."""
import numpy as np
import torch

# ATRACCIÓN GRAVITACIONAL
# Suma atracciones entre vecinas, con límite de alcance y saturación a corta distancia.
class Gravedad:
    def __init__(self, intensidad=1e-4, radio=10, distancia_minima=1):
        
        if not np.all(np.isfinite([intensidad, radio, distancia_minima])):
            raise ValueError('Los parámetros deben ser finitos')
        if intensidad < 0 or not 0 < distancia_minima < radio:
            raise ValueError('Se requiere intensidad >= 0 y 0 < distancia_minima < radio')
        
        self.intensidad = intensidad
        self.radio = radio
        self.distancia_minima = distancia_minima

    def calcular(self, posiciones, direcciones):
        
        influencia = np.zeros(np.shape(posiciones), dtype=float)
        for i, posicion in enumerate(posiciones):
            diferencia = posiciones - posicion
            distancia = np.linalg.norm(diferencia, axis=1)
            vecinas = (distancia > 1e-8) & (distancia < self.radio)
            r = distancia[vecinas]
            denominador = r * np.maximum(r, self.distancia_minima)**2
            influencia[i] = self.intensidad * np.sum(
                diferencia[vecinas] / denominador[:, None], axis=0)
        return influencia

    def calcular_paralelo(self, posiciones, direcciones=None, activas=None, device=None):

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        post_t = torch.tensor(posiciones, dtype=torch.float32, device=device)
        act_t = torch.tensor(activas > 0.5, dtype=torch.bool, device=device)


        sin_batch = post_t.ndim == 2
        if sin_batch:
            post_t = post_t.unsqueeze(0)
            if act_t is not None:
                act_t = act_t.unsqueeze(0)

        diferencia = post_t.unsqueeze(1) - post_t.unsqueeze(2)
        distancia = torch.linalg.norm(diferencia, dim=-1)

        vecinas = (distancia > 1e-8) & (distancia < self.radio)
        if act_t is not None:
            vecinas = vecinas & act_t.unsqueeze(2) & act_t.unsqueeze(1)

        r_segura = torch.clamp(distancia, min=1e-8)
        r_efectiva = torch.clamp(r_segura, min=self.distancia_minima)
        denominador = (r_segura * (r_efectiva ** 2)).unsqueeze(-1)

        contribuciones = torch.where(
            vecinas.unsqueeze(-1),
            diferencia / denominador,
            torch.zeros_like(diferencia)
        )

        influencia = self.intensidad * contribuciones.sum(dim=2)

        if act_t is not None:
            influencia = influencia * act_t.unsqueeze(-1).to(influencia.dtype)

        return influencia.squeeze(0) if sin_batch else influencia


# COHESIÓN POR POSICIONES
# Orienta la influencia hacia el centro promedio de las vecinas, excluyendo la propia partícula.
class Promedio:
    """Acerca cada partícula al promedio de posiciones de sus vecinas."""
    def __init__(self, intensidad=0.01, radio=10):
        if not np.all(np.isfinite([intensidad, radio])) or intensidad < 0 or radio <= 0:
            raise ValueError('Se requiere intensidad >= 0 y radio > 0, ambos finitos')
        self.intensidad = intensidad
        self.radio = radio

    def calcular(self, posiciones, direcciones):
        influencia = np.zeros(np.shape(posiciones), dtype=float)
        for i, posicion in enumerate(posiciones):
            vecinas = np.linalg.norm(posiciones - posicion, axis=1) < self.radio
            vecinas[i] = False
            if np.any(vecinas):
                centro = posiciones[vecinas].mean(axis=0)
                influencia[i] = self.intensidad * (centro - posicion)
        return influencia


# ALINEACIÓN POR DIRECCIONES
# Reutiliza los parámetros de Promedio, pero calcula el cambio hacia la orientación media.
class PromedioDirecciones(Promedio):
    """Orienta cada partícula hacia la dirección promedio de sus vecinas."""
    def __init__(self, intensidad=0.1, radio=10):
        super().__init__(intensidad, radio)

    def calcular(self, posiciones, direcciones):
        influencia = np.zeros(np.shape(posiciones), dtype=float)
        for i, posicion in enumerate(posiciones):
            vecinas = np.linalg.norm(posiciones - posicion, axis=1) < self.radio
            vecinas[i] = False
            if np.any(vecinas):
                promedio = direcciones[vecinas].mean(axis=0)
                influencia[i] = self.intensidad * (promedio - direcciones[i])
        return influencia


# CONTROL SIN INFLUENCIA COLECTIVA
# El movimiento depende únicamente del medio y la inercia del rastreador.
class SinInteraccion:
    def calcular(self, posiciones, direcciones):
        return np.zeros_like(posiciones)
