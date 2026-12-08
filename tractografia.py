"""Rastreo bidireccional. Las posiciones y PDD usan ejes de vóxel (x,y,z)."""
from itertools import product
import numpy as np
from interacciones import Gravedad
from postproceso import match_halves, cluster_paths
from pathlib import Path
from dipy.data import get_sphere

import torch

class Tractografia:
    def __init__(self, mask, n_tensors, pdd, weights, interaccion=None,
                 particulas=512, paso=0.38, inercia=0.4, max_pasos=2000,
                 min_puntos=6, semilla_aleatoria=0, mask2=None,
                 escala_distancia=0.5, exponente_alineacion=8.0, exponente_colinealidad=4.0,
                 save_informacion_semillas=False, save_path_informacion_semillas='.', 
                 model=None, args=None):
        # Guardar los datos y parámetros; después validar y normalizar las orientaciones.
        self.mask = np.asarray(mask, dtype=bool)
        self.n_tensors = np.asarray(n_tensors)
        self.pdd = np.asarray(pdd, dtype=float)
        self.weights = np.asarray(weights, dtype=float)
        self.mask2 = None if mask2 is None else np.asarray(mask2, dtype=bool)
        
        self.interaccion = interaccion if interaccion is not None else Gravedad()        
        self.particulas, self.paso, self.inercia = particulas, paso, inercia
        self.max_pasos, self.min_puntos = max_pasos, min_puntos
        self.semilla_aleatoria = semilla_aleatoria
        self.escala_distancia = escala_distancia
        self.exponente_alineacion = exponente_alineacion
        self.exponente_colinealidad = exponente_colinealidad
        self._validar()

        self.save_informacion_semillas = save_informacion_semillas
        self.save_path_informacion_semillas = save_path_informacion_semillas
        self.sphere = get_sphere(name="repulsion724")

        self.model = model
        self.caminar_fn = self._caminar_con_maquina if model is not None else self._caminar
        
        self.args = args
        normas = np.linalg.norm(self.pdd, axis=-1, keepdims=True)
        
        self.pdd = np.divide(self.pdd, normas, out=np.zeros_like(self.pdd), where=normas > 0)

    def _validar(self):
        # Revisar dimensiones, componentes disponibles y valores antes de iniciar el rastreo.
        forma = self.mask.shape
        if len(forma) != 3 or self.n_tensors.shape != forma:
            raise ValueError('mask y n_tensors deben tener la misma forma (X,Y,Z)')
       
        if self.pdd.ndim != 5 or self.pdd.shape[:3] != forma or self.pdd.shape[-1] != 3:
            raise ValueError('pdd debe tener forma (X,Y,Z,K,3)')
       
        if self.weights.shape != self.pdd.shape[:-1]:
            raise ValueError('weights debe tener forma (X,Y,Z,K)')
       
        for arreglo in (self.n_tensors, self.pdd, self.weights):
            if not np.all(np.isfinite(arreglo)):
                raise ValueError('Los datos deben ser numericos')
       
        if np.any(self.n_tensors != np.floor(self.n_tensors)) or np.any(
                (self.n_tensors < 0) | (self.n_tensors > self.pdd.shape[3])):
            raise ValueError('n_tensors debe contener enteros entre 0 y K')
        
        if np.any(self.weights < 0):
            raise ValueError('Los pesos no pueden ser negativos')
        
        if self.mask2 is not None and self.mask2.shape != forma:
            raise ValueError('mask2 debe tener la misma forma que mask')
        
        for valor in (self.particulas, self.max_pasos, self.min_puntos):
            if not isinstance(valor, (int, np.integer)) or valor < 1:
                raise ValueError('particulas, max_pasos y min_puntos deben ser enteros positivos')
        
        if not np.isfinite(self.paso) or self.paso <= 0 or not 0 <= self.inercia <= 1:
            raise ValueError('Se requiere paso > 0 e inercia entre 0 y 1')
        
        ajustes = [self.escala_distancia, self.exponente_alineacion, self.exponente_colinealidad]
        if not np.all(np.isfinite(ajustes)) or self.escala_distancia <= 0 or min(ajustes[1:]) < 0:
            raise ValueError('La escala debe ser positiva y los exponentes no negativos, todos finitos')
        self.n_tensors = self.n_tensors.astype(int)

    def _indice(self, posicion):
        # Empates a medio vóxel: redondeo alejándose de cero, como en el C++.
        return (np.sign(posicion) * np.floor(np.abs(posicion) + 0.5)).astype(int)

    def _dentro(self, indice):
        return bool(np.all(indice >= 0) and np.all(indice < self.mask.shape))

    def _distribucion(self, posicion, direccion, anterior):
        """PDD candidatas, probabilidades, diferencias a vecinos y amplitudes (formas fijas)."""
        # Estructuras fijas de salida: 8 vecinos x 5 picos = 40 candidatos
        candidatas_out = np.zeros((40, 3), dtype=np.float32)
        probs_out = np.zeros(40, dtype=np.float32)
        diferencia_out = np.zeros((8, 3), dtype=np.float32)
        amplitudes_out = np.zeros(40, dtype=np.float32)

        ejes = [sorted({int(np.floor(x)), int(np.ceil(x))}) for x in posicion]
        vecinos = np.array(list(product(*ejes)), dtype=int)

        # Filtrar vecinos dentro del volumen y con tensores válidos
        en_rango = np.all((vecinos >= 0) & (vecinos < self.mask.shape), axis=1)
        vecinos = vecinos[en_rango]
        if len(vecinos) == 0:
            return candidatas_out, probs_out, diferencia_out, amplitudes_out

        indices = tuple(vecinos.T)
        vecinos = vecinos[self.n_tensors[indices] > 0]
        n_val = len(vecinos)
        if n_val == 0:
            return candidatas_out, probs_out, diferencia_out, amplitudes_out

        indices = tuple(vecinos.T)
        candidatas = self.pdd[indices]              # (n_val, 5, 3)
        diferencia = vecinos - posicion             # (n_val, 3) - eq. 8
        distancia = np.linalg.norm(diferencia, axis=1)

        cercania = np.exp(-distancia**2 / self.escala_distancia**2)  # eq. 9
        colinealidad = np.ones(n_val)
        if np.all(distancia > 1e-6):
            colinealidad = (np.abs(diferencia @ direccion) / distancia)**self.exponente_colinealidad

        alineacion = np.abs(candidatas @ anterior)**self.exponente_alineacion
        validas = np.arange(self.pdd.shape[3]) < self.n_tensors[indices][:, None]
        validas &= np.linalg.norm(candidatas, axis=-1) > 0

        # Enmascarar picos inválidos con 0 antes de guardar amplitudes y calcular pesos
        amplitudes_limpias = np.where(validas, self.weights[indices], 0.0)
        pesos = amplitudes_limpias * alineacion * (cercania * colinealidad)[:, None]
        pesos = np.where(validas, pesos, 0.0).ravel()

        total = pesos.sum()
        if total <= 0 or not np.isfinite(total):
            return candidatas_out, probs_out, diferencia_out, amplitudes_out

        n_cands = n_val * 5
        candidatas_out[:n_cands] = candidatas.reshape(-1, 3)
        probs_out[:n_cands] = pesos / total
        diferencia_out[:n_val] = diferencia
        amplitudes_out[:n_cands] = amplitudes_limpias.ravel()

        return candidatas_out, probs_out, diferencia_out, amplitudes_out

    def _get_candidatos(self, posicion, direccion, anterior):
        """PDD candidatas, probabilidades, diferencias a vecinos y amplitudes (formas fijas)."""
        # Estructuras fijas de salida: 8 vecinos x 5 picos = 40 candidatos
        candidatas_out = np.zeros((40, 3), dtype=np.float32)
        diferencia_out = np.zeros((8, 3), dtype=np.float32)
        amplitudes_out = np.zeros(40, dtype=np.float32)

        ejes = [sorted({int(np.floor(x)), int(np.ceil(x))}) for x in posicion]
        vecinos = np.array(list(product(*ejes)), dtype=int)

        # Filtrar vecinos dentro del volumen y con tensores válidos
        en_rango = np.all((vecinos >= 0) & (vecinos < self.mask.shape), axis=1)
        vecinos = vecinos[en_rango]
        if len(vecinos) == 0:
            return candidatas_out, diferencia_out, amplitudes_out

        indices = tuple(vecinos.T)
        vecinos = vecinos[self.n_tensors[indices] > 0]
        n_val = len(vecinos)
        if n_val == 0:
            return candidatas_out, diferencia_out, amplitudes_out

        indices = tuple(vecinos.T)
        candidatas = self.pdd[indices]              # (n_val, 5, 3)
        diferencia = vecinos - posicion             # (n_val, 3) - eq. 8
        distancia = np.linalg.norm(diferencia, axis=1)


        validas = np.arange(self.pdd.shape[3]) < self.n_tensors[indices][:, None]
        validas &= np.linalg.norm(candidatas, axis=-1) > 0

        # Enmascarar picos inválidos con 0 antes de guardar amplitudes y calcular pesos
        amplitudes_limpias = np.where(validas, self.weights[indices], 0.0)

        n_cands = n_val * 5
        candidatas_out[:n_cands] = candidatas.reshape(-1, 3)
        diferencia_out[:n_val] = diferencia
        amplitudes_out[:n_cands] = amplitudes_limpias.ravel()

        return candidatas_out, diferencia_out, amplitudes_out



    def _caminar(self, posiciones, direcciones, rng, idx, sentido='pos'):
        """Propaga un grupo en un sentido, guarda tensores (T, N, 196) y (T, N, 724) y devuelve trayectorias."""
        posiciones, direcciones = posiciones.copy(), direcciones.copy()
        anteriores = direcciones.copy()
        n_particulas = len(posiciones)
        activas = np.ones(n_particulas, dtype=bool)
        aceptadas = np.zeros(n_particulas, dtype=bool)
        caminos = [[p.copy()] for p in posiciones]
        usar_destino = self.mask2 is not None and not np.array_equal(self.mask, self.mask2)

        n_esfera = len(self.sphere.vertices)  # 724 direcciones
        historial_X = []
        historial_y = []

        # Hiperparámetros físicos constantes (5 valores)
        params_fisicos = np.array([
            self.interaccion.distancia_minima,
            self.interaccion.radio,
            self.escala_distancia,
            self.exponente_alineacion,
            self.exponente_colinealidad
        ], dtype=np.float32)

        for i, posicion in enumerate(posiciones):
            indice = self._indice(posicion)
            activas[i] = self._dentro(indice) and self.mask[tuple(indice)]

        for _ in range(self.max_pasos):
            ids = np.flatnonzero(activas)
            if not len(ids):
                break

            # 1. Influencia colectiva calculada solo entre partículas activas
            copia_pos, copia_dir = posiciones[ids].copy(), direcciones[ids].copy()
            copia_pos.setflags(write=False)
            copia_dir.setflags(write=False)
            influencia = np.array(self.interaccion.calcular(copia_pos, copia_dir), dtype=float)
            if influencia.shape != (len(ids), 3) or not np.all(np.isfinite(influencia)):
                raise ValueError('calcular() debe devolver vectores finitos de forma (N,3)')

            mapa_fila = np.full(n_particulas, -1, dtype=int)
            mapa_fila[ids] = np.arange(len(ids))

            X_paso = np.zeros((n_particulas, 196), dtype=np.float32)
            y_paso = np.zeros((n_particulas, n_esfera), dtype=np.float32)

            # 2. Paso de cada partícula manteniendo dimensiones fijas
            for i in range(n_particulas):
                pos_actual = posiciones[i].copy()
                dir_anterior = anteriores[i].copy()
                activa_en_paso = activas[i]

                candidatas = np.zeros((40, 3), dtype=np.float32)
                diferencia_out = np.zeros((8, 3), dtype=np.float32)
                amplitudes_out = np.zeros(40, dtype=np.float32)
                y_esfera = np.zeros(n_esfera, dtype=np.float32)

                if activas[i]:
                    candidatas, probabilidades, diferencia_out, amplitudes_out = self._distribucion(
                        posiciones[i], direcciones[i], anteriores[i]
                    )

                    total_prob = probabilidades.sum()
                    if total_prob <= 0:
                        activas[i], aceptadas[i] = False, not usar_destino
                        activa_en_paso = False
                    else:
                        # Mapear los 40 candidatos a los 724 vértices de la esfera
                        validos_mask = probabilidades > 0
                        cands_validas = candidatas[validos_mask]
                        probs_validas = probabilidades[validos_mask]

                        idx_esfera = np.array([self.sphere.find_closest(v) for v in cands_validas], dtype=int)
                        cand_esfera = self.sphere.vertices[idx_esfera]

                        # Acumular probabilidades en la esfera de 724 direcciones
                        np.add.at(y_esfera, idx_esfera, probs_validas)

                        # Muestreo estocástico
                        eleccion = rng.choice(len(probs_validas), p=probs_validas)
                        medio = cand_esfera[eleccion].copy()
                        if direcciones[i] @ medio < 0:
                            medio *= -1

                        nueva = self.inercia * direcciones[i] + (1 - self.inercia) * medio
                        norma = np.linalg.norm(nueva)
                        if norma <= 1e-12:
                            activas[i] = False
                        else:
                            anteriores[i] = nueva / norma
                            nueva = anteriores[i] + influencia[mapa_fila[i]]
                            norma = np.linalg.norm(nueva)
                            if norma <= 1e-12:
                                activas[i] = False
                            else:
                                direcciones[i] = nueva / norma
                                posiciones[i] += self.paso * direcciones[i]

                                indice = self._indice(posiciones[i])
                                dentro = self._dentro(indice)
                                if not dentro or not self.mask[tuple(indice)]:
                                    activas[i] = False
                                    aceptadas[i] = (dentro and self.mask2[tuple(indice)]) if usar_destino else True
                                else:
                                    caminos[i].append(posiciones[i].copy())

                if not activas[i]:
                    direcciones[i] = 0.0

                # Si la partícula quedó inactiva en este paso, forzamos salida en ceros
                if not activa_en_paso:
                    y_esfera.fill(0.0)

                # Empaquetar exactamente 196 características en orden limpio
                fv = np.zeros(196, dtype=np.float32)
                fv[0:3]     = pos_actual                  # (3,) Posición actual
                fv[3:6]     = dir_anterior                # (3,) Dirección anterior
                fv[6:30]    = diferencia_out.ravel()      # (24,) Vectores a 8 vecinos
                fv[30:150]  = candidatas.ravel()          # (120,) 40 picos PDD (x,y,z)
                fv[150:190] = amplitudes_out              # (40,) 40 amplitudes
                fv[190:195] = params_fisicos              # (5,) r_min, r_max, escala_dist, exp_alin, exp_col
                fv[195]     = float(activa_en_paso)       # (1,) Indicador activo (1.0 o 0.0)

                X_paso[i] = fv
                y_paso[i] = y_esfera

            historial_X.append(X_paso)
            historial_y.append(y_paso)

        if self.save_informacion_semillas and len(historial_X) > 0:
            np.savez(
                f"{self.save_path_informacion_semillas}/semilla_{idx}_{sentido}_dataset.npz",
                X=np.array(historial_X, dtype=np.float32),  # Forma: (N_pasos, 128, 196)
                y=np.array(historial_y, dtype=np.float32)   # Forma: (N_pasos, 128, 724)
            )

        longitudes = np.array([len(c) for c in caminos])
        aceptadas = aceptadas & (longitudes >= self.min_puntos)
        return caminos, aceptadas


    def _caminar_con_maquina(self, posiciones, direcciones, rng, idx, sentido='pos', estocastico=True):
        """Propaga un grupo en un sentido manteniendo el estado y la física en GPU con precisión float64."""
        device = next(self.model.parameters()).device
        n_particulas = len(posiciones)
        usar_destino = self.mask2 is not None and not np.array_equal(self.mask, self.mask2)

        # Tensores de estado en GPU en float64 para reproducir exactamente los bordes de vóxel de CPU
        pos_t = torch.as_tensor(posiciones, dtype=torch.float64, device=device).clone()
        dir_t = torch.as_tensor(direcciones, dtype=torch.float64, device=device).clone()
        ant_t = dir_t.clone()
        activas_t = torch.ones(n_particulas, dtype=torch.bool, device=device)
        aceptadas_t = torch.zeros(n_particulas, dtype=torch.bool, device=device)

        # Recursos estáticos en GPU para evitar transferencias en cada paso
        vertices_t = torch.as_tensor(self.sphere.vertices, dtype=torch.float64, device=device)
        mask_t = torch.as_tensor(self.mask > 0, dtype=torch.bool, device=device)
        mask2_t = torch.as_tensor(self.mask2 > 0, dtype=torch.bool, device=device) if usar_destino else None
        shape_t = torch.tensor(self.mask.shape, dtype=torch.long, device=device)

        # Generador aleatorio en GPU para muestreo estocástico reproducible
        gen_gpu = torch.Generator(device=device)
        gen_gpu.manual_seed(int(rng.integers(0, 2**31 - 1)))

        caminos = [[p.copy()] for p in posiciones]

        params_fisicos = np.array([
            self.interaccion.distancia_minima,
            self.interaccion.radio,
            self.escala_distancia,
            self.exponente_alineacion,
            self.exponente_colinealidad
        ], dtype=np.float32)

        # Validación inicial de semillas en GPU (equivalente exacto a _indice y _dentro)
        indices_ini = (torch.sign(pos_t) * torch.floor(torch.abs(pos_t) + 0.5)).long()
        dentro_ini = (indices_ini >= 0).all(dim=1) & (indices_ini < shape_t).all(dim=1)
        idx_seguros = torch.clamp(indices_ini, torch.zeros_like(shape_t), shape_t - 1)
        activas_t = dentro_ini & mask_t[idx_seguros[:, 0], idx_seguros[:, 1], idx_seguros[:, 2]]

        for _ in range(self.max_pasos):
            if not activas_t.any():
                break

            # 1. Influencia colectiva calculada 100% en GPU
            influencia_t = self.interaccion.calcular_paralelo(
                posiciones=pos_t,
                direcciones=dir_t,
                activas=activas_t,
                device=device
            ).to(torch.float64)  # Tensor (N, 3) en device

            # 2. Construcción de características (lectura de vecinos/picos)
            pos_cpu = pos_t.cpu().numpy()
            dir_cpu = dir_t.cpu().numpy()
            ant_cpu = ant_t.cpu().numpy()
            activas_cpu = activas_t.cpu().numpy()

            X_paso = np.zeros((n_particulas, 196), dtype=np.float32)
            sin_picos = np.zeros(n_particulas, dtype=bool)

            for i in np.flatnonzero(activas_cpu):
                candidatas, diferencia_out, amplitudes_out = self._get_candidatos(
                    pos_cpu[i], dir_cpu[i], ant_cpu[i]
                )
                if np.all(amplitudes_out <= 0):
                    sin_picos[i] = True
                    continue

                X_paso[i, 0:3]     = pos_cpu[i]
                X_paso[i, 3:6]     = ant_cpu[i]
                X_paso[i, 6:30]    = diferencia_out.ravel()
                X_paso[i, 30:150]  = candidatas.ravel()
                X_paso[i, 150:190] = amplitudes_out
                X_paso[i, 190:195] = params_fisicos
                X_paso[i, 195]     = 1.0

            if sin_picos.any():
                sin_picos_t = torch.from_numpy(sin_picos).to(device)
                activas_t[sin_picos_t] = False
                dir_t[sin_picos_t] = 0.0
                if not usar_destino:
                    aceptadas_t[sin_picos_t] = True

            if not activas_t.any():
                break

            # 3. Inferencia neuronal (float32) y actualización cinemática (float64) en GPU
            with torch.no_grad():
                x_tensor = torch.from_numpy(X_paso).unsqueeze(0).to(device)
                logits = self.model(x_tensor).squeeze(0)  # (N, 724)
                probs = torch.softmax(logits, dim=-1)
                probs = torch.clamp(probs, min=0.0)
                suma = probs.sum(dim=-1, keepdim=True)

                validas_prob = activas_t & (suma.squeeze(-1) > 0) & torch.isfinite(suma.squeeze(-1))
                invalidas_prob = activas_t & ~validas_prob
                if invalidas_prob.any():
                    activas_t[invalidas_prob] = False
                    dir_t[invalidas_prob] = 0.0
                    if not usar_destino:
                        aceptadas_t[invalidas_prob] = True

                if not activas_t.any():
                    break

                probs_norm = probs / torch.clamp(suma, min=1e-12)
                if estocastico:
                    idx_vertices = torch.multinomial(probs_norm, num_samples=1, generator=gen_gpu).squeeze(-1)
                else:
                    idx_vertices = torch.argmax(probs_norm, dim=-1)

                # Dirección elegida y alineación de hemisferio en paralelo
                medio = vertices_t[idx_vertices]  # (N, 3)
                dot = (dir_t * medio).sum(dim=-1, keepdim=True)
                medio = torch.where(dot < 0, -medio, medio)

                # Mezcla con inercia
                nueva = self.inercia * dir_t + (1.0 - self.inercia) * medio
                norma = torch.linalg.norm(nueva, dim=-1, keepdim=True)
                ok1 = activas_t & (norma.squeeze(-1) > 1e-12)
                fallo1 = activas_t & ~ok1
                if fallo1.any():
                    activas_t[fallo1] = False
                    dir_t[fallo1] = 0.0

                ant_t = torch.where(ok1.unsqueeze(-1), nueva / torch.clamp(norma, min=1e-12), ant_t)

                # Suma de influencia colectiva en GPU
                nueva_total = ant_t + influencia_t
                norma2 = torch.linalg.norm(nueva_total, dim=-1, keepdim=True)
                ok2 = ok1 & (norma2.squeeze(-1) > 1e-12)
                fallo2 = ok1 & ~ok2
                if fallo2.any():
                    activas_t[fallo2] = False
                    dir_t[fallo2] = 0.0

                if not ok2.any():
                    break

                dir_t = torch.where(ok2.unsqueeze(-1), nueva_total / torch.clamp(norma2, min=1e-12), dir_t)
                pos_t = torch.where(ok2.unsqueeze(-1), pos_t + self.paso * dir_t, pos_t)

                # Comprobación de límites y máscara en GPU (redondeo alejándose de cero)
                indices_vox = (torch.sign(pos_t) * torch.floor(torch.abs(pos_t) + 0.5)).long()
                dentro = (indices_vox >= 0).all(dim=1) & (indices_vox < shape_t).all(dim=1)
                idx_clamped = torch.clamp(indices_vox, torch.zeros_like(shape_t), shape_t - 1)
                en_mask = dentro & mask_t[idx_clamped[:, 0], idx_clamped[:, 1], idx_clamped[:, 2]]

                salieron = ok2 & ~en_mask
                if salieron.any():
                    activas_t[salieron] = False
                    dir_t[salieron] = 0.0
                    if usar_destino:
                        en_dest = dentro & mask2_t[idx_clamped[:, 0], idx_clamped[:, 1], idx_clamped[:, 2]]
                        aceptadas_t[salieron] = en_dest[salieron]
                    else:
                        aceptadas_t[salieron] = True

            # Guardar puntos nuevos de las partículas que siguen activas
            siguen_activas_cpu = activas_t.cpu().numpy()
            pos_nuevas_cpu = pos_t.cpu().numpy()
            for i in np.flatnonzero(siguen_activas_cpu):
                caminos[i].append(pos_nuevas_cpu[i].copy())

        aceptadas = aceptadas_t.cpu().numpy()
        longitudes = np.array([len(c) for c in caminos])
        aceptadas = aceptadas & (longitudes >= self.min_puntos)
        return caminos, aceptadas


    def ejecutar(self, semillas, agrupar=None, devolver_raw=False,
                 guardar_cada_semillas=0, guardar_bloque=None):
        """Devuelve fibras; con devolver_raw=True devuelve (raw, filtradas).

        Ambos resultados proceden de la misma caminata. Sin agrupamiento,
        filtradas es None y raw conserva los criterios de aceptación del rastreo.
        Por bloques, guardar_bloque(raw, filtradas, finalizadas) escribe antes de
        vaciar las listas; al terminar se devuelven listas vacías, sin reunirlas de nuevo.
        """
        
        # Validar los puntos de inicio y preparar el generador aleatorio reproducible.
        semillas = np.asarray(semillas)
        
        if semillas.ndim != 2 or semillas.shape[1] != 3 or not np.all(np.isfinite(semillas)):
            raise ValueError('semillas debe tener forma (N,3) con índices enteros')
        
        if np.any(semillas != np.floor(semillas)):
            raise ValueError('Las semillas deben ser centros de vóxel enteros')
        
        if agrupar not in (None, 'legacy', 'paper'):
            raise ValueError('agrupar debe ser None, legacy o paper')
        if not isinstance(guardar_cada_semillas, (int, np.integer)) or guardar_cada_semillas < 0:
            raise ValueError('guardar_cada_semillas debe ser un entero no negativo')
        if guardar_cada_semillas and not callable(guardar_bloque):
            raise ValueError('Se necesita guardar_bloque para escribir los bloques')
        rng = np.random.default_rng(self.semilla_aleatoria)
        
        fibras = []
        raw = []
        
        print("Utilizando:", self.caminar_fn)

        for finalizadas, semilla in enumerate(semillas.astype(int), start=1):
            if not self._dentro(semilla) or not self.mask[tuple(semilla)]:
                raise ValueError(f'Semilla fuera de la máscara: {semilla}')
            
            indice = tuple(semilla)
            cantidad = self.n_tensors[indice]
            if cantidad == 0:
                raise ValueError(f'Semilla sin orientaciones: {semilla}')
            
            # Inicializar el grupo dentro del vóxel usando la orientación de mayor peso.
            principal = np.argmax(self.weights[indice][:cantidad])
            direccion = self.pdd[indice][principal]
            if np.linalg.norm(direccion) == 0 or self.weights[indice][principal] == 0:
                raise ValueError(f'PDD principal inválida: {semilla}')
            posiciones = semilla + rng.uniform(-0.5, 0.5, (self.particulas, 3))
            posiciones[0] = semilla
            direcciones = np.tile(direccion, (self.particulas, 1))
            # Rastrear independientemente hacia ambos sentidos desde las mismas posiciones iniciales
            

            negativas, negativas_activas = self.caminar_fn(posiciones, -direcciones, rng, finalizadas, sentido='neg')
            positivas, positivas_activas = self.caminar_fn(posiciones, direcciones, rng, finalizadas)
            # Conservar la caminata antes de interpolar, reconstruir o rechazar grupos.
            if devolver_raw or guardar_cada_semillas:
                raw.extend(match_halves(positivas, negativas))
            # Filtrar cada sentido por separado, si se pidió, y después unir las semitrayectorias.
            if agrupar is not None:
                grupos = [cluster_paths(p, mode=agrupar, random_seed=self.semilla_aleatoria)
                          for p in (positivas, negativas)]
                positivas, negativas = [[p for p, conservar in zip(g.paths, g.keep) if conservar]
                                         for g in grupos]
            fibras.extend(match_halves(positivas, negativas))
            # Liberar referencias de la semilla; conservar sólo las fibras de este bloque.
            del positivas, negativas
            if agrupar is not None:
                del grupos
            if (guardar_cada_semillas and finalizadas % guardar_cada_semillas == 0) and  self.args.guardar_semilla:
                guardar_bloque(raw, fibras if agrupar is not None else None, finalizadas)
                raw.clear()
                fibras.clear()
        # Guardar también el último bloque incompleto, sin duplicar un bloque ya escrito.
        if (guardar_cada_semillas and len(semillas) % guardar_cada_semillas) and  self.args.guardar_semilla:
            guardar_bloque(raw, fibras if agrupar is not None else None, len(semillas))
            raw.clear()
            fibras.clear()
        if devolver_raw:
            return raw, fibras if agrupar is not None else None
        return fibras
