import glob
import os
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from model import MaquinaFlocking
from tqdm import tqdm

class FlockingDataSet(Dataset):
    def __init__(self, args):
        npz_paths = sorted(glob.glob(os.path.join(args.path_train_data, "*_dataset.npz")))

        if args.limit_train_data is not None and args.limit_train_data < len(npz_paths):
            rng = np.random.default_rng(args.semilla_aleatoria)
            indices = rng.choice(len(npz_paths), size = args.limit_train_data, replace=False)
            npz_paths = [npz_paths[i] for i in indices]

        lista_X, lista_y = [], []
        for path in npz_paths:
            data = np.load(path)
            lista_X.append(data["X"])
            lista_y.append(data["y"])

        self.fv = torch.from_numpy(np.concatenate(lista_X, axis=0)).float()
        self.directions = torch.from_numpy(np.concatenate(lista_y, axis=0)).float()

    def __len__(self):
        return self.fv.shape[0]

    def __getitem__(self, idx):
        return self.fv[idx], self.directions[idx]


class FlockingTrainer():
    def __init__(self, args, model, train_set, val_set, loss_fn, optimizer, rank=0):
        self.args = args
        self.model = model
        self.conjunto_entrenamiento = train_set
        self.conjunto_validacion = val_set
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.rank = rank

    def ejecutar_epoca(self, entrenamiento=True):
        
        if entrenamiento:
            self.model.train()
            datos = self.conjunto_entrenamiento
        else:
            self.model.eval()
            datos = self.conjunto_validacion

        

        epoch_loss = 0.0
        n_batches = 0

        loop = tqdm(datos, total=len(datos), leave=False)

        for X, y in loop:
            X = X.to(self.rank)
            y = y.to(self.rank)

            self.optimizer.zero_grad()
            pred = self.model(X)

            activas = X[..., 195] > 0.5
            pred_activas = pred[activas]
            y_activas = y[activas]

            if pred_activas.numel() == 0:
                continue
            
            loss = self.loss_fn(pred_activas, y_activas)
            
            if entrenamiento:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

            loop.set_postfix(loss=loss.item())

        avg_loss = epoch_loss / max(n_batches, 1)

        return avg_loss

    def entrenar(self):
        self.model.to(self.rank)

        epoca_de_inicio = 0
        perdida_entrenamiento_global = []
        perdida_validacion_global = []
        if self.args.checkpoint_path is not None:
            checkpoint = torch.load(self.args.checkpoint_path, map_location=self.rank)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            epoca_de_inicio = checkpoint['epoch'] + 1
            perdida_entrenamiento_global = checkpoint['loss']
            perdida_validacion_global = checkpoint['v_loss']

        for epoca in range(epoca_de_inicio, self.args.epochs):
            perdida_entrenamiento = self.ejecutar_epoca(entrenamiento=True)
            perdida_entrenamiento_global.append(perdida_entrenamiento)

            with torch.no_grad():
                perdida_validacion = self.ejecutar_epoca(entrenamiento=False)
            perdida_validacion_global.append(perdida_validacion)


            if self.rank==0:
                if (epoca)%10 == 0:
                    print(f"Epoca {epoca + 1}/{self.args.epochs}.")
                    print(f"     Perdida epoca:     {perdida_entrenamiento:.4f}")
                    print(f"     Perdida validcion: {perdida_validacion:.4f}")

                if self.args.save_every is not None and (epoca+1)%self.args.save_every == 0:
                    checkpoint = {
                        'epoch': epoca,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'loss': perdida_entrenamiento_global,
                        'v_loss': perdida_validacion_global
                    }

                    
                    np.savez(os.path.join(self.args.path_models, f"checkpoint_loss_{epoca}.npz"), train_loss = perdida_entrenamiento_global, val_loss = perdida_validacion_global)
                    torch.save(checkpoint, os.path.join(self.args.path_models, f"checkpoint_{epoca}_epocas_{self.args.hidden_neurons}_cabezas_{self.args.num_heads}_embedDim_{self.args.embed_dim}.pt"))

        
