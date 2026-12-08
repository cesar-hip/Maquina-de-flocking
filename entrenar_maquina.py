from args import parse_args
import os


from tractografia_flocking import tractografia_flocking
from model import MaquinaFlocking
from trainer import FlockingTrainer, FlockingDataSet

import torch
import torch.nn as nn
import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.distributed import init_process_group, destroy_process_group
from torch.utils.data import DataLoader, random_split
import numpy as np
from time import time


def generar_informacion_semillas(args):
    print("Inicio tractografia")
    inicio = time()
    tractografia_flocking(args)
    fin = time()
    print(f"Tiempo de flocking: {fin-inicio}")


def entrenar_maquina(args, rank=0):

    model = MaquinaFlocking(
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        hidden_neurons=args.hidden_neurons
        )
    model.to(rank)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)


    dataset = FlockingDataSet(args=args)
    train_size = int(0.8*len(dataset))
    val_size = len(dataset) - train_size

    train_subset, val_subset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_subset, 
                              batch_size=args.batch_size, 
                              shuffle=True
                              )

    val_loader = DataLoader(val_subset,
                            batch_size=args.batch_size,
                            shuffle=False)

    entrenador = FlockingTrainer(args=args, model=model, train_set=train_loader, val_set=val_loader, loss_fn=loss_fn, optimizer=optimizer)    
    entrenador.entrenar()


if __name__ == '__main__':
    args = parse_args()
    
    if args.gen_info_semillas:
        generar_informacion_semillas(args)
        
    device = 0
    world_size = torch.cuda.device_count()

    inico = time()
    entrenar_maquina(args)
    fin = time()

    print(f"Timepo de entrenamiento: {fin-inico}")




    
