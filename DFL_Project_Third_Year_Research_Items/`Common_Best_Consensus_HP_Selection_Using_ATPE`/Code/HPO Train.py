# -*- coding: utf-8 -*-
"""
Created on Tue Oct 31 00:25:38 2023

@author: Anam Nawaz Khan
"""
# train_module.py

import os
import csv
import logging
import torch
from torch.utils.data import DataLoader
from multiprocessing import Process, Queue, Lock, Barrier

# Constants
RESULTS_DIR = "results"
GLOBAL_ROUNDS = 5   # Number of DFL rounds

# Locks for different operations
weights_lock = Lock()
file_write_lock = Lock()
print_lock = Lock()

def synchronized_log(message):
    with print_lock:
        logging.info(message)

def save_to_csv(filepath, data, header=None):
    ensure_directory_exists(os.path.dirname(filepath))
    with file_write_lock:
        with open(filepath, 'a+', newline='') as file:
            writer = csv.writer(file)
            if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
                if header:
                    writer.writerow(header)
            writer.writerow(data)

def ensure_directory_exists(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def extract_weights_from_model(model):
    with weights_lock:
        return [p.data.clone() for p in model.parameters()]

def set_weights_to_model(model, weights_list):
    with weights_lock:
        for p, new_p in zip(model.parameters(), weights_list):
            p.data.copy_(new_p)

def aggregate_weights_from_shared_dict(clients, shared_weights_dict):
    num_clients = len(clients)
    with weights_lock:
        aggregated_weights = [torch.zeros_like(param) for param in clients[0].model.parameters()]
        for client_name, weights in shared_weights_dict.items():
            for i, weight in enumerate(weights):
                aggregated_weights[i] += weight / num_clients
    return aggregated_weights

logging.basicConfig(level=logging.INFO)



def mp_train(client, shared_weights_dict, client_name, clients, client_results_dir, global_round_barrier):
    total_rounds = GLOBAL_ROUNDS

    for global_round in range(total_rounds):
        synchronized_log(f"{client_name} - Starting Global Round {global_round + 1}")

        for local_epoch in range(client.num_epochs):
            total_loss, correct = 0, 0
            synchronized_log(f"{client_name} - Starting Local Epoch {local_epoch + 1} of Global Round {global_round + 1}")

            for batch_idx, (data, target) in enumerate(client.train_loader):
                client.optimizer.zero_grad()
                output = client.model(data)
                loss = client.criterion(output, target)
                loss.backward()
                client.optimizer.step()
                total_loss += loss.item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()

            avg_loss = total_loss / len(client.train_loader)
            accuracy = (correct / len(client.train_loader.dataset)) * 100.0 
            synchronized_log(f"{client_name} - Completed Local Epoch {local_epoch + 1} of Global Round {global_round + 1} with average loss: {avg_loss:.3f} and accuracy: {accuracy:.2f}%")
            
            # Save client accuracy and loss
            filepath = os.path.join(client_results_dir, f"{client_name}_accuracy_loss.csv")
            epoch_identifier = (global_round * client.num_epochs) + local_epoch + 1
            save_to_csv(filepath, [epoch_identifier, accuracy, avg_loss], ['Epoch', 'Accuracy', 'Loss'])

        synchronized_log(f"{client_name} - Starting weights aggregation for Global Round {global_round + 1}")

        shared_weights_dict[client_name] = extract_weights_from_model(client.model)
        aggregated_weights = aggregate_weights_from_shared_dict(clients, shared_weights_dict)
        set_weights_to_model(client.model, aggregated_weights)

        synchronized_log(f"{client_name} - Completed weights aggregation for Global Round {global_round + 1}")
        
        global_accuracy_value = client.validate()
        synchronized_log(f"{client_name} - Global Round {global_round + 1} - Global Accuracy: {global_accuracy_value:.2f}%")

        # Save client global accuracy
        filepath = os.path.join(client_results_dir, f"{client_name}_global_accuracy.csv")
        save_to_csv(filepath, [global_round + 1, global_accuracy_value], ['Global Round', f'Global Accuracy - {client_name}'])

        synchronized_log(f"{client_name} - Waiting for all clients to finish Global Round {global_round + 1}")

        synchronized_log(f"{client_name} - Trying to pass the barrier for Global Round {global_round + 1}")
        try:
            global_round_barrier.wait()
            synchronized_log(f"{client_name} - Successfully passed the barrier for Global Round {global_round + 1}")
        except TimeoutError as te:
            synchronized_log(f"Timeout error for {client_name} during global round {global_round + 1}: {te}")
