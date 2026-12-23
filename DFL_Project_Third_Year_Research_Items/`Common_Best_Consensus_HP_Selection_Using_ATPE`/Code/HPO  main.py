# -*- coding: utf-8 -*-
"""
Created on Tue Oct 31 00:25:28 2023

@author: Anam Nawaz Khan
"""


# -*- coding: utf-8 -*-
"""
Created on Tue Oct 17 21:51:37 2023

@author: Anam Nawaz Khan
"""
import os
import csv
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from hyperopt import fmin, hp, tpe, Trials
from sklearn.model_selection import KFold
from collections import defaultdict
from multiprocessing import Process, Manager
import numpy as np
import queue  # Added import for queue
from train_module import mp_train 
from hyperopt import STATUS_OK
from multiprocessing import Process, Manager
import logging
from scipy.stats import mode
import numpy as np
import pandas as pd
from multiprocessing import Process, Queue
from multiprocessing import Lock
from multiprocessing import Process, Queue, Lock, Manager
import multiprocessing 
from train_module import mp_train 
from multiprocessing import Manager
from multiprocessing import Event
from multiprocessing import Barrier
import logging
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_squared_error
import os
import torch
import torch.nn as nn


write_lock = Lock()

print_lock = Lock()


# Constants
RESULTS_DIR = "results"
HP_FILE = os.path.join(RESULTS_DIR, "aggregated_hyperparameters.csv")
FRACTION = 0.10
num_samples_per_client = 500  # Adjust based on your dataset size


# Log progress
logging.info("Decentralized Federated Learning started.")

if os.path.exists("best_hp_loss.csv"):
    os.remove("best_hp_loss.csv")

best_hp_results = [] 
# Load dataset
def load_data():
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
    return datasets.MNIST('.', train=True, download=True, transform=transform)
def model_signature(model):
    """Returns a list representing the signature of the model."""
    return [p.shape for p in model.parameters()]

# Model Definition

class SimpleCNN(nn.Module):
    def __init__(self, activation='relu'):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),
            get_activation_function(activation),
            nn.Conv2d(32, 64, kernel_size=3),
            get_activation_function(activation),
            nn.MaxPool2d(2),
            nn.Dropout(0.25)
        )
        self.classifier = nn.Sequential(
            nn.Linear(9216, 128),
            get_activation_function(activation),
            nn.Dropout(0.5),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x




    
def save_training_history(client, results_dir):
    # Create a directory for the client's training history
    client_dir = os.path.join(results_dir, client.name)
    os.makedirs(client_dir, exist_ok=True)

    # Save loss history to CSV
    loss_filepath = os.path.join(client_dir, 'loss_history.csv')
    with open(loss_filepath, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Epoch', 'Loss'])
        for epoch, loss in enumerate(client.loss_history):
            writer.writerow([epoch + 1, loss])

    # Save accuracy history to CSV
    accuracy_filepath = os.path.join(client_dir, 'accuracy_history.csv')
    with open(accuracy_filepath, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Epoch', 'Accuracy'])
        for epoch, accuracy in enumerate(client.accuracy_history):
            writer.writerow([epoch + 1, accuracy])

    print(f"Client {client.name} - Training history saved to {client_dir}")
    
class Client:
    def __init__(self, name, train_loader, val_loader, model, criterion, optimizer, activation_function, optimizer_type, num_epochs, batch_size):
        self.name = name
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.activation_function = activation_function
        self.optimizer_type = optimizer_type
        self.num_epochs = num_epochs
        self.batch_size = batch_size 
        self.loss_history = []
        self.accuracy_history = []
        self.best_loss = None 
        # Use a managed queue instead of a regular queue
        manager = Manager()
        self.queue = manager.Queue()
    
    def receive_hyperparameters(self):
        while not self.queue.empty():
            data = self.queue.get()
            print(f"Received data from {data['client_name']} - Learning Rate: {data['lr']} - Loss: {data['loss']}")
    
    def share_hyperparameters(self, client_lr, client_activation, client_optimizer, client_batch_size, client_num_epochs, best_loss, neighbors=None):
        data = {
            'client_name': self.name,
            'lr': client_lr,
            'activation': client_activation,
            'optimizer': client_optimizer,
            'batch_size': client_batch_size,
            'num_epochs': client_num_epochs,
            'loss': best_loss
        }

        # Store best_loss as an instance variable
        self.best_loss = best_loss

        # Instead of adding to a shared queue, add to the queues of all neighboring clients
        if neighbors:
            for neighbor in neighbors:
                neighbor.queue.put(data)

        self.model.train()
        total_loss = 0
        correct = 0
        for epoch in range(self.num_epochs):
            total_loss = 0
            correct = 0
            for batch_idx, (data, target) in enumerate(self.train_loader):
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
           
            avg_loss = total_loss / len(self.train_loader)
            accuracy = 100.0 * correct / len(self.train_loader.dataset)
            # Inside the share_hyperparameters method, after training is complete:
            save_training_history(self, RESULTS_DIR)  # Pass the client object and results directory
            self.loss_history.append(avg_loss)
            self.accuracy_history.append(accuracy)
                  
    def validate(self):
        self.model.eval()
        correct = 0
        total_samples = 0
        with torch.no_grad():
            for data, target in self.val_loader:
                output = self.model(data)
                pred = output.argmax(dim=1, keepdim=True)
                correct_batch = pred.eq(target.view_as(pred)).sum().item()
                correct += correct_batch
                total_samples += data.size(0)
        accuracy = 100.0 * correct / total_samples
        print(f"Client {self.name} - Validation Accuracy: {accuracy:.2f}% (Total Correct: {correct} out of {total_samples})")
        print(f"----- {self.name} -----")
        print(f"Validation Accuracy: {accuracy:.2f}%")
        print(f"Correct Samples: {correct}/{total_samples}\n")
        return accuracy

    
    def send_weights(self):
        return [param.data.clone() for param in self.model.parameters()]
    
    def receive_and_aggregate_weights(self):
        # Collect weights from neighboring clients
        neighbor_weights = [neighbor.send_weights() for neighbor in self.neighbors]
        
        # Add the client's own weights to the list of neighbor weights
        neighbor_weights.append([param.data.clone() for param in self.model.parameters()])
        
        num_neighbors = len(neighbor_weights)
        
        aggregated_weights = [torch.zeros_like(param) for param in self.model.parameters()]

        # Aggregate weights from neighbors and itself
        for weights in neighbor_weights:
            for w, aggregated_w in zip(weights, aggregated_weights):
                aggregated_w += w
        
        # Compute the average
        for aggregated_w in aggregated_weights:
            aggregated_w /= num_neighbors  # Now, num_neighbors also includes the client itself

        # Update the client's model with the aggregated weights
        for param, aggregated_w in zip(self.model.parameters(), aggregated_weights):
            param.data = aggregated_w

def get_activation_function(name):
    activations = {
        'sigmoid': nn.Sigmoid(),
        'softplus': nn.Softplus(),
        'softsign': nn.Softsign(),
        'tanh': nn.Tanh(),
        'leakyrelu': nn.LeakyReLU(),
        'relu': nn.ReLU()
    }
    return activations.get(name, nn.ReLU())  # Default to ReLU if unknown activation

def get_optimizer(model, optimizer_name, lr):
    optimizers = {
        "sgd": optim.SGD(model.parameters(), lr=lr),
        "adam": optim.Adam(model.parameters(), lr=lr),
        "rmsprop": optim.RMSprop(model.parameters(), lr=lr),
        "adadelta": optim.Adadelta(model.parameters(), lr=lr),
        "adagrad": optim.Adagrad(model.parameters(), lr=lr),
        "adamax": optim.Adamax(model.parameters(), lr=lr),
    }
    if not isinstance(optimizer_name, str):
        print(f"[WARNING] Invalid optimizer name type: {type(optimizer_name)}. Defaulting to Adam.")
        return optim.Adam(model.parameters(), lr=lr)

    optimizer = optimizers.get(optimizer_name.lower())

    if optimizer is None:
        print(f"[WARNING] Unrecognized optimizer: {optimizer_name}. Defaulting to Adam.")
        return optim.Adam(model.parameters(), lr=lr)
    return optimizer

def write_to_csv2(filename, data):
    # Define the headers for the CSV file
    headers = ["activation", "optimizer", "learning_rate", "batch_size", "epochs", "loss"]
    
    # Check if file exists
    file_exists = os.path.isfile(filename)
    
    with open(filename, 'a', newline='') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=headers)
        
        # If the file is new, write the headers
        if not file_exists:
            writer.writeheader()
        
        writer.writerow(data)

def hpo_objective(params, client_data):
    kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
    losses = []

    params['batch_size'] = int(params['batch_size'])
    dataloader = torch.utils.data.DataLoader(client_data, batch_size=params['batch_size'], shuffle=True)
    
    for train_idx, val_idx in kf.split(dataloader.dataset):
        # Initialize model and optimizer for each fold
        model = SimpleCNN(activation=params['activation'])
        criterion = nn.CrossEntropyLoss()
        
        optimizer = get_optimizer(model, params['optimizer'], params['learning_rate'])

        train_subset = torch.utils.data.Subset(dataloader.dataset, train_idx)
        val_subset = torch.utils.data.Subset(dataloader.dataset, val_idx)

        train_loader = torch.utils.data.DataLoader(train_subset, batch_size=params['batch_size'], shuffle=True)
        val_loader = torch.utils.data.DataLoader(val_subset, batch_size=params['batch_size'], shuffle=False)

        # Training mode for multiple epochs
        for epoch in range(params['epochs']):
            model.train()
            for data, target in train_loader:
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

        # Evaluation mode
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for data, target in val_loader:
                output = model(data)
                loss = criterion(output, target)
                val_loss += loss.item()

        losses.append(val_loss / len(val_loader))

    return {'loss': sum(losses) / len(losses), 'status': STATUS_OK}

def get_dataloader(dataset, batch_size, shuffle=True):
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
## Function to perform hyperparameter optimization and client creation
def hpo_and_client_creation(i, indices, mnist_train, base_model, criterion, clients):
    client_indices = indices[i * num_samples_per_client: (i + 1) * num_samples_per_client]
    train_size_client = int(0.7 * num_samples_per_client)
    train_indices = client_indices[:train_size_client]
    val_indices = client_indices[train_size_client:]

    train_subset = torch.utils.data.Subset(mnist_train, train_indices)
    val_subset = torch.utils.data.Subset(mnist_train, val_indices)

    client_name = f"Client-{i + 1}"
    best_lr, best_loss, best_activation, best_optimizer, best_batch_size, best_num_epochs = perform_hpo_for_client(train_subset, client_name)

    client_model = SimpleCNN(activation=best_activation)  # Use a separate variable name

    print(f"----- {client_name} - Best Hyperparameters -----")
    print(f"Optimizer: {best_optimizer}")
    print(f"Activation: {best_activation}")
    print(f"Learning Rate: {best_lr}")
    print(f"Batch Size: {best_batch_size}")
    print(f"Number of Epochs: {best_num_epochs}\n")


    optimizer = get_optimizer(client_model, best_optimizer, best_lr)  # Corrected the order of arguments
    best_batch_size = int(round(best_batch_size))  # Round to the nearest integer
    train_loader = DataLoader(train_subset, batch_size=best_batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=best_batch_size, shuffle=False)
    
    # Create the client instance with the best_loss
    client = Client(client_name, train_loader, val_loader, copy.deepcopy(client_model), criterion, optimizer, best_activation, best_optimizer, best_num_epochs, best_batch_size)
    
    # Set the best_loss attribute for the client
    client.best_loss = best_loss

    # Add the client to the list of clients
    clients.append(client)

HPO_ITER = 1 # Define it here, or ensure it's defined elsewhere

# Hyperparameter optimization for client
def perform_hpo_for_client(client_data, client_name):
    activation_choices = ['sigmoid', 'softplus', 'softsign', 'tanh', 'leakyrelu']
    optimizer_choices = ['sgd', 'adam', 'rmsprop', 'adadelta', 'adagrad', 'adamax']

    space = {
        'activation': hp.choice('activation', activation_choices),
        'optimizer': hp.choice('optimizer', optimizer_choices),
        'learning_rate': hp.uniform('learning_rate', 0.01, 0.1),
        'batch_size': hp.randint('batch_size', 256,500 ),
        'epochs': hp.randint('epochs', 5, 10)
    }

    trials = Trials()
    best = fmin(fn=lambda params: hpo_objective(params, client_data),
                space=space, algo=tpe.suggest, max_evals=HPO_ITER, trials=trials)
    print(best)

    best_activation = activation_choices[best['activation']]
    
    # Handle out of range indexes and set a default optimizer if so.
    if best['optimizer'] < len(optimizer_choices):
        best_optimizer = optimizer_choices[best['optimizer']]
    else:
        print(f"Warning: Optimizer index {best['optimizer']} out of range. Defaulting to Adam.")
        best_optimizer = 'adam'
    
    best_learning_rate = best['learning_rate']
    best_batch_size = int(round(best['batch_size']))
    best_epochs = best['epochs']
    best_loss = trials.best_trial['result']['loss']
    for trial in trials.trials:
        trial_params = trial['misc']['vals']
        print(f"About to call write_to_csv2 for {client_name}.")
        
        data = {
            "activation": activation_choices[trial_params['activation'][0]],
            "optimizer": optimizer_choices[trial_params['optimizer'][0]],
            "learning_rate": trial_params['learning_rate'][0],
            "batch_size": int(trial_params['batch_size'][0]),
            "epochs": trial_params['epochs'][0],
            "loss": trial['result']['loss']
        }
        
        write_to_csv2(f'{client_name}_hpo_results.csv', data)
    return best_learning_rate, best_loss, best_activation, best_optimizer, best_batch_size, best_epochs

# 1. Load Data from All CSV Files
def load_data_from_files(directory="."):
    all_data = []
    for filename in os.listdir(directory):
        if filename.endswith("_hpo_results.csv"):
            client_data = pd.read_csv(os.path.join(directory, filename))
            all_data.append(client_data)
    return pd.concat(all_data, ignore_index=True)

# Generate a large number of HP settings and compute predicted losses
def generate_hp_samples(num_samples=1000, data=None):
    activations = data['activation'].unique()
    optimizers = data['optimizer'].unique()

    random_activations = np.random.choice(activations, size=num_samples)
    random_optimizers = np.random.choice(optimizers, size=num_samples)
    random_lrs = np.random.uniform(0.0001, 0.1, size=num_samples)
    random_batch_sizes = np.random.randint(10, 101, size=num_samples)
    random_epochs = np.random.randint(5, 11, size=num_samples)

    random_samples = pd.DataFrame({
        'activation': random_activations,
        'optimizer': random_optimizers,
        'learning_rate': random_lrs,
        'batch_size': random_batch_sizes,
        'epochs': random_epochs
    })
    return random_samples

def find_best_hyperparameters():
    print("1. Loading Data...")
    # Load all data
    data = load_data_from_files()
    data.to_csv("combined_data.csv", index=False)
    print(f"Data loaded and saved to combined_data.csv with {data.shape[0]} rows.")

    # 2. Data Preprocessing
    print("2. Preprocessing Data...")
    features = ['activation', 'optimizer', 'learning_rate', 'batch_size', 'epochs']
    target = 'loss'

    X = data[features].copy()
    y = data[target]

    # One-hot encode categorical columns
    encoder = OneHotEncoder(drop='first', sparse=False)
    X_encoded = encoder.fit_transform(X[['activation', 'optimizer']])
    X_encoded_df = pd.DataFrame(X_encoded, columns=encoder.get_feature_names(['activation', 'optimizer']))

    # Drop the original categorical columns and add the encoded ones
    X.drop(['activation', 'optimizer'], axis=1, inplace=True)
    X = pd.concat([X, X_encoded_df], axis=1)

    # Split data for training and testing (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Train the Regressor
    print("3. Training the RandomForest Regressor...")
    regressor = RandomForestRegressor(n_estimators=100, random_state=42)
    regressor.fit(X_train, y_train)

    # Predict and evaluate
    y_pred = regressor.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    print(f"Mean Squared Error on Test Data: {mse}")

    print("4. Generating random hyperparameter samples...")
    hp_samples = generate_hp_samples(data=data)
    hp_samples.to_csv("generated_samples.csv", index=False)
    print(f"Generated samples saved to generated_samples.csv with {hp_samples.shape[0]} samples.")

    encoded_samples = encoder.transform(hp_samples[['activation', 'optimizer']])
    encoded_df = pd.DataFrame(encoded_samples, columns=encoder.get_feature_names(['activation', 'optimizer']))
    hp_samples.drop(['activation', 'optimizer'], axis=1, inplace=True)
    hp_samples = pd.concat([hp_samples, encoded_df], axis=1)

    # Predict losses for the generated samples
    print("5. Predicting losses for generated samples...")
    predicted_losses = regressor.predict(hp_samples)
    pd.DataFrame(predicted_losses, columns=["predicted_loss"]).to_csv("predicted_losses.csv", index=False)
    print("Predicted losses saved to predicted_losses.csv.")

    # Sort the samples based on their predicted losses and get the top performing one
    top_index = np.argsort(predicted_losses)[0]
    top_sample = hp_samples.iloc[top_index]

    # Extract hyperparameters of the top sample
    avg_lr = top_sample["learning_rate"]
    top_activation = top_sample[[col for col in top_sample.index if "activation" in col]].idxmax()
    top_optimizer = top_sample[[col for col in top_sample.index if "optimizer" in col]].idxmax()
    top_batch_size = top_sample["batch_size"]
    top_num_epochs = top_sample["epochs"]
    top_best_loss = predicted_losses[top_index]

    # Create the dictionary
    top_samples = {
        "Top_lr": avg_lr,
        "Top_activation": top_activation.split("_")[1],
        "Top_optimizer": top_optimizer.split("_")[1],
        "Top_batch_size": top_batch_size,
        "Top_num_epochs": top_num_epochs,
        "Top_best_loss": top_best_loss
    }

    print("\nTop Hyperparameter Settings:")
    print(top_samples)

    return top_samples


def aggregate_hyperparameters(clients):
    if not clients:
        return {}  # Handle empty clients list gracefully
    
    # Learning Rate
    learning_rates = [client.optimizer.param_groups[0]['lr'] for client in clients]
    avg_lr = np.mean(learning_rates)
    
    # Activation Function
    activation_choices = ['sigmoid', 'softplus', 'softsign', 'tanh', 'leakyrelu', 'relu']
    activation_values = [client.activation_function if client.activation_function in activation_choices else "unknown" for client in clients]
    activation_mode_df = pd.Series(activation_values).mode()

    # Check if there's a clear majority for activation
    if len(activation_mode_df) > 1:
        most_common_activation = 'relu'
    else:
        most_common_activation = activation_mode_df[0]
            
    # Optimizer Type
    optimizer_choices = ['sgd', 'adam', 'rmsprop', 'adadelta', 'adagrad', 'adamax']
    optimizer_values = [client.optimizer_type if client.optimizer_type in optimizer_choices else "unknown" for client in clients]
    optimizer_mode_df = pd.Series(optimizer_values).mode()

    # Check if there's a clear majority for optimizer
    if len(optimizer_mode_df) > 1:
        most_common_optimizer = 'adam'
    else:
        most_common_optimizer = optimizer_mode_df[0]

    # Batch Size
    batch_sizes = [client.batch_size for client in clients]
    avg_batch_size = round(np.mean(batch_sizes)) 
    
    # Number of Epochs
    num_epochs_list = [client.num_epochs for client in clients]
    avg_num_epochs = round(np.mean(num_epochs_list))
    # Best Loss
    best_losses = [client.best_loss for client in clients]
    numeric_losses = [loss for loss in best_losses if isinstance(loss, (int, float))]
    
    if len(numeric_losses) != len(best_losses):
        print("Warning: Encountered non-numeric losses which were excluded from the average best loss computation.")
    
    avg_best_loss = np.mean(numeric_losses)
    
    aggregated_hyperparams = {
        "Top_lr": avg_lr,
        "most_common_activation": most_common_activation,
        "most_common_optimizer": most_common_optimizer,
        "avg_batch_size": avg_batch_size,
        "avg_num_epochs": avg_num_epochs,
        "avg_best_loss": avg_best_loss
    }

    # Printing the aggregated hyperparameters
    print("\nAggregated Hyperparameters:")
    print("-" * 30)  # Print a separator for clarity
    for key, value in aggregated_hyperparams.items():
        print(f"{key.replace('_', ' ').capitalize()}: {value}")
    print("-" * 30)  # End separator

    return aggregated_hyperparams

def write_to_csv(filename, header, data_dict):
    with open(filename, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(header)
        for key, value in data_dict.items():
            writer.writerow([key, value])

def initialize_directories_and_files():
    if not os.path.exists(HP_FILE) or os.path.getsize(HP_FILE) == 0:
        with open(HP_FILE, 'a+', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['Global Round', 'Average Global Accuracy'])
    if not os.path.exists(RESULTS_DIR):
        os.makedirs(RESULTS_DIR)
def ensure_directory_exists(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)
def create_manager():
    return Manager()

class BarrierWithTimeout:
    def __init__(self, num_clients, timeout=100):
        self.counter = 0
        self.num_clients = num_clients
        self.timeout = timeout
        self.event = Event()
        self.lock = Lock()  # To ensure counter is thread-safe

    def wait(self):
        with self.lock:
            self.counter += 1
            if self.counter == self.num_clients:
                self.event.set()
        is_set = self.event.wait(self.timeout)
        with self.lock:
            self.counter -= 1
            if self.counter == 0:
                self.event.clear()
        if not is_set:
            raise TimeoutError("Barrier wait exceeded timeout.")
            
if __name__ == "__main__":  
    multiprocessing.freeze_support()
    K_FOLDS = 5
    mnist_train = load_data()
    indices = torch.randperm(len(mnist_train))
    num_clients = 3
    base_model = SimpleCNN()
    criterion = nn.CrossEntropyLoss()
    clients = []
    base_signature = model_signature(base_model)
    initialize_directories_and_files()
    # Initialize the shared dictionary
    logging.basicConfig(level=logging.INFO)
    multiprocessing.freeze_support()

    for i in range(num_clients):
            hpo_and_client_creation(i, indices, mnist_train, base_model, criterion, clients)
    
        # Check the architecture consistency across all clients
    for client in clients:
        assert model_signature(client.model) == base_signature, "Inconsistent model architecture detected for client {}".format(client.name)
        
    print("All clients have the consistent model architecture!")
    best_hp = find_best_hyperparameters()
    
    for key, value in best_hp.items():
        print(f"{key}: {value}")
    
    write_to_csv(HP_FILE, ['Parameter', 'Value'], best_hp)
    
    for client in clients:
        client.optimizer.param_groups[0]['lr'] = best_hp['Top_lr']
        client.activation_function = best_hp['Top_activation']
        client.optimizer_type = best_hp['Top_optimizer']
        client.batch_size = int(best_hp['Top_batch_size'])
        client.num_epochs = int(best_hp['Top_num_epochs'])

    for client in clients:
        client.share_hyperparameters(
            client_lr=client.optimizer.param_groups[0]['lr'],
            client_activation=client.activation_function,
            client_optimizer=client.optimizer_type,
            client_batch_size=client.batch_size,
            client_num_epochs=client.num_epochs,
            best_loss=client.best_loss,
            neighbors=[c for c in clients if c != client]
        )
    
    manager = Manager()
    shared_weights_dict = manager.dict()
    
    global_round_barrier = multiprocessing.Barrier(num_clients)
    
    processes = []
    
    for client in clients:
        client_results_dir = os.path.join(RESULTS_DIR, client.name)
        ensure_directory_exists(client_results_dir)
        p = Process(target=mp_train, args=(client, shared_weights_dict, client.name, clients, client_results_dir, global_round_barrier))
        processes.append(p)
        logging.info(f"Starting process for client: {client.name}")
        p.start()

    TIMEOUT =600  # 10 minutes
    terminated = False
    for p in processes:
        p.join(TIMEOUT)
        if p.is_alive() and not terminated:
            logging.warning(f"Process {p.name} exceeded timeout and will be terminated. Terminating all processes.")
            for process in processes:
                process.terminate()  # Gracefully terminate the process
                process.join()  # Join after terminating to ensure it's fully closed
            terminated = True
            break
