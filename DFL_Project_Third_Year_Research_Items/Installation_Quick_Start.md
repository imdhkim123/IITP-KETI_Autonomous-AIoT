# Installation Guide

## IITP-KETI Autonomous-AIoT

### 1. Clone the repository

```bash
git clone https://github.com/imdhkim123/IITP-KETI_Autonomous-AIoT.git
cd IITP-KETI_Autonomous-AIoT
```

Use a separate Python virtual environment for each project. The commands below assume Linux/Bash and start from the repository root. Install hardware-compatible PyTorch builds on Raspberry Pi and Jetson.

### 2. HDFL-NAS

```bash
cd DFL_Project_Third_Year_Research_Items/HDFL-NAS/code
python -m zipfile -e running_code.zip .
cd running_code/warmup_training
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install torch torchvision
```

Configure device addresses, ports, a fresh shared token and dataset paths in `config.json`. Supply the CIFAR-10 client partitions, manifests and common test dataset.

Start every configured node with its own ID, for example:

```bash
python node.py --config config.json --node pi1
```

Start the experiment runner:

```bash
python runner.py --config config.json --phase all --output results/hdf_nas
```

### 3. Common Best Consensus HP Selection Using ATPE

```bash
cd 'DFL_Project_Third_Year_Research_Items/`Common_Best_Consensus_HP_Selection_Using_ATPE`/Code'
python3.10 -m venv .venv
source .venv/bin/activate
pip install torch torchvision hyperopt "numpy<2" pandas scipy "scikit-learn==1.1.3"
cp 'HPO Train.py' train_module.py
python 'HPO  main.py'
```

MNIST downloads automatically if not cached. The supplied script currently invokes standard TPE, not ATPE.

### 4. Performance-Aware Adaptive Buffer Synchronization

```bash
cd DFL_Project_Third_Year_Research_Items/Performance-Aware-Adaptive-Buffer-Synchronization/Code
python -m zipfile -e Node.zip .
cd Node
python3.8 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt "tensorflow==2.6.0" "Werkzeug<3"
```

Install a compatible PyTorch build. Set `client_config.json` and `DT_config.json` for the devices, Digital Twin service and database. The external Digital Twin service and database schema are required but not included.

```bash
python App.py
```

Run only on a trusted private network. The node can download and execute code from the Digital Twin.

### 5. Optimizing Network Topology with D-Cliques

```bash
cd DFL_Project_Third_Year_Research_Items/Optimizing-Network-Topology-with-D-Cliques/Code
python -m zipfile -e RAD-FL-main.zip .
cd RAD-FL-main/Code
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirement.txt
cp mnist_fashion_mnist_models.py models.py
```

Repair the malformed `local_train_samples` fields and tab indentation in `config/peer_config.yaml`. Set the IP addresses, dataset paths, and actual sample counts for all eight clients. Obtain the missing partitions and global test set.

On each client, run with its own ID (1–8):

```bash
python hardware_training_client.py --client_id 1 --peer_config config/peer_config.yaml --experiment_config config/experiment_config.yaml
```

On the manager:

```bash
python hardware_topology_manager.py --peer_config config/peer_config.yaml --experiment_config config/experiment_config.yaml
```

### 6. Task-Dependent Adaptive Model Fusion

```bash
cd DFL_Project_Third_Year_Research_Items/Task-Dependent-Adaptive-Model-Fusion/Code
python3.10 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scikit-learn tensorflow jupyter
jupyter notebook TSAF.ipynb
```

Provide `client_1.csv` through `client_5.csv`. Required columns: `lidar_min`, `lidar_max`, `ultrasonic_left`, `ultrasonic_right`, `orientation`, `task1`, `task2`, `task3`. Update `CLIENT_DIR` and `SAVE_DIR` in the notebook and run all cells.

### Notes

Installation commands are based on the supplied source files, not full execution tests. Some datasets, hardware-specific dependencies and external services must be provided separately.

License: MIT.
