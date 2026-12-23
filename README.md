# IITP-KETI Autonomous-AIoT

## A Study on Decentralized Federated Learning Optimization Technology for Autonomous On-Device AI Networks

This repository contains research implementations developed at Jeju National University for optimizing decentralized federated learning (DFL) in autonomous on-device AI networks. The project investigates how heterogeneous devices can collaboratively train and improve AI models without relying on a centralized aggregation server, while addressing differences in data distributions, computational resources and communication conditions.

The research focuses on five complementary areas: neural architecture search, hyperparameter optimization, model synchronization, network topology optimization and model fusion. Together, these research directions aim to improve learning convergence, predictive performance and resource efficiency in decentralized on-device AI environments.

## Research Objectives

- Enable adaptive collaborative learning among heterogeneous on-device AI systems.
- Discover suitable neural architectures and hyperparameter configurations.
- Improve model synchronization efficiency under varying computational and network conditions.
- Optimize peer-to-peer communication topology to support effective knowledge exchange.
- Adapt model fusion to task-specific learning requirements.

## Third-Year Research Components

The current repository provides the third-year research implementations in the [DFL_Project_Third_Year_Research_Items](DFL_Project_Third_Year_Research_Items/) directory.

| Research area | Research component | Description |
| --- | --- | --- |
| Neural architecture search | HDFL-NAS | Hierarchical decentralized federated learning with neural architecture search and combinatorial evaluation methods. |
| Hyperparameter optimization | Common Best Consensus HP Selection Using ATPE | Consensus-based selection of hyperparameters using the Adaptive Tree-structured Parzen Estimator (ATPE). |
| Model synchronization | Performance-Aware Adaptive Buffer Synchronization | Adaptive buffer-based model synchronization that considers learning performance to support efficient collaboration. |
| Topology optimization | Optimizing Network Topology with D-Cliques | D-Cliques-based communication topology optimization for decentralized learning. |
| Model fusion | Task-Dependent Adaptive Model Fusion | Adaptive fusion of model knowledge according to different task requirements in decentralized learning environments. |

These components address complementary optimization problems. Each is a distinct research implementation rather than necessarily a single end-to-end integrated application.

## Getting Started

Clone the repository:

```bash
git clone https://github.com/imdhkim123/IITP-KETI_Autonomous-AIoT.git
cd IITP-KETI_Autonomous-AIoT
```

Navigate to the third-year research directory:

```bash
cd DFL_Project_Third_Year_Research_Items
```

Select the relevant research component. Refer to its available documentation, configuration files and source code for dataset preparation, Python dependencies and experiment execution. Requirements and execution procedures may differ between components.

## Release Information

- Initial tagged release: v1.0.0
- Release date: December 23, 2026
- Programming language: Python

See the [releases page](https://github.com/imdhkim123/IITP-KETI_Autonomous-AIoT/releases) for published versions.

## Research Affiliation

Big Data Research Center / Department of Computer Engineering  
Jeju National University, Republic of Korea

Research supervisor: Prof. Do Hyeun Kim  
Contact: kimdh@jejunu.ac.kr



## License

The repository includes the [MIT License](LICENSE). Any third-party components remain subject to their applicable licenses.

