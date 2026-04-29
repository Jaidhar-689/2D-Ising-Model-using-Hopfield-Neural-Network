# 2D Ising Model using Hopfield Neural Network

This repository investigates the deep connection between statistical physics and neural computation, specifically focusing on the **2D Ising Model** and the **Hopfield Neural Network (HNN)**. Both systems are formulated around the principles of energy minimization and collective dynamics.

## 👥 Authors
* **Jaidhar Ramagiri** - EP23BTECH11021
* **Tejasri Namagiri** - EP23BTECH11018
* **Dinesh Krishna Dommeti** - EP23BTECH11009

---

## 📖 Overview
The project explores how local interactions in a system lead to emergent global behavior.
1. **2D Ising Model:** A prototypical system for studying phase transitions in ferromagnetism. We use Monte Carlo simulations (Metropolis Algorithm) to analyze thermodynamic properties across various temperatures.
2. **Hopfield Neural Network:** An associative memory model that stores patterns using Hebbian learning. Retrieval of these patterns is achieved through iterative energy minimization, mirroring the relaxation processes in physical systems.

## ✨ Features
* **Ising Model Simulations:**
  * Calculation of Energy, Magnetization, Specific Heat, and Magnetic Susceptibility[cite: 4].
  * Visualization of spin configurations at different temperatures (Ferromagnetic vs. Paramagnetic phases).
  * Verification of the phase transition near the theoretical critical temperature ($T_c \approx 2.269$).
* **Hopfield Network Analysis:**
  * Pattern storage and retrieval from noisy initial states.
  * Comparison between **Synchronous** and **Asynchronous** update dynamics.
  * Quantitative analysis of **Storage Capacity** ($\alpha = p/N$) and retrieval accuracy.

## 🛠️ Requirements
The simulation is implemented in Python. To run the code, you will need:
* Python 3.x
* NumPy
* Matplotlib
* Jupyter Notebook
