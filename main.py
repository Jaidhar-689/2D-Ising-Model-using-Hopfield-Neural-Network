import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import warnings
warnings.filterwarnings('ignore')

np.random.seed(21+18+9)

# Set plotting style
# plt.style.use('seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'default')
# plt.rcParams['figure.figsize'] = (12, 8)
# plt.rcParams['font.size'] = 10


    
class IsingModel2D: # 2D Ising Model implementation using NumPy.

    def __init__(self, size, J=1.0, h=0.0): 

        self.size = size
        self.N = size * size
        self.J = J
        self.h = h

        # Initialize random spin configuration (+1 or -1)
        self.spins = 2 * np.random.randint(0, 2, (size, size)) - 1

    def energy(self): 
        # Nearest neighbor interaction (periodic boundary conditions)
        neighbors_sum = (
            np.roll(self.spins, 1, axis=0) +
            np.roll(self.spins, -1, axis=0) +
            np.roll(self.spins, 1, axis=1) +
            np.roll(self.spins, -1, axis=1)
        )

        interaction_energy = -self.J * np.sum(self.spins * neighbors_sum) / 2.0
        field_energy = -self.h * np.sum(self.spins)

        return interaction_energy + field_energy

    def magnetization(self):
        """Calculate magnetization per spin."""
        return np.mean(self.spins)

    def monte_carlo_step(self, beta):

        for _ in range(self.N):
            # Pick a random spin
            i = np.random.randint(0, self.size)
            j = np.random.randint(0, self.size)

            # Calculate energy change if we flip this spin
            neighbors_sum = (
                self.spins[(i+1) % self.size, j] +
                self.spins[(i-1) % self.size, j] +
                self.spins[i, (j+1) % self.size] +
                self.spins[i, (j-1) % self.size]
            )

            delta_E = 2 * self.J * self.spins[i, j] * neighbors_sum + 2 * self.h * self.spins[i, j]

            # Metropolis criterion
            if delta_E < 0 or np.random.rand() < np.exp(-beta * delta_E):
                self.spins[i, j] *= -1

    def simulate(self, T, n_steps, n_equilibration=1000): # Run Monte Carlo simulation at temperature T.

        beta = 1.0 / T if T > 0 else float('inf')

        # Equilibration
        for _ in range(n_equilibration):
            self.monte_carlo_step(beta)

        # Measurements
        energies = []
        magnetizations = []
        measurements = []

        for _ in range(n_steps):
            self.monte_carlo_step(beta)
            energies.append(self.energy())
            magnetizations.append(abs(self.magnetization()))

        energies = np.array(energies)
        magnetizations = np.array(magnetizations)

        # Calculate observables
        results = {
            'T': T,
            'energy': np.mean(energies) / self.N,
            'energy_std': np.std(energies) / self.N,
            'magnetization': np.mean(magnetizations),
            'magnetization_std': np.std(magnetizations),
            'specific_heat': (np.var(energies) / self.N) * beta**2,
            'susceptibility': (np.var(magnetizations) * self.N) * beta,
        }

        return results


class HopfieldNetwork:

    def __init__(self, N):

        self.N = N
        self.patterns = []
        self.weights = np.zeros((N, N))

    def store_patterns(self, patterns):

        self.patterns = patterns
        p = len(patterns)

        # Hebb rule: J_{ij} = (1/N) * sum_μ ξ_i^μ ξ_j^μ
        self.weights = np.zeros((self.N, self.N))

        for pattern in patterns:
            self.weights += np.outer(pattern, pattern)

        self.weights /= self.N

        # Set diagonal to zero (no self-connections)
        np.fill_diagonal(self.weights, 0)

    def energy(self, state):
        return -0.5 * np.sum(state * (self.weights @ state))

    def update_async(self, state, n_steps): # Asynchronous update (update one neuron at a time).

        state = state.copy()

        for _ in range(n_steps):
            # Pick a random neuron
            i = np.random.randint(0, self.N)

            # Calculate local field
            h_i = np.sum(self.weights[i] * state)

            # Update neuron
            state[i] = np.sign(h_i)
            if state[i] == 0:
                state[i] = 1  # Break ties

        return state

    def update_sync(self, state): # Synchronous update (update all neurons simultaneously)

        h = self.weights @ state
        new_state = np.sign(h)
        new_state[new_state == 0] = 1  # Break ties
        return new_state

    def retrieve(self, initial_state, n_steps=100, mode='async'): # Retrieve pattern from initial state.

        state = initial_state.copy()
        energies = [self.energy(state)]

        if mode == 'async':
            for _ in range(n_steps):
                state = self.update_async(state, 1)
                energies.append(self.energy(state))
        else:
            for _ in range(n_steps):
                state = self.update_sync(state)
                energies.append(self.energy(state))

                # Check for convergence
                if len(energies) > 1 and energies[-1] == energies[-2]:
                    break

        return state, np.array(energies)

    def overlap(self, state, pattern): # Calculate overlap between state and pattern.

        return np.sum(state * pattern) / self.N


def experiment_1_ising_phase_transition(): # Experiment 1: Study phase transition in 2D Ising model.

    print("EXPERIMENT 1: 2D Ising Model Phase Transition")

    size = 32  # Lattice size 
    n_steps = 1000
    n_equilibration = 1000

    # Temperature range around critical temperature
    T_c_theory = 2.269  # Theoretical critical temperature
    temperatures = np.linspace(1.5, 3.5, 15)

    results = {
        'T': [],
        'energy': [],
        'magnetization': [],
        'specific_heat': [],
        'susceptibility': []
    }

    print(f"Simulating {size}x{size} lattice at {len(temperatures)} temperatures...")

    for idx, T in enumerate(temperatures):
        print(f"  Temperature {idx+1}/{len(temperatures)}: T = {T:.3f}", end='\r')
        model = IsingModel2D(size, J=1.0, h=0.0)
        res = model.simulate(T, n_steps, n_equilibration)

        results['T'].append(T)
        results['energy'].append(res['energy'])
        results['magnetization'].append(res['magnetization'])
        results['specific_heat'].append(res['specific_heat'])
        results['susceptibility'].append(res['susceptibility'])

    print("\n Simulation complete")

    for key in results:
        results[key] = np.array(results[key])

    # plot
    fig = plt.figure(figsize=(18, 5))
    # fig.suptitle('2D Ising Model: Phase Transition Analysis', fontsize=16, fontweight='bold')

    # Energy vs Temperature
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(results['T'], results['energy'], 'o-', linewidth=2, markersize=6, color='#2E86AB')
    ax1.axvline(T_c_theory, color='red', linestyle='--', alpha=0.7, label=f'Tc theory = {T_c_theory:.3f}')
    ax1.set_xlabel('Temperature (kT/J)', fontweight='bold')
    ax1.set_ylabel('Energy per spin', fontweight='bold')
    ax1.set_title('Energy vs Temperature', fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Magnetization vs Temperature
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(results['T'], results['magnetization'], 'o-', linewidth=2, markersize=6, color='#A23B72')
    ax2.axvline(T_c_theory, color='red', linestyle='--', alpha=0.7, label=f'Tc theory = {T_c_theory:.3f}')
    ax2.set_xlabel('Temperature (kT/J)', fontweight='bold')
    ax2.set_ylabel('|Magnetization|', fontweight='bold')
    ax2.set_title('Order Parameter (Magnetization)', fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Specific Heat vs Temperature
    ax3 = plt.subplot(2, 3, 3)
    ax3.plot(results['T'], results['specific_heat'], 'o-', linewidth=2, markersize=6, color='#F18F01')
    ax3.axvline(T_c_theory, color='red', linestyle='--', alpha=0.7, label=f'Tc theory = {T_c_theory:.3f}')
    ax3.set_xlabel('Temperature (kT/J)', fontweight='bold')
    ax3.set_ylabel('Specific Heat', fontweight='bold')
    ax3.set_title('Specific Heat (peak at Tc)', fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Susceptibility vs Temperature
    ax4 = plt.subplot(2, 3, 4)
    ax4.plot(results['T'], results['susceptibility'], 'o-', linewidth=2, markersize=6, color='#C73E1D')
    ax4.axvline(T_c_theory, color='red', linestyle='--', alpha=0.7, label=f'Tc theory = {T_c_theory:.3f}')
    ax4.set_xlabel('Temperature (kT/J)', fontweight='bold')
    ax4.set_ylabel('Susceptibility', fontweight='bold')
    ax4.set_title('Magnetic Susceptibility', fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # Spin configurations at different temperatures
    ax5 = plt.subplot(2, 3, 5)
    temps_to_show = [1.8, T_c_theory, 3.0]
    configs = []

    for T in temps_to_show:
        model = IsingModel2D(24, J=1.0, h=0.0)
        model.simulate(T, 150, 300)
        configs.append(model.spins)

    # Create composite image
    composite = np.hstack(configs)
    im = ax5.imshow(composite, cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest')
    ax5.set_title('Spin Configurations', fontweight='bold')
    ax5.axis('off')
    plt.colorbar(im, ax=ax5, label='Spin value', fraction=0.046)

    # Phase diagram schematic
    ax6 = plt.subplot(2, 3, 6)
    T_range = np.linspace(0.1, 4, 100)
    m_range = np.zeros_like(T_range)
    for i, T in enumerate(T_range):
        if T < T_c_theory:
            # Below Tc: spontaneous magnetization 
            m_range[i] = ((T_c_theory - T) / T_c_theory) ** 0.125
        else:
            m_range[i] = 0

    ax6.fill_between(T_range, 0, m_range, alpha=0.3, color='blue', label='Ferromagnetic')
    ax6.fill_between(T_range, m_range, 1, alpha=0.3, color='red', label='Paramagnetic')
    ax6.axvline(T_c_theory, color='black', linestyle='--', linewidth=2, label=f'Tc = {T_c_theory:.3f}')
    ax6.set_xlabel('Temperature (kT/J)', fontweight='bold')
    ax6.set_ylabel('Order Parameter |m|', fontweight='bold')
    ax6.set_title('Phase Diagram (2D Ising Model)', fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    ax6.set_xlim([0, 4])
    ax6.set_ylim([0, 1])

    plt.tight_layout()
    plt.show()
    # plt.savefig(os.path.join(base_dir,"ising_phase_transition1.png"))
    print(f"Phase transition plot saved")

    return results


def experiment_2_hopfield_pattern_retrieval(): # Pattern storage and retrieval in Hopfield network.
    
    print("EXPERIMENT 2: Hopfield Network Pattern Retrieval")

    N = 100  # Number of neurons
    network = HopfieldNetwork(N)

    # Create distinct patterns
    n_patterns = 3
    patterns = []

    # Pattern 1: Checkerboard-like
    pattern1 = np.array([1 if i % 2 == 0 else -1 for i in range(N)])
    patterns.append(pattern1)

    # Pattern 2: Block structure
    pattern2 = np.array([1 if i < N//2 else -1 for i in range(N)])
    patterns.append(pattern2)

    # Pattern 3: Random
    pattern3 = 2 * np.random.randint(0, 2, N) - 1
    patterns.append(pattern3)

    # Store patterns
    network.store_patterns(patterns)
    print(f"Stored {n_patterns} patterns in network with {N} neurons")

    # Test retrieval with different noise levels
    noise_levels = [0.1, 0.2, 0.3, 0.4]

    # fig = plt.figure(figsize=(16, 3 * len(patterns)))
    fig = plt.figure(figsize=(18, 3 * len(patterns)))
    fig.suptitle('HNN: Pattern Storage and Retrieval',
                fontsize=16, fontweight='bold')

    for p_idx, pattern in enumerate(patterns):
        # Show original pattern
        ax = plt.subplot(len(patterns), len(noise_levels) + 2,
                        p_idx * (len(noise_levels) + 2) + 1)
        ax.imshow(pattern.reshape(10, 10), cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest')
        ax.set_title(f'Pattern {p_idx+1}\n(Original)', fontweight='bold')
        ax.axis('off')

        for noise_idx, noise_level in enumerate(noise_levels):
            # Create noisy version
            noisy = pattern.copy()
            n_flips = int(noise_level * N)
            flip_indices = np.random.permutation(N)[:n_flips]
            noisy[flip_indices] *= -1

            # Retrieve
            retrieved, energies = network.retrieve(noisy, n_steps=150, mode='sync')

            # Display
            ax = plt.subplot(len(patterns), len(noise_levels) + 2,
                           p_idx * (len(noise_levels) + 2) + noise_idx + 2)
            ax.imshow(retrieved.reshape(10, 10), cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest')

            overlap = network.overlap(retrieved, pattern)
            ax.set_title(f'Noise={noise_level:.0%}\nOverlap={overlap:.3f}', fontweight='bold')
            ax.axis('off')

        # Show energy trajectory for highest noise
        ax = plt.subplot(len(patterns), len(noise_levels) + 2,
                        p_idx * (len(noise_levels) + 2) + len(noise_levels) + 2)
        noisy = pattern.copy()
        n_flips = int(0.4 * N)
        flip_indices = np.random.permutation(N)[:n_flips]
        noisy[flip_indices] *= -1
        _, energies = network.retrieve(noisy, n_steps=150, mode='sync')

        ax.plot(energies, linewidth=2, color='#2E86AB')
        ax.set_xlabel('Update Steps', fontweight='bold')
        ax.set_ylabel('Energy', fontweight='bold')
        ax.set_title(f'Energy Minimization\n(40% noise)', fontweight='bold')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    # plt.savefig(os.path.join(base_dir,'hopfield_retrieval2.png'))
    plt.show()
    print(f"Pattern retrieval plot saved")


def experiment_3_hopfield_capacity(): # Storage capacity of Hopfield network.

    print("EXPERIMENT 3: Hopfield Network Storage Capacity")

    N_values = [50, 100, 150]

    fig = plt.figure(figsize=(18, 5))
    fig.suptitle('HNN: Storage Capacity Analysis',
                fontsize=16, fontweight='bold')

    all_results = {}

    for idx, N in enumerate(N_values):
        print(f"\nTesting network with N={N} neurons...")
        network = HopfieldNetwork(N)

        max_patterns = min(int(0.25 * N), 25)  # Test up to α = 0.25

        results = {
            'n_patterns': [],
            'alpha': [],
            'retrieval_accuracy': [],
            'mean_overlap': []
        }

        for p in range(1, max_patterns + 1):
            print(f"  Pattern count {p}/{max_patterns}", end='\r')
            alpha = p / N
            overlaps = []

            trials = 10
            for _ in range(trials):
                # Generate random patterns
                patterns = [2 * np.random.randint(0, 2, N) - 1 for _ in range(p)]
                network.store_patterns(patterns)

                # Test retrieval from noisy versions
                for pattern in patterns:
                    # Add noise (flip 20% of bits)
                    noisy = pattern.copy()
                    n_flips = int(0.2 * N)
                    flip_indices = np.random.permutation(N)[:n_flips]
                    noisy[flip_indices] *= -1

                    # Retrieve
                    retrieved, _ = network.retrieve(noisy, n_steps=100)

                    # Calculate overlap with original pattern
                    overlap = abs(network.overlap(retrieved, pattern))
                    overlaps.append(overlap)

            results['n_patterns'].append(p)
            results['alpha'].append(alpha)
            results['retrieval_accuracy'].append(np.mean(np.array(overlaps) > 0.7))
            results['mean_overlap'].append(np.mean(overlaps))

        print()
        all_results[N] = results

        # Plot 1: Retrieval accuracy vs α
        ax = plt.subplot(1, 3, 1)
        ax.plot(results['alpha'], results['retrieval_accuracy'],
               'o-', linewidth=2, markersize=6, label=f'N={N}')

        # Plot 2: Mean overlap vs α
        ax = plt.subplot(1, 3, 2)
        ax.plot(results['alpha'], results['mean_overlap'],
               'o-', linewidth=2, markersize=6, label=f'N={N}')

        # Plot 3: Number of patterns vs accuracy
        ax = plt.subplot(1, 3, 3)
        ax.plot(results['n_patterns'], results['retrieval_accuracy'],
               'o-', linewidth=2, markersize=6, label=f'N={N}')

    # Format plots
    ax = plt.subplot(1, 3, 1)
    ax.axhline(0.9, color='red', linestyle='--', alpha=0.7, label='90% threshold')
    ax.axvline(0.138, color='green', linestyle='--', alpha=0.7, label='Theory: α≈0.138')
    ax.set_xlabel('Loading Parameter α = p/N', fontweight='bold')
    ax.set_ylabel('Retrieval Accuracy', fontweight='bold')
    ax.set_title('Accuracy vs Loading', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])

    ax = plt.subplot(1, 3, 2)
    ax.axhline(0.9, color='red', linestyle='--', alpha=0.7)
    ax.axvline(0.138, color='green', linestyle='--', alpha=0.7)
    ax.set_xlabel('Loading Parameter α = p/N', fontweight='bold')
    ax.set_ylabel('Mean Overlap with Target', fontweight='bold')
    ax.set_title('Overlap vs Loading', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])

    ax = plt.subplot(1, 3, 3)
    ax.axhline(0.9, color='red', linestyle='--', alpha=0.7)
    ax.set_xlabel('Number of Stored Patterns', fontweight='bold')
    ax.set_ylabel('Retrieval Accuracy', fontweight='bold')
    ax.set_title('Accuracy vs Pattern Count', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1.05])

    plt.tight_layout()
    # plt.savefig(os.path.join(base_dir,'hopfield_capacity3.png'))
    plt.show()
    print(f" Storage capacity plot saved")

    return all_results  


def experiment_4_dynamics_comparison(): # Compare synchronous vs asynchronous dynamics.

    print("EXPERIMENT 4: Synchronous vs Asynchronous Dynamics")

    N = 100
    network = HopfieldNetwork(N)

    # Create and store a pattern

    pattern = 2 * np.random.randint(0, 2, N) - 1
    network.store_patterns([pattern])

    # Create noisy initial state
    noisy = pattern.copy()
    n_flips = int(0.3 * N)
    flip_indices = np.random.permutation(N)[:n_flips]
    noisy[flip_indices] *= -1

    # Test both dynamics
    retrieved_async, energies_async = network.retrieve(noisy.copy(), n_steps=100, mode='async')
    retrieved_sync, energies_sync = network.retrieve(noisy.copy(), n_steps=50, mode='sync')

    # Calculate overlaps over time
    overlaps_async = []
    overlaps_sync = []

    state = noisy.copy()
    for _ in range(100):
        overlaps_async.append(network.overlap(state, pattern))
        state = network.update_async(state, 1)

    state = noisy.copy()
    for _ in range(50):
        overlaps_sync.append(network.overlap(state, pattern))
        state = network.update_sync(state)
        if len(overlaps_sync) > 1 and overlaps_sync[-1] == overlaps_sync[-2]:
            break

    # Plot comparison
    fig = plt.figure()
    fig.suptitle('Hopfield Dynamics: Synchronous vs Asynchronous Updates',
                fontsize=16, fontweight='bold')

    # Energy trajectories
    ax = plt.subplot(2, 3, 1)
    ax.plot(energies_async, linewidth=2, label='Asynchronous', color='#2E86AB')
    ax.plot(energies_sync, linewidth=2, label='Synchronous', color='#A23B72')
    ax.set_xlabel('Update Steps', fontweight='bold')
    ax.set_ylabel('Energy', fontweight='bold')
    ax.set_title('Energy Minimization', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Overlap trajectories
    ax = plt.subplot(2, 3, 2)
    ax.plot(overlaps_async, linewidth=2, label='Asynchronous', color='#2E86AB')
    ax.plot(overlaps_sync, linewidth=2, label='Synchronous', color='#A23B72')
    ax.set_xlabel('Update Steps', fontweight='bold')
    ax.set_ylabel('Overlap with Target', fontweight='bold')
    ax.set_title('Pattern Recovery', fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Configurations
    configs = [
        ('Initial (noisy)', noisy, plt.subplot(2, 3, 3)),
        ('Target Pattern', pattern, plt.subplot(2, 3, 4)),
        ('Async final', retrieved_async, plt.subplot(2, 3, 5)),
        ('Sync final', retrieved_sync, plt.subplot(2, 3, 6))
    ]

    for title, config, ax in configs:
        ax.imshow(config.reshape(10, 10), cmap='RdBu_r', vmin=-1, vmax=1, interpolation='nearest')
        overlap = network.overlap(config, pattern)
        ax.set_title(f'{title}\nOverlap={overlap:.3f}', fontweight='bold')
        ax.axis('off')

    plt.tight_layout()
    plt.show()
    # plt.savefig(os.path.join(base_dir,'hopfield_dynamics4.png'))
    print(f"Dynamics comparison plot saved")


def main():
    # Run experiments
    results_1 = experiment_1_ising_phase_transition()

    experiment_2_hopfield_pattern_retrieval()

    results_3 = experiment_3_hopfield_capacity()

    experiment_4_dynamics_comparison()

    print("All Experiments Done")


if __name__ == "__main__":
    main()