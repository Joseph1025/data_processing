import h5py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse
from typing import Tuple, Optional

class EMAPreprocessor:
    """
    Exponential Moving Average preprocessor for robot action data.
    
    Based on the visualization analysis, this preprocessor applies EMA smoothing
    to reduce noise and highlight underlying action patterns in the robot data.
    """
    
    def __init__(self, alpha: float = 0.1, window_size: int = 10):
        """
        Initialize EMA preprocessor.
        
        Args:
            alpha: Smoothing factor (0 < alpha < 1). Lower values = more smoothing
            window_size: Initial window size for warm-up period
        """
        self.alpha = alpha
        self.window_size = window_size
        self.reset()
    
    def reset(self):
        """Reset internal state."""
        self.ema_values = None
        self.is_initialized = False
    
    def apply_ema(self, data: np.ndarray) -> np.ndarray:
        """
        Apply EMA smoothing to the data.
        
        Args:
            data: Input data of shape (timesteps, features)
            
        Returns:
            Smoothed data of same shape
        """
        if data.ndim != 2:
            raise ValueError("Data must be 2D with shape (timesteps, features)")
        
        timesteps, features = data.shape
        smoothed = np.zeros_like(data)
        
        # Initialize with first window average
        if not self.is_initialized:
            self.ema_values = np.mean(data[:self.window_size], axis=0)
            self.is_initialized = True
        
        # Apply EMA smoothing
        for t in range(timesteps):
            self.ema_values = self.alpha * data[t] + (1 - self.alpha) * self.ema_values
            smoothed[t] = self.ema_values.copy()
        
        return smoothed
    
    def apply_adaptive_ema(self, data: np.ndarray, 
                          activity_threshold: float = 0.01) -> np.ndarray:
        """
        Apply adaptive EMA with different smoothing for active vs. idle periods.
        
        Args:
            data: Input data of shape (timesteps, features)
            activity_threshold: Threshold to determine active periods
            
        Returns:
            Smoothed data with adaptive smoothing
        """
        timesteps, features = data.shape
        smoothed = np.zeros_like(data)
        
        # Calculate activity level at each timestep
        activity = np.linalg.norm(data, axis=1)
        is_active = activity > activity_threshold
        
        # Use different alpha values for active vs. idle periods
        active_alpha = self.alpha * 2  # Less smoothing during activity
        idle_alpha = self.alpha * 0.5   # More smoothing during idle periods
        
        # Initialize
        if not self.is_initialized:
            self.ema_values = np.mean(data[:self.window_size], axis=0)
            self.is_initialized = True
        
        # Apply adaptive EMA
        for t in range(timesteps):
            current_alpha = active_alpha if is_active[t] else idle_alpha
            self.ema_values = current_alpha * data[t] + (1 - current_alpha) * self.ema_values
            smoothed[t] = self.ema_values.copy()
        
        return smoothed
    
    def apply_multi_scale_ema(self, data: np.ndarray, 
                             alphas: list = None) -> Tuple[np.ndarray, dict]:
        """
        Apply multiple EMA scales and combine them intelligently.
        
        Args:
            data: Input data of shape (timesteps, features)
            alphas: List of smoothing factors to try
            
        Returns:
            Tuple of (smoothed_data, ema_results_dict)
        """
        if alphas is None:
            alphas = [0.05, 0.1, 0.2, 0.3]  # Multiple smoothing levels
        
        timesteps, features = data.shape
        ema_results = {}
        
        # Apply EMA with different alpha values
        for alpha in alphas:
            self.alpha = alpha
            self.reset()
            ema_results[f'alpha_{alpha}'] = self.apply_ema(data)
        
        # Combine using weighted average based on data characteristics
        # More weight to smoother versions for stable periods, less weight for active periods
        activity = np.linalg.norm(data, axis=1)
        activity_normalized = (activity - activity.min()) / (activity.max() - activity.min() + 1e-8)
        
        # Weight factors: smoother versions get more weight during stable periods
        weights = np.zeros((len(alphas), timesteps))
        for i, alpha in enumerate(alphas):
            # Smoother versions (lower alpha) get more weight during stable periods
            smoothness_factor = 1.0 / (alpha + 0.01)
            weights[i] = smoothness_factor * (1 - activity_normalized)
        
        # Normalize weights
        weights = weights / (weights.sum(axis=0) + 1e-8)
        
        # Combine weighted results
        combined = np.zeros_like(data)
        for i, alpha in enumerate(alphas):
            combined += weights[i:i+1].T * ema_results[f'alpha_{alpha}']
        
        ema_results['combined'] = combined
        return combined, ema_results

def preprocess_episode(hdf5_path: str, output_path: str = None, 
                      method: str = 'adaptive', alpha: float = 0.1,
                      save_plots: bool = True, plot_dir: str = None) -> dict:
    """
    Preprocess an episode using EMA smoothing.
    
    Args:
        hdf5_path: Path to input HDF5 file
        output_path: Path to save preprocessed data (optional)
        method: EMA method ('standard', 'adaptive', 'multi_scale')
        alpha: Smoothing factor for standard EMA
        save_plots: Whether to save comparison plots
        plot_dir: Directory to save plots
        
    Returns:
        Dictionary containing preprocessed data and metadata
    """
    
    print(f"Preprocessing episode: {hdf5_path}")
    
    with h5py.File(hdf5_path, 'r') as f:
        # Load original data
        actions = f['action'][:]
        base_actions = f['base_action'][:]
        
        print(f"Original data shape: actions {actions.shape}, base_actions {base_actions.shape}")
    
    # Initialize preprocessor
    preprocessor = EMAPreprocessor(alpha=alpha)
    
    # Apply preprocessing based on method
    if method == 'standard':
        print("Applying standard EMA...")
        smoothed_actions = preprocessor.apply_ema(actions)
        preprocessor.reset()
        smoothed_base_actions = preprocessor.apply_ema(base_actions)
        
    elif method == 'adaptive':
        print("Applying adaptive EMA...")
        smoothed_actions = preprocessor.apply_adaptive_ema(actions)
        preprocessor.reset()
        smoothed_base_actions = preprocessor.apply_adaptive_ema(base_actions)
        
    elif method == 'multi_scale':
        print("Applying multi-scale EMA...")
        smoothed_actions, action_results = preprocessor.apply_multi_scale_ema(actions)
        preprocessor.reset()
        smoothed_base_actions, base_action_results = preprocessor.apply_multi_scale_ema(base_actions)
        
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Calculate preprocessing statistics
    stats = {
        'original_std': np.std(actions),
        'smoothed_std': np.std(smoothed_actions),
        'noise_reduction': (np.std(actions) - np.std(smoothed_actions)) / np.std(actions) * 100,
        'method': method,
        'alpha': alpha
    }
    
    print(f"Preprocessing complete!")
    print(f"Noise reduction: {stats['noise_reduction']:.1f}%")
    
    # Save preprocessed data if output path specified
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(exist_ok=True)
        
        with h5py.File(output_path, 'w') as f:
            f.create_dataset('action', data=smoothed_actions)
            f.create_dataset('base_action', data=smoothed_base_actions)
            f.create_dataset('original_action', data=actions)
            f.create_dataset('original_base_action', data=base_actions)
            
            # Add metadata
            f.attrs['preprocessing_method'] = method
            f.attrs['alpha'] = alpha
            f.attrs['noise_reduction_percent'] = stats['noise_reduction']
            f.attrs['original_file'] = hdf5_path
            
        print(f"Saved preprocessed data to: {output_path}")
    
    # Create comparison plots
    if save_plots:
        create_comparison_plots(actions, smoothed_actions, base_actions, 
                              smoothed_base_actions, hdf5_path, plot_dir, method)
    
    return {
        'original_actions': actions,
        'smoothed_actions': smoothed_actions,
        'original_base_actions': base_actions,
        'smoothed_base_actions': smoothed_base_actions,
        'stats': stats
    }

def create_comparison_plots(orig_actions, smooth_actions, orig_base, smooth_base,
                           hdf5_path, plot_dir, method):
    """Create comparison plots between original and smoothed data."""
    
    # Set up plotting
    plt.style.use('seaborn-v0_8')
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'EMA Preprocessing Comparison: {Path(hdf5_path).name}\nMethod: {method}', 
                fontsize=16, fontweight='bold')
    
    # Plot 1: Actions comparison (first few dimensions)
    ax1 = axes[0, 0]
    for i in range(min(3, orig_actions.shape[1])):
        ax1.plot(orig_actions[:, i], alpha=0.6, label=f'Original Action {i+1}', linewidth=1)
        ax1.plot(smooth_actions[:, i], alpha=0.9, label=f'Smoothed Action {i+1}', linewidth=2)
    ax1.set_title('Actions: Original vs Smoothed (First 3 Dimensions)')
    ax1.set_xlabel('Timestep')
    ax1.set_ylabel('Action Value')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Base actions comparison
    ax2 = axes[0, 1]
    for i in range(orig_base.shape[1]):
        ax2.plot(orig_base[:, i], alpha=0.6, label=f'Original Base Action {i+1}', linewidth=1)
        ax2.plot(smooth_base[:, i], alpha=0.9, label=f'Smoothed Base Action {i+1}', linewidth=2)
    ax2.set_title('Base Actions: Original vs Smoothed')
    ax2.set_xlabel('Timestep')
    ax2.set_ylabel('Base Action Value')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Magnitude comparison
    ax3 = axes[1, 0]
    orig_mag = np.linalg.norm(orig_actions, axis=1)
    smooth_mag = np.linalg.norm(smooth_actions, axis=1)
    ax3.plot(orig_mag, alpha=0.6, label='Original Magnitude', linewidth=1)
    ax3.plot(smooth_mag, alpha=0.9, label='Smoothed Magnitude', linewidth=2)
    ax3.set_title('Action Magnitude: Original vs Smoothed')
    ax3.set_xlabel('Timestep')
    ax3.set_ylabel('L2 Norm')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Noise reduction visualization
    ax4 = axes[1, 1]
    noise = orig_actions - smooth_actions
    ax4.hist(noise.flatten(), bins=50, alpha=0.7, color='red', edgecolor='black')
    ax4.set_title('Noise Removed by EMA')
    ax4.set_xlabel('Noise Value')
    ax4.set_ylabel('Frequency')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save or show
    if plot_dir:
        plot_dir = Path(plot_dir)
        plot_dir.mkdir(exist_ok=True)
        plot_path = plot_dir / f"{Path(hdf5_path).stem}_ema_comparison.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Saved comparison plot to: {plot_path}")
    else:
        plt.show()

def main():
    parser = argparse.ArgumentParser(description='EMA preprocessing for robot action data')
    parser.add_argument('hdf5_file', help='Path to input HDF5 file')
    parser.add_argument('--output', help='Output path for preprocessed data')
    parser.add_argument('--method', choices=['standard', 'adaptive', 'multi_scale'], 
                       default='adaptive', help='EMA method to use')
    parser.add_argument('--alpha', type=float, default=0.1, 
                       help='Smoothing factor (0 < alpha < 1)')
    parser.add_argument('--plot-dir', help='Directory to save comparison plots')
    parser.add_argument('--no-plots', action='store_true', help='Skip plotting')
    
    args = parser.parse_args()
    
    # Validate alpha
    if not 0 < args.alpha < 1:
        print("Error: alpha must be between 0 and 1")
        return
    
    try:
        # Run preprocessing
        result = preprocess_episode(
            hdf5_path=args.hdf5_file,
            output_path=args.output,
            method=args.method,
            alpha=args.alpha,
            save_plots=not args.no_plots,
            plot_dir=args.plot_dir
        )
        
        print("\nPreprocessing Summary:")
        print(f"Method: {result['stats']['method']}")
        print(f"Alpha: {result['stats']['alpha']}")
        print(f"Noise reduction: {result['stats']['noise_reduction']:.1f}%")
        
    except Exception as e:
        print(f"Error during preprocessing: {e}")
        return

if __name__ == "__main__":
    main()
