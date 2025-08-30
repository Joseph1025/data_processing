import h5py
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

def visualize_episode_actions(hdf5_path, args=None, save_dir=None):
    """
    Visualize actions and base_actions from an HDF5 episode file.
    Shows one action per subplot for better individual analysis.
    
    Args:
        hdf5_path (str): Path to the HDF5 file
    """
    
    with h5py.File(hdf5_path, 'r') as f:
        # Load the data
        actions = f['action'][:]
        base_actions = f['base_action'][:]
        
        # Get dimensions
        timesteps, action_dim = actions.shape
        _, base_action_dim = base_actions.shape
        
        print(f"Episode length: {timesteps} timesteps")
        print(f"Action dimensions: {action_dim}")
        print(f"Base action dimensions: {base_action_dim}")
        
        # Calculate subplot layout
        if action_dim <= 4:
            rows, cols = 2, 2
        elif action_dim <= 6:
            rows, cols = 2, 3
        elif action_dim <= 9:
            rows, cols = 3, 3
        elif action_dim <= 12:
            rows, cols = 3, 4
        elif action_dim <= 16:
            rows, cols = 4, 4
        else:
            rows, cols = 5, 4
        
        # Create figure with subplots for each action
        fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 3*rows))
        fig.suptitle(f'Episode Actions - One Per Subplot\n{Path(hdf5_path).name}', 
                    fontsize=14, fontweight='bold', y=0.98)
        
        # Flatten axes array for easier indexing
        if action_dim == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes
        else:
            axes = axes.flatten()
        
        # Plot each action in its own subplot
        for i in range(action_dim):
            ax = axes[i]
            ax.plot(actions[:, i], linewidth=1.5, alpha=0.8)
            ax.set_title(f'Action {i+1}', fontsize=10, fontweight='bold')
            ax.set_xlabel('Timestep')
            ax.set_ylabel('Value')
            ax.grid(True, alpha=0.3)
            
            # Set y-axis limits to show variation clearly
            action_data = actions[:, i]
            if np.std(action_data) > 0:
                y_range = np.max(action_data) - np.min(action_data)
                y_margin = y_range * 0.1
                ax.set_ylim(np.min(action_data) - y_margin, np.max(action_data) + y_margin)
        
        # Hide unused subplots
        for i in range(action_dim, len(axes)):
            axes[i].axis('off')
        
        # Adjust layout
        plt.subplots_adjust(left=0.05, right=0.95, top=0.92, bottom=0.05, wspace=0.3, hspace=0.4)
        
        # Save or show the plots
        if save_dir:
            main_plot_path = save_dir / f"{Path(hdf5_path).stem}_main_plots.png"
            plt.savefig(main_plot_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
            print(f"Saved main plots to: {main_plot_path}")
        else:
            plt.show()

if __name__ == "__main__":
    import argparse
    import sys
    
    # Set up command line argument parsing
    parser = argparse.ArgumentParser(description='Visualize actions and base_actions from HDF5 episode files')
    parser.add_argument('hdf5_file', help='Path to the HDF5 file to visualize')
    parser.add_argument('--save', help='Save plots to specified directory')
    
    args = parser.parse_args()
    
    # Check if file exists
    if not Path(args.hdf5_file).exists():
        print(f"Error: File not found: {args.hdf5_file}")
        sys.exit(1)
    
    try:
        print(f"Visualizing episode: {args.hdf5_file}")
        
        # Set save directory if specified
        save_dir = Path(args.save) if args.save else None
        
        visualize_episode_actions(args.hdf5_file, args, save_dir)
        
        # Create save directory if specified
        if args.save:
            save_dir = Path(args.save)
            save_dir.mkdir(exist_ok=True)
            print(f"Saving plots to: {save_dir}")
            
    except Exception as e:
        print(f"Error processing file: {e}")
        sys.exit(1)
