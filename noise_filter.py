import h5py
import numpy as np
from pathlib import Path
import argparse
from typing import Tuple, Optional, Dict
from scipy.signal import savgol_filter, medfilt
from scipy.interpolate import interp1d
from scipy import stats as scipy_stats
from scipy.stats import zscore

class AggressiveNoiseFilter:
    """
    Improved aggressive noise filtering strategy that:
    1. Detects global outliers and local spikes
    2. Marks them for smooth interpolation
    3. Fills removed noise with smooth, interpolated values
    4. Applies final smoothing for consistency
    
    This approach maintains motion continuity while removing noise.
    """
    
    def __init__(self, sigma_threshold: float = 3.0, 
                 percentile_range: Tuple[float, float] = (1.0, 99.0),
                 median_kernel_size: int = 5,
                 final_smoothing: str = 'savgol',
                 savgol_window: int = 11,
                 savgol_polyorder: int = 2,
                 ema_alpha: float = 0.1,
                 interpolation_method: str = 'cubic',
                 # Aggressive jerk-based detection parameters
                 enable_jerk_detection: bool = True,
                 jerk_threshold: float = 100.0,
                 gradient_threshold: float = 10.0,
                 zscore_threshold: float = 3.0,
                 dt: float = 0.02):
        """
        Initialize improved aggressive noise filter.
        
        Args:
            sigma_threshold: Number of standard deviations for outlier detection
            percentile_range: (lower, upper) percentiles for alternative detection
            median_kernel_size: Kernel size for spike detection (must be odd)
            final_smoothing: 'savgol', 'ema', or 'none'
            savgol_window: Window length for Savitzky-Golay filter
            savgol_polyorder: Polynomial order for Savitzky-Golay filter
            ema_alpha: Smoothing factor for EMA
            interpolation_method: 'linear', 'cubic', or 'spline'
            enable_jerk_detection: Enable aggressive jerk-based detection
            jerk_threshold: Threshold for jerk detection (rad/s³)
            gradient_threshold: Threshold for gradient detection (rad/s)
            zscore_threshold: Z-score threshold for outlier detection
            dt: Time step for derivative calculations
        """
        self.sigma_threshold = sigma_threshold
        self.percentile_range = percentile_range
        self.median_kernel_size = median_kernel_size
        self.smoothing_method = final_smoothing
        self.savgol_window = savgol_window
        self.savgol_polyorder = savgol_polyorder
        self.ema_alpha = ema_alpha
        self.interpolation_method = interpolation_method
        
        # Aggressive jerk-based detection parameters
        self.enable_jerk_detection = enable_jerk_detection
        self.jerk_threshold = jerk_threshold
        self.gradient_threshold = gradient_threshold
        self.zscore_threshold = zscore_threshold
        self.dt = dt
        
        # Ensure median kernel size is odd
        if self.median_kernel_size % 2 == 0:
            self.median_kernel_size += 1
            print(f"Adjusted median kernel size to {self.median_kernel_size} (must be odd)")
        
        # Ensure Savitzky-Golay window is odd
        if self.savgol_window % 2 == 0:
            self.savgol_window += 1
            print(f"Adjusted Savitzky-Golay window to {self.savgol_window} (must be odd)")
    
    def detect_global_outliers(self, data: np.ndarray, method: str = 'sigma') -> Tuple[np.ndarray, Dict]:
        """
        Detect global outliers without removing them.
        
        Args:
            data: Input data of shape (timesteps, features)
            method: 'sigma' for ±3σ detection, 'percentile' for percentile-based detection
            
        Returns:
            Tuple of (outlier_mask, detection_stats)
        """
        if data.ndim != 2:
            raise ValueError("Data must be 2D with shape (timesteps, features)")
        
        timesteps, features = data.shape
        outlier_mask = np.zeros_like(data, dtype=bool)
        stats_dict = {
            'method': method,
            'outliers_detected': 0,
            'detection_thresholds': {}
        }
        
        if method == 'sigma':
            # ±3σ detection per feature
            for i in range(features):
                mean_val = np.mean(data[:, i])
                std_val = np.std(data[:, i])
                
                lower_bound = mean_val - self.sigma_threshold * std_val
                upper_bound = mean_val + self.sigma_threshold * std_val
                
                # Mark outliers
                feature_outliers = (data[:, i] < lower_bound) | (data[:, i] > upper_bound)
                outlier_mask[:, i] = feature_outliers
                
                outliers_count = np.sum(feature_outliers)
                stats_dict['outliers_detected'] += outliers_count
                
                stats_dict['detection_thresholds'][f'feature_{i}'] = {
                    'mean': mean_val,
                    'std': std_val,
                    'lower_bound': lower_bound,
                    'upper_bound': upper_bound,
                    'outliers_count': outliers_count
                }
        
        elif method == 'percentile':
            # Percentile-based detection per feature
            for i in range(features):
                lower_percentile = np.percentile(data[:, i], self.percentile_range[0])
                upper_percentile = np.percentile(data[:, i], self.percentile_range[1])
                
                # Mark outliers
                feature_outliers = (data[:, i] < lower_percentile) | (data[:, i] > upper_percentile)
                outlier_mask[:, i] = feature_outliers
                
                outliers_count = np.sum(feature_outliers)
                stats_dict['outliers_detected'] += outliers_count
                
                stats_dict['detection_thresholds'][f'feature_{i}'] = {
                    'lower_percentile': lower_percentile,
                    'upper_percentile': upper_percentile,
                    'outliers_count': outliers_count
                }
        
        return outlier_mask, stats_dict
    
    def detect_local_spikes(self, data: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Detect local spikes using median-based analysis.
        
        Args:
            data: Input data of shape (timesteps, features)
            
        Returns:
            Tuple of (spike_mask, detection_stats)
        """
        if data.ndim != 2:
            raise ValueError("Data must be 2D with shape (timesteps, features)")
        
        timesteps, features = data.shape
        spike_mask = np.zeros_like(data, dtype=bool)
        stats_dict = {
            'kernel_size': self.median_kernel_size,
            'spikes_detected': 0
        }
        
        # Detect spikes in each feature
        for i in range(features):
            try:
                # Calculate local median
                local_median = medfilt(data[:, i], kernel_size=self.median_kernel_size)
                
                # Detect significant deviations from local median
                deviations = np.abs(data[:, i] - local_median)
                spike_threshold = np.std(data[:, i]) * 0.5  # Adaptive threshold
                
                # Mark spikes
                feature_spikes = deviations > spike_threshold
                spike_mask[:, i] = feature_spikes
                
                spikes_count = np.sum(feature_spikes)
                stats_dict['spikes_detected'] += spikes_count
                
            except Exception as e:
                print(f"Warning: Could not detect spikes in feature {i}: {e}")
        
        return spike_mask, stats_dict
    
    def calculate_jerk(self, data: np.ndarray) -> np.ndarray:
        """
        Calculate jerk (third derivative) of the data.
        
        Args:
            data: Input data of shape (timesteps, features)
            
        Returns:
            jerk: Jerk values of shape (timesteps, features)
        """
        if data.shape[0] < 4:
            return np.array([]).reshape(0, data.shape[1])
        
        # First derivative (velocity)
        velocity = np.gradient(data, self.dt, axis=0)
        
        # Second derivative (acceleration)
        acceleration = np.gradient(velocity, self.dt, axis=0)
        
        # Third derivative (jerk)
        jerk = np.gradient(acceleration, self.dt, axis=0)
        
        return jerk
    
    def detect_aggressive_outliers(self, data: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Detect aggressive outliers using jerk, gradient, and z-score methods.
        
        Args:
            data: Input data of shape (timesteps, features)
            
        Returns:
            Tuple of (aggressive_outlier_mask, detection_stats)
        """
        if data.ndim != 2:
            raise ValueError("Data must be 2D with shape (timesteps, features)")
        
        timesteps, features = data.shape
        aggressive_mask = np.zeros_like(data, dtype=bool)
        stats_dict = {
            'jerk_outliers': 0,
            'gradient_outliers': 0,
            'zscore_outliers': 0,
            'global_frame_outliers': 0
        }
        
        if not self.enable_jerk_detection:
            return aggressive_mask, stats_dict
        
        # 1. Jerk-based detection (global frame analysis)
        jerky_frame_indices = []
        jerk = self.calculate_jerk(data)
        if jerk.shape[0] > 0:
            # Find frames where ANY action exceeds jerk threshold
            max_jerk_per_frame = np.max(np.abs(jerk), axis=1)
            jerky_frame_indices = np.where(max_jerk_per_frame > self.jerk_threshold)[0].tolist()
            
            # Mark entire frames as outliers
            for frame_idx in jerky_frame_indices:
                aggressive_mask[frame_idx, :] = True
            
            stats_dict['jerk_outliers'] = len(jerky_frame_indices)
            stats_dict['global_frame_outliers'] += len(jerky_frame_indices)
        
        # 2. Gradient-based detection (global frame analysis)
        gradients = np.gradient(data, self.dt, axis=0)
        max_gradient_per_frame = np.max(np.abs(gradients), axis=1)
        gradient_frame_indices = np.where(max_gradient_per_frame > self.gradient_threshold)[0].tolist()
        
        # Mark entire frames as outliers
        for frame_idx in gradient_frame_indices:
            aggressive_mask[frame_idx, :] = True
        
        stats_dict['gradient_outliers'] = len(gradient_frame_indices)
        stats_dict['global_frame_outliers'] += len(gradient_frame_indices) - len(set(jerky_frame_indices) & set(gradient_frame_indices))
        
        # 3. Z-score based detection (per-feature, but more aggressive)
        for i in range(features):
            feature_data = data[:, i]
            z_scores = np.abs(zscore(feature_data))
            zscore_outliers = np.where(z_scores > self.zscore_threshold)[0]
            
            # Mark individual feature outliers
            aggressive_mask[zscore_outliers, i] = True
            stats_dict['zscore_outliers'] += len(zscore_outliers)
        
        return aggressive_mask, stats_dict
    
    def smooth_interpolate_outliers(self, data: np.ndarray, outlier_mask: np.ndarray, 
                                  spike_mask: np.ndarray, aggressive_mask: np.ndarray = None) -> Tuple[np.ndarray, Dict]:
        """
        Fill detected outliers and spikes with smooth interpolated values.
        
        Args:
            data: Input data of shape (timesteps, features)
            outlier_mask: Boolean mask of global outliers
            spike_mask: Boolean mask of local spikes
            aggressive_mask: Boolean mask of aggressive jerk/gradient outliers
            
        Returns:
            Tuple of (interpolated_data, interpolation_stats)
        """
        if data.ndim != 2:
            raise ValueError("Data must be 2D with shape (timesteps, features)")
        
        timesteps, features = data.shape
        interpolated = data.copy()
        stats_dict = {
            'interpolation_method': self.interpolation_method,
            'total_points_filled': 0,
            'features_processed': 0
        }
        
        # Combine outlier, spike, and aggressive masks
        combined_mask = outlier_mask | spike_mask
        if aggressive_mask is not None:
            combined_mask = combined_mask | aggressive_mask
        
        # Process each feature
        for i in range(features):
            feature_mask = combined_mask[:, i]
            points_to_fill = np.sum(feature_mask)
            
            if points_to_fill == 0:
                continue  # No interpolation needed
            
            try:
                # Get valid (non-outlier) indices
                valid_indices = np.where(~feature_mask)[0]
                invalid_indices = np.where(feature_mask)[0]
                
                if len(valid_indices) < 2:
                    print(f"Warning: Feature {i} has too few valid points for interpolation")
                    continue
                
                # Get valid values
                valid_values = data[valid_indices, i]
                
                # Create interpolation function
                if self.interpolation_method == 'linear':
                    interp_func = interp1d(valid_indices, valid_values, 
                                          kind='linear', bounds_error=False, fill_value='extrapolate')
                elif self.interpolation_method == 'cubic':
                    interp_func = interp1d(valid_indices, valid_values, 
                                          kind='cubic', bounds_error=False, fill_value='extrapolate')
                elif self.interpolation_method == 'spline':
                    # Use more robust spline interpolation
                    from scipy.interpolate import UnivariateSpline
                    try:
                        spline = UnivariateSpline(valid_indices, valid_values, s=len(valid_indices))
                        interp_func = spline
                    except:
                        # Fallback to cubic if spline fails
                        interp_func = interp1d(valid_indices, valid_values, 
                                              kind='cubic', bounds_error=False, fill_value='extrapolate')
                else:
                    raise ValueError(f"Unknown interpolation method: {self.interpolation_method}")
                
                # Interpolate values for outlier/spike positions
                interpolated_values = interp_func(invalid_indices)
                
                # Fill the outliers/spikes with interpolated values
                interpolated[invalid_indices, i] = interpolated_values
                
                stats_dict['total_points_filled'] += points_to_fill
                stats_dict['features_processed'] += 1
                
            except Exception as e:
                print(f"Warning: Could not interpolate feature {i}: {e}")
                # Keep original values if interpolation fails
        
        return interpolated, stats_dict
    
    def final_smoothing(self, data: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Apply final smoothing step.
        
        Args:
            data: Input data of shape (timesteps, features)
            
        Returns:
            Tuple of (smoothed_data, smoothing_stats)
        """
        if data.ndim != 2:
            raise ValueError("Data must be 2D with shape (timesteps, features)")
        
        timesteps, features = data.shape
        smoothed = np.zeros_like(data)
        stats_dict = {
            'method': self.smoothing_method,
            'parameters': {}
        }
        
        if self.smoothing_method == 'savgol':
            # Savitzky-Golay smoothing
            for i in range(features):
                try:
                    smoothed[:, i] = savgol_filter(
                        data[:, i],
                        window_length=self.savgol_window,
                        polyorder=self.savgol_polyorder,
                        mode='nearest'
                    )
                except Exception as e:
                    print(f"Warning: Could not apply Savitzky-Golay filter to feature {i}: {e}")
                    smoothed[:, i] = data[:, i]
            
            stats_dict['parameters'] = {
                'window_length': self.savgol_window,
                'polyorder': self.savgol_polyorder
            }
        
        elif self.smoothing_method == 'ema':
            # Exponential Moving Average smoothing
            for i in range(features):
                ema_values = np.zeros(timesteps)
                ema_values[0] = data[0, i]
                
                for t in range(1, timesteps):
                    ema_values[t] = self.ema_alpha * data[t, i] + (1 - self.ema_alpha) * ema_values[t-1]
                
                smoothed[:, i] = ema_values
            
            stats_dict['parameters'] = {
                'alpha': self.ema_alpha
            }
        
        elif self.smoothing_method == 'none':
            # No final smoothing
            smoothed = data.copy()
        
        else:
            raise ValueError(f"Unknown smoothing method: {self.smoothing_method}")
        
        return smoothed, stats_dict
    
    def apply_improved_filtering(self, data: np.ndarray, 
                                outlier_method: str = 'sigma') -> Tuple[np.ndarray, Dict]:
        """
        Apply the complete improved filtering pipeline.
        
        Args:
            data: Input data of shape (timesteps, features)
            outlier_method: Method for outlier detection ('sigma' or 'percentile')
            
        Returns:
            Tuple of (filtered_data, complete_stats)
        """
        print("Step 1: Detecting global outliers...")
        outlier_mask, outlier_stats = self.detect_global_outliers(data, outlier_method)
        
        print("Step 2: Detecting local spikes...")
        spike_mask, spike_stats = self.detect_local_spikes(data)
        
        print("Step 3: Detecting aggressive jerk/gradient outliers...")
        aggressive_mask, aggressive_stats = self.detect_aggressive_outliers(data)
        
        print("Step 4: Smooth interpolation of detected noise...")
        interpolated_data, interpolation_stats = self.smooth_interpolate_outliers(
            data, outlier_mask, spike_mask, aggressive_mask)
        
        print("Step 5: Final smoothing...")
        try:
            final_smoothed_data, smoothing_stats = self.final_smoothing(interpolated_data)
        except Exception as e:
            print(f"Error in final smoothing: {e}")
            print(f"Final smoothing method: {self.smoothing_method}")
            raise
        
        # Combine all statistics
        complete_stats = {
            'outlier_detection': outlier_stats,
            'spike_detection': spike_stats,
            'aggressive_detection': aggressive_stats,
            'interpolation': interpolation_stats,
            'smoothing': smoothing_stats,
            'total_noise_reduction': (np.std(data) - np.std(final_smoothed_data)) / np.std(data) * 100
        }
        
        return final_smoothed_data, complete_stats

def preprocess_with_improved_filter(hdf5_path: str, output_path: str = None,
                                   sigma_threshold: float = 3.0,
                                   percentile_range: Tuple[float, float] = (1.0, 99.0),
                                   median_kernel_size: int = 5,
                                   final_smoothing: str = 'savgol',
                                   savgol_window: int = 11,
                                   savgol_polyorder: int = 2,
                                   ema_alpha: float = 0.1,
                                   outlier_method: str = 'sigma',
                                   interpolation_method: str = 'cubic',
                                   # Aggressive detection parameters
                                   enable_jerk_detection: bool = True,
                                   jerk_threshold: float = 100.0,
                                   gradient_threshold: float = 10.0,
                                   zscore_threshold: float = 3.0,
                                   dt: float = 0.02) -> dict:
    """
    Preprocess an episode using improved aggressive noise filtering.
    Applies different filtering strategies for:
    - Left arm (actions 0-5): Aggressive jerk-based filtering
    - Left gripper (action 6): Minimal filtering (preserve discrete states)
    - Right arm (actions 7-12): Moderate jerk-based filtering  
    - Right gripper (action 13): Minimal filtering (preserve discrete states)
    
    Args:
        hdf5_path: Path to input HDF5 file
        output_path: Path to save preprocessed data (optional)
        sigma_threshold: Sigma threshold for outlier detection
        percentile_range: Percentile range for alternative outlier detection
        median_kernel_size: Kernel size for spike detection
        final_smoothing: Final smoothing method
        savgol_window: Window length for Savitzky-Golay filter
        savgol_polyorder: Polynomial order for Savitzky-Golay filter
        ema_alpha: Alpha for EMA smoothing
        outlier_method: Method for outlier detection
        interpolation_method: Method for filling removed noise
        enable_jerk_detection: Enable aggressive jerk-based detection
        jerk_threshold: Threshold for jerk detection (rad/s³)
        gradient_threshold: Threshold for gradient detection (rad/s)
        zscore_threshold: Z-score threshold for outlier detection
        dt: Time step for derivative calculations
        
    Returns:l
        Dictionary containing preprocessed data and metadata
    """
    
    print(f"Preprocessing episode with improved noise filtering: {hdf5_path}")
    
    with h5py.File(hdf5_path, 'r') as f:
        # Load original data
        actions = f['action'][:]
        base_actions = f['base_action'][:]
        
        print(f"Original data shape: actions {actions.shape}, base_actions {base_actions.shape}")
    
    # Separate left arm (actions 0-5), right arm (actions 7-12), and grippers (actions 6, 13)
    left_arm_actions = actions[:, :6] if actions.shape[1] >= 6 else actions
    left_gripper = actions[:, 6:7] if actions.shape[1] >= 7 else np.array([]).reshape(actions.shape[0], 0)
    right_arm_actions = actions[:, 7:13] if actions.shape[1] >= 13 else actions[:, 7:] if actions.shape[1] > 7 else np.array([]).reshape(actions.shape[0], 0)
    right_gripper = actions[:, 13:14] if actions.shape[1] >= 14 else np.array([]).reshape(actions.shape[0], 0)
    
    print(f"Left arm actions: {left_arm_actions.shape}")
    print(f"Left gripper: {left_gripper.shape}")
    print(f"Right arm actions: {right_arm_actions.shape}")
    print(f"Right gripper: {right_gripper.shape}")
    
    # Initialize filters with different parameters for left arm, right arm, and grippers
    # Left arm (actions 0-5): More aggressive filtering (higher noise, continuous movement)
    left_arm_filter = AggressiveNoiseFilter(
        sigma_threshold=sigma_threshold,
        percentile_range=percentile_range,
        median_kernel_size=median_kernel_size,
        final_smoothing=final_smoothing,
        savgol_window=savgol_window,
        savgol_polyorder=savgol_polyorder,
        ema_alpha=ema_alpha,
        interpolation_method=interpolation_method,
        enable_jerk_detection=enable_jerk_detection,
        jerk_threshold=jerk_threshold,
        gradient_threshold=gradient_threshold,
        zscore_threshold=zscore_threshold,
        dt=dt
    )
    
    # Right arm (actions 7-12): Less aggressive filtering (preserve more variation, occasional spikes)
    right_arm_filter = AggressiveNoiseFilter(
        sigma_threshold=sigma_threshold * 1.5,  # More tolerant of outliers
        percentile_range=(0.5, 99.5),  # Wider percentile range
        median_kernel_size=max(3, median_kernel_size - 2),  # Smaller kernel for spike detection
        final_smoothing='ema' if final_smoothing == 'savgol' else final_smoothing,  # Gentler smoothing
        savgol_window=max(5, savgol_window - 4) if final_smoothing == 'savgol' else savgol_window,
        savgol_polyorder=savgol_polyorder,
        ema_alpha=0.2,  # Higher alpha to preserve more variation
        interpolation_method='linear',  # Simpler interpolation to preserve spikes
        enable_jerk_detection=enable_jerk_detection,
        jerk_threshold=jerk_threshold * 1.5,  # Less aggressive jerk detection
        gradient_threshold=gradient_threshold * 1.5,  # Less aggressive gradient detection
        zscore_threshold=zscore_threshold * 1.2,  # Less aggressive z-score detection
        dt=dt
    )
    
    # Gripper filter: Minimal smoothing (preserve discrete open/close states)
    gripper_filter = AggressiveNoiseFilter(
        sigma_threshold=4.0,              # Very tolerant of outliers
        percentile_range=(0.1, 99.9),    # Very wide percentile range
        median_kernel_size=3,             # Small kernel for minimal spike detection
        final_smoothing='none',           # No final smoothing to preserve sharp transitions
        savgol_window=5,
        savgol_polyorder=1,
        ema_alpha=0.3,
        interpolation_method='linear',    # Simple linear interpolation
        enable_jerk_detection=False,      # No jerk detection for discrete states
        jerk_threshold=jerk_threshold,
        gradient_threshold=gradient_threshold,
        zscore_threshold=4.0,             # Very conservative z-score threshold
        dt=dt
    )
    
    # Apply filtering to left arm actions
    print("Processing left arm actions (0-5)...")
    filtered_left_arm, left_arm_stats = left_arm_filter.apply_improved_filtering(left_arm_actions, outlier_method)
    
    # Apply filtering to right arm actions (if they exist)
    if right_arm_actions.shape[1] > 0:
        print("Processing right arm actions (7-12)...")
        filtered_right_arm, right_arm_stats = right_arm_filter.apply_improved_filtering(right_arm_actions, outlier_method)
    else:
        filtered_right_arm = np.array([]).reshape(actions.shape[0], 0)
        right_arm_stats = {'total_noise_reduction': 0, 'outlier_detection': {'outliers_detected': 0}, 
                          'spike_detection': {'spikes_detected': 0}, 'interpolation': {'total_points_filled': 0},
                          'aggressive_detection': {'jerk_outliers': 0, 'gradient_outliers': 0, 'zscore_outliers': 0}}
    
    # Apply minimal filtering to left gripper (if it exists)
    if left_gripper.shape[1] > 0:
        print("Processing left gripper (action 6)...")
        filtered_left_gripper, left_gripper_stats = gripper_filter.apply_improved_filtering(left_gripper, outlier_method)
    else:
        filtered_left_gripper = np.array([]).reshape(actions.shape[0], 0)
        left_gripper_stats = {'total_noise_reduction': 0, 'outlier_detection': {'outliers_detected': 0}, 
                             'spike_detection': {'spikes_detected': 0}, 'interpolation': {'total_points_filled': 0},
                             'aggressive_detection': {'jerk_outliers': 0, 'gradient_outliers': 0, 'zscore_outliers': 0}}
    
    # Apply minimal filtering to right gripper (if it exists)
    if right_gripper.shape[1] > 0:
        print("Processing right gripper (action 13)...")
        filtered_right_gripper, right_gripper_stats = gripper_filter.apply_improved_filtering(right_gripper, outlier_method)
    else:
        filtered_right_gripper = np.array([]).reshape(actions.shape[0], 0)
        right_gripper_stats = {'total_noise_reduction': 0, 'outlier_detection': {'outliers_detected': 0}, 
                              'spike_detection': {'spikes_detected': 0}, 'interpolation': {'total_points_filled': 0},
                              'aggressive_detection': {'jerk_outliers': 0, 'gradient_outliers': 0, 'zscore_outliers': 0}}
    
    # Apply filtering to base actions
    print("Processing base actions...")
    base_filter = AggressiveNoiseFilter(
        sigma_threshold=sigma_threshold,
        percentile_range=percentile_range,
        median_kernel_size=median_kernel_size,
        final_smoothing=final_smoothing,
        savgol_window=savgol_window,
        savgol_polyorder=savgol_polyorder,
        ema_alpha=ema_alpha,
        interpolation_method=interpolation_method,
        enable_jerk_detection=enable_jerk_detection,
        jerk_threshold=jerk_threshold,
        gradient_threshold=gradient_threshold,
        zscore_threshold=zscore_threshold,
        dt=dt
    )
    filtered_base_actions, base_action_stats = base_filter.apply_improved_filtering(base_actions, outlier_method)
    
    # Reconstruct the full filtered actions array in correct order
    action_components = [filtered_left_arm]  # Actions 0-5
    
    if left_gripper.shape[1] > 0:
        action_components.append(filtered_left_gripper)  # Action 6
    
    if right_arm_actions.shape[1] > 0:
        action_components.append(filtered_right_arm)  # Actions 7-12
    
    if right_gripper.shape[1] > 0:
        action_components.append(filtered_right_gripper)  # Action 13
    
    filtered_actions = np.hstack(action_components)
    
    # Calculate overall statistics
    overall_stats = {
        'left_arm': left_arm_stats,
        'left_gripper': left_gripper_stats,
        'right_arm': right_arm_stats,
        'right_gripper': right_gripper_stats,
        'base_actions': base_action_stats,
        'total_noise_reduction': (np.std(actions) - np.std(filtered_actions)) / np.std(actions) * 100
    }
    
    print(f"Preprocessing complete!")
    print(f"Total noise reduction: {overall_stats['total_noise_reduction']:.1f}%")
    print(f"Left arm outliers: {left_arm_stats['outlier_detection']['outliers_detected']}")
    print(f"Left gripper outliers: {left_gripper_stats['outlier_detection']['outliers_detected']}")
    print(f"Right arm outliers: {right_arm_stats['outlier_detection']['outliers_detected']}")
    print(f"Right gripper outliers: {right_gripper_stats['outlier_detection']['outliers_detected']}")
    print(f"Base action outliers: {base_action_stats['outlier_detection']['outliers_detected']}")
    print(f"Left arm spikes: {left_arm_stats['spike_detection']['spikes_detected']}")
    print(f"Left gripper spikes: {left_gripper_stats['spike_detection']['spikes_detected']}")
    print(f"Right arm spikes: {right_arm_stats['spike_detection']['spikes_detected']}")
    print(f"Right gripper spikes: {right_gripper_stats['spike_detection']['spikes_detected']}")
    print(f"Base action spikes: {base_action_stats['spike_detection']['spikes_detected']}")
    
    # Save preprocessed data if output path specified
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(exist_ok=True)
        
        # Copy all data from original file and replace actions with filtered versions
        with h5py.File(hdf5_path, 'r') as src_f, h5py.File(output_path, 'w') as dst_f:
            
            # Copy all attributes from source file
            for attr_name, attr_value in src_f.attrs.items():
                dst_f.attrs[attr_name] = attr_value
            
            # Function to recursively copy groups and datasets
            def copy_group(src_group, dst_group, exclude_keys=None):
                if exclude_keys is None:
                    exclude_keys = set()
                
                for key in src_group.keys():
                    if key in exclude_keys:
                        continue
                    
                    if isinstance(src_group[key], h5py.Group):
                        # Create group and recursively copy its contents
                        new_group = dst_group.create_group(key)
                        # Copy group attributes
                        for attr_name, attr_value in src_group[key].attrs.items():
                            new_group.attrs[attr_name] = attr_value
                        copy_group(src_group[key], new_group, exclude_keys)
                    else:
                        # Copy dataset
                        dataset = src_group[key]
                        new_dataset = dst_group.create_dataset(
                            key, 
                            data=dataset[()],
                            dtype=dataset.dtype,
                            chunks=dataset.chunks,
                            compression=dataset.compression
                        )
                        # Copy dataset attributes
                        for attr_name, attr_value in dataset.attrs.items():
                            new_dataset.attrs[attr_name] = attr_value
            
            # Copy all data except 'action' and 'base_action' which we'll replace
            copy_group(src_f, dst_f, exclude_keys={'action', 'base_action'})
            
            # Add filtered actions and base_actions (replace originals)
            dst_f.create_dataset('action', data=filtered_actions)
            dst_f.create_dataset('base_action', data=filtered_base_actions)
                
        print(f"Saved complete preprocessed data to: {output_path}")
        print(f"All original data preserved with filtered actions replaced")
    
    return {
        'original_actions': actions,
        'filtered_actions': filtered_actions,
        'original_base_actions': base_actions,
        'filtered_base_actions': filtered_base_actions,
        'stats': overall_stats
    }

def main():
    parser = argparse.ArgumentParser(description='Improved aggressive noise filtering for robot action data')
    parser.add_argument('hdf5_file', help='Path to input HDF5 file')
    parser.add_argument('--output', help='Output path for preprocessed data')
    parser.add_argument('--sigma-threshold', type=float, default=3.0,
                       help='Sigma threshold for outlier detection')
    parser.add_argument('--percentile-range', nargs=2, type=float, default=[1.0, 99.0],
                       help='Percentile range for outlier detection (lower upper)')
    parser.add_argument('--median-kernel', type=int, default=5,
                       help='Kernel size for spike detection (must be odd)')
    parser.add_argument('--final-smoothing', choices=['savgol', 'ema', 'none'], default='savgol',
                       help='Final smoothing method')
    parser.add_argument('--savgol-window', type=int, default=11,
                       help='Window length for Savitzky-Golay filter')
    parser.add_argument('--savgol-polyorder', type=int, default=2,
                       help='Polynomial order for Savitzky-Golay filter')
    parser.add_argument('--ema-alpha', type=float, default=0.1,
                       help='Alpha for EMA smoothing')
    parser.add_argument('--outlier-method', choices=['sigma', 'percentile'], default='sigma',
                       help='Method for outlier detection')
    parser.add_argument('--interpolation-method', choices=['linear', 'cubic', 'spline'], default='cubic',
                       help='Method for filling removed noise')
    # Aggressive detection parameters
    parser.add_argument('--enable-jerk-detection', action='store_true', default=True,
                       help='Enable aggressive jerk-based detection')
    parser.add_argument('--disable-jerk-detection', action='store_false', dest='enable_jerk_detection',
                       help='Disable aggressive jerk-based detection')
    parser.add_argument('--jerk-threshold', type=float, default=100.0,
                       help='Threshold for jerk detection (rad/s³)')
    parser.add_argument('--gradient-threshold', type=float, default=10.0,
                       help='Threshold for gradient detection (rad/s)')
    parser.add_argument('--zscore-threshold', type=float, default=3.0,
                       help='Z-score threshold for outlier detection')
    parser.add_argument('--dt', type=float, default=0.02,
                       help='Time step for derivative calculations')
    
    args = parser.parse_args()
    
    # Validate parameters
    if args.median_kernel % 2 == 0:
        print("Warning: Median kernel size should be odd for best results")
    
    if args.savgol_window % 2 == 0:
        print("Warning: Savitzky-Golay window should be odd for best results")
    
    if args.savgol_polyorder >= args.savgol_window:
        print("Error: Savitzky-Golay polyorder must be less than window length")
        return
    
    try:
        # Run preprocessing
        result = preprocess_with_improved_filter(
            hdf5_path=args.hdf5_file,
            output_path=args.output,
            sigma_threshold=args.sigma_threshold,
            percentile_range=tuple(args.percentile_range),
            median_kernel_size=args.median_kernel,
            final_smoothing=args.final_smoothing,
            savgol_window=args.savgol_window,
            savgol_polyorder=args.savgol_polyorder,
            ema_alpha=args.ema_alpha,
            outlier_method=args.outlier_method,
            interpolation_method=args.interpolation_method,
            enable_jerk_detection=args.enable_jerk_detection,
            jerk_threshold=args.jerk_threshold,
            gradient_threshold=args.gradient_threshold,
            zscore_threshold=args.zscore_threshold,
            dt=args.dt
        )
        
        print("\nImproved Filtering Summary:")
        print(f"Total noise reduction: {result['stats']['total_noise_reduction']:.1f}%")
        print(f"Left arm outliers: {result['stats']['left_arm']['outlier_detection']['outliers_detected']}")
        print(f"Left gripper outliers: {result['stats']['left_gripper']['outlier_detection']['outliers_detected']}")
        print(f"Right arm outliers: {result['stats']['right_arm']['outlier_detection']['outliers_detected']}")
        print(f"Right gripper outliers: {result['stats']['right_gripper']['outlier_detection']['outliers_detected']}")
        print(f"Base action outliers: {result['stats']['base_actions']['outlier_detection']['outliers_detected']}")
        print(f"Left arm spikes: {result['stats']['left_arm']['spike_detection']['spikes_detected']}")
        print(f"Left gripper spikes: {result['stats']['left_gripper']['spike_detection']['spikes_detected']}")
        print(f"Right arm spikes: {result['stats']['right_arm']['spike_detection']['spikes_detected']}")
        print(f"Right gripper spikes: {result['stats']['right_gripper']['spike_detection']['spikes_detected']}")
        print(f"Base action spikes: {result['stats']['base_actions']['spike_detection']['spikes_detected']}")
        
        # Aggressive detection stats
        if args.enable_jerk_detection:
            print(f"Left arm jerk outliers: {result['stats']['left_arm']['aggressive_detection']['jerk_outliers']}")
            print(f"Left gripper jerk outliers: {result['stats']['left_gripper']['aggressive_detection']['jerk_outliers']}")
            print(f"Right arm jerk outliers: {result['stats']['right_arm']['aggressive_detection']['jerk_outliers']}")
            print(f"Right gripper jerk outliers: {result['stats']['right_gripper']['aggressive_detection']['jerk_outliers']}")
            print(f"Base action jerk outliers: {result['stats']['base_actions']['aggressive_detection']['jerk_outliers']}")
            print(f"Left arm gradient outliers: {result['stats']['left_arm']['aggressive_detection']['gradient_outliers']}")
            print(f"Left gripper gradient outliers: {result['stats']['left_gripper']['aggressive_detection']['gradient_outliers']}")
            print(f"Right arm gradient outliers: {result['stats']['right_arm']['aggressive_detection']['gradient_outliers']}")
            print(f"Right gripper gradient outliers: {result['stats']['right_gripper']['aggressive_detection']['gradient_outliers']}")
            print(f"Base action gradient outliers: {result['stats']['base_actions']['aggressive_detection']['gradient_outliers']}")
            print(f"Left arm zscore outliers: {result['stats']['left_arm']['aggressive_detection']['zscore_outliers']}")
            print(f"Left gripper zscore outliers: {result['stats']['left_gripper']['aggressive_detection']['zscore_outliers']}")
            print(f"Right arm zscore outliers: {result['stats']['right_arm']['aggressive_detection']['zscore_outliers']}")
            print(f"Right gripper zscore outliers: {result['stats']['right_gripper']['aggressive_detection']['zscore_outliers']}")
            print(f"Base action zscore outliers: {result['stats']['base_actions']['aggressive_detection']['zscore_outliers']}")
        
        print(f"Points filled with smooth values: {result['stats']['left_arm']['interpolation']['total_points_filled'] + result['stats']['left_gripper']['interpolation']['total_points_filled'] + result['stats']['right_arm']['interpolation']['total_points_filled'] + result['stats']['right_gripper']['interpolation']['total_points_filled'] + result['stats']['base_actions']['interpolation']['total_points_filled']}")
        
    except Exception as e:
        print(f"Error during preprocessing: {e}")
        return

if __name__ == "__main__":
    main()
