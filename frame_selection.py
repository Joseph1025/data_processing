#coding=utf-8
import os
import numpy as np
import cv2
import h5py
import argparse
import matplotlib.pyplot as plt
import time
from scipy import signal
from scipy.stats import zscore
import warnings
warnings.filterwarnings('ignore')


DT = 0.02
# JOINT_NAMES = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
JOINT_NAMES = ["joint0", "joint1", "joint2", "joint3", "joint4", "joint5"]
STATE_NAMES = JOINT_NAMES + ["gripper"]
BASE_STATE_NAMES = ["linear_vel", "angular_vel"]


def load_hdf5(dataset_dir, dataset_name):
   """Load HDF5 dataset file"""
   dataset_path = os.path.join(dataset_dir, dataset_name + '.hdf5')
   if not os.path.isfile(dataset_path):
       print(f'Dataset does not exist at \n{dataset_path}\n')
       exit()


   with h5py.File(dataset_path, 'r') as root:
       is_sim = root.attrs['sim']
       compressed = root.attrs.get('compress', False)
       qpos = root['/observations/qpos'][()]
       qvel = root['/observations/qvel'][()]
       effort = root['/observations/effort'][()]
       action = root['/action'][()]
       base_action = root['/base_action'][()]
       image_dict = dict()
       for cam_name in root[f'/observations/images/'].keys():
           image_dict[cam_name] = root[f'/observations/images/{cam_name}'][()]
       if compressed:
           compress_len = root['/compress_len'][()]


   if compressed:
       for cam_id, cam_name in enumerate(image_dict.keys()):
           # un-pad and uncompress
           padded_compressed_image_list = image_dict[cam_name]
           image_list = []
           for frame_id, padded_compressed_image in enumerate(padded_compressed_image_list):
               image_len = int(compress_len[cam_id, frame_id])
               compressed_image = padded_compressed_image
               image = cv2.imdecode(compressed_image, 1)
               image_list.append(image)
           image_dict[cam_name] = image_list


   return qpos, qvel, effort, action, base_action, image_dict


def calculate_jerk(data, dt=DT):
   """
   Calculate jerk (third derivative) of the data
  
   Args:
       data: Input data array (timesteps, features)
       dt: Time step in seconds
  
   Returns:
       jerk: Jerk values (timesteps-3, features)
   """
   if len(data) < 4:
       return np.array([])
  
   # First derivative (velocity)
   velocity = np.gradient(data, dt, axis=0)
  
   # Second derivative (acceleration)
   acceleration = np.gradient(velocity, dt, axis=0)
  
   # Third derivative (jerk)
   jerk = np.gradient(acceleration, dt, axis=0)
  
   return jerk


def detect_jerky_frames(data, method='jerk_threshold', **kwargs):
   """
   Detect jerky frames using various methods
  
   Args:
       data: Input data array (timesteps, features)
       method: Detection method ('jerk_threshold', 'zscore', 'gradient', 'combined')
       **kwargs: Method-specific parameters
  
   Returns:
       jerky_indices: List of frame indices to remove
   """
   if len(data) < 4:
       return []
  
   jerky_indices = []
  
   if method == 'jerk_threshold':
       # Method 1: Jerk threshold
       jerk_threshold = kwargs.get('jerk_threshold', 100.0)  # rad/s^3
       jerk = calculate_jerk(data)
      
       if len(jerk) > 0:
           # Find frames where any joint exceeds jerk threshold
           max_jerk_per_frame = np.max(np.abs(jerk), axis=1)
           jerky_frames = np.where(max_jerk_per_frame > jerk_threshold)[0]
           jerky_indices.extend(jerky_frames + 2)  # +2 because jerk calculation loses 2 frames
  
   elif method == 'zscore':
       # Method 2: Z-score based outlier detection
       zscore_threshold = kwargs.get('zscore_threshold', 3.0)
      
       # Calculate z-scores for each feature
       for feature_idx in range(data.shape[1]):
           feature_data = data[:, feature_idx]
           z_scores = np.abs(zscore(feature_data))
           outlier_frames = np.where(z_scores > zscore_threshold)[0]
           jerky_indices.extend(outlier_frames)
  
   elif method == 'gradient':
       # Method 3: Gradient-based detection
       gradient_threshold = kwargs.get('gradient_threshold', 10.0)  # rad/s
      
       # Calculate gradients
       gradients = np.gradient(data, DT, axis=0)
       max_gradient_per_frame = np.max(np.abs(gradients), axis=1)
       jerky_frames = np.where(max_gradient_per_frame > gradient_threshold)[0]
       jerky_indices.extend(jerky_frames)
  
   elif method == 'combined':
       # Method 4: Combined approach
       jerk_threshold = kwargs.get('jerk_threshold', 100.0)
       zscore_threshold = kwargs.get('zscore_threshold', 3.0)
       gradient_threshold = kwargs.get('gradient_threshold', 10.0)
      
       # Jerk detection
       jerk = calculate_jerk(data)
       if len(jerk) > 0:
           max_jerk_per_frame = np.max(np.abs(jerk), axis=1)
           jerky_frames_jerk = np.where(max_jerk_per_frame > jerk_threshold)[0]
           jerky_indices.extend(jerky_frames_jerk + 2)
      
       # Z-score detection
       for feature_idx in range(data.shape[1]):
           feature_data = data[:, feature_idx]
           z_scores = np.abs(zscore(feature_data))
           outlier_frames = np.where(z_scores > zscore_threshold)[0]
           jerky_indices.extend(outlier_frames)
      
       # Gradient detection
       gradients = np.gradient(data, DT, axis=0)
       max_gradient_per_frame = np.max(np.abs(gradients), axis=1)
       jerky_frames_grad = np.where(max_gradient_per_frame > gradient_threshold)[0]
       jerky_indices.extend(jerky_frames_grad)
  
   # Remove duplicates and sort
   jerky_indices = sorted(list(set(jerky_indices)))
  
   # Ensure indices are within bounds
   jerky_indices = [idx for idx in jerky_indices if 0 <= idx < len(data)]
  
   return jerky_indices


def remove_jerky_frames(data_dict, jerky_indices):
   """
   Remove jerky frames from all data arrays
  
   Args:
       data_dict: Dictionary containing all data arrays
       jerky_indices: List of frame indices to remove
  
   Returns:
       cleaned_data_dict: Dictionary with jerky frames removed
   """
   if not jerky_indices:
       return data_dict
  
   # Create mask for good frames
   mask = np.ones(len(data_dict['qpos']), dtype=bool)
   mask[jerky_indices] = False
  
   cleaned_data_dict = {}
  
   # Remove jerky frames from all data arrays
   for key, data in data_dict.items():
       if isinstance(data, np.ndarray):
           cleaned_data_dict[key] = data[mask]
       elif isinstance(data, dict):
           # Handle image dictionaries
           cleaned_data_dict[key] = {}
           for cam_name, images in data.items():
               if isinstance(images, np.ndarray):
                   cleaned_data_dict[key][cam_name] = images[mask]
               else:
                   cleaned_data_dict[key][cam_name] = [images[i] for i in range(len(images)) if mask[i]]
  
   return cleaned_data_dict


def analyze_jerk_statistics(data_dict, jerky_indices):
   """
   Analyze and print statistics about detected jerky frames
  
   Args:
       data_dict: Dictionary containing all data arrays
       jerky_indices: List of frame indices to remove
   """
   if not jerky_indices:
       print("No jerky frames detected!")
       return
  
   print(f"\n=== Jerk Detection Statistics ===")
   print(f"Total frames: {len(data_dict['qpos'])}")
   print(f"Jerky frames detected: {len(jerky_indices)}")
   print(f"Percentage removed: {len(jerky_indices)/len(data_dict['qpos'])*100:.2f}%")
  
   # Analyze which joints are most affected
   if 'qpos' in data_dict:
       qpos = data_dict['qpos']
       jerk = calculate_jerk(qpos)
      
       if len(jerk) > 0:
           print(f"\n=== Joint Jerk Analysis ===")
           max_jerk_per_joint = np.max(np.abs(jerk), axis=0)
           for i, joint_name in enumerate(JOINT_NAMES):
               print(f"{joint_name}: max jerk = {max_jerk_per_joint[i]:.2f} rad/s³")
  
   # Show distribution of jerky frames
   if len(jerky_indices) > 0:
       print(f"\n=== Jerky Frame Distribution ===")
       print(f"First jerky frame: {jerky_indices[0]}")
       print(f"Last jerky frame: {jerky_indices[-1]}")
      
       # Check for clusters of jerky frames
       clusters = []
       current_cluster = [jerky_indices[0]]
      
       for i in range(1, len(jerky_indices)):
           if jerky_indices[i] - jerky_indices[i-1] <= 2:  # Within 2 frames
               current_cluster.append(jerky_indices[i])
           else:
               if len(current_cluster) > 1:
                   clusters.append(current_cluster)
               current_cluster = [jerky_indices[i]]
      
       if len(current_cluster) > 1:
           clusters.append(current_cluster)
      
       print(f"Number of jerky frame clusters: {len(clusters)}")
       if clusters:
           cluster_sizes = [len(cluster) for cluster in clusters]
           print(f"Cluster sizes: {cluster_sizes}")


def main(args):
   dataset_dir = args['dataset_dir']
   cleaned_task_name = f"{args['task_name']}_cleaned"
   start_episode = args['start_episode']
   end_episode = args['end_episode']
   task_name = args['task_name']
  
   # Create output directory
   output_dir = os.path.join(dataset_dir, cleaned_task_name)
   if not os.path.exists(output_dir):
       os.makedirs(output_dir)


   total_frames_removed = 0
   total_episodes_processed = 0


   for ixd in range(start_episode, end_episode):
       dataset_name = f'episode_{ixd}'
       print(f'\nProcessing {dataset_name}...')


       # Load data
       qpos, qvel, effort, action, base_action, image_dict = load_hdf5(
           dataset_dir, dataset_name
       )
      
       print(f"Original shapes: qpos{qpos.shape}, qvel{qvel.shape}, effort{effort.shape}, action{action.shape}, base_action{base_action.shape}")
      
       # Prepare data dictionary
       data_dict = {
           'qpos': qpos,
           'qvel': qvel,
           'effort': effort,
           'action': action,
           'base_action': base_action,
           'images': image_dict
       }
      
       # Detect jerky frames
       print(f"Detecting jerky frames using method: {args['detection_method']}")
       jerky_indices = detect_jerky_frames(
           qpos,  # Use joint positions for jerk detection
           method=args['detection_method'],
           jerk_threshold=args['jerk_threshold'],
           zscore_threshold=args['zscore_threshold'],
           gradient_threshold=args['gradient_threshold']
       )
      
       # Analyze statistics
       analyze_jerk_statistics(data_dict, jerky_indices)
      
       # Remove jerky frames
       if jerky_indices:
           print(f"Removing {len(jerky_indices)} jerky frames...")
           cleaned_data_dict = remove_jerky_frames(data_dict, jerky_indices)
          
           print(f"Cleaned shapes: qpos{cleaned_data_dict['qpos'].shape}, qvel{cleaned_data_dict['qvel'].shape}, effort{cleaned_data_dict['effort'].shape}, action{cleaned_data_dict['action'].shape}, base_action{cleaned_data_dict['base_action'].shape}")
          
           # Save cleaned data
           output_path = os.path.join(output_dir, f'episode_{ixd}')
           save_cleaned_data(args, cleaned_data_dict, output_path)
          
           total_frames_removed += len(jerky_indices)
           print(f'Cleaned data saved! Removed {len(jerky_indices)} frames.')
       else:
           print("No jerky frames detected, saving original data...")
           output_path = os.path.join(output_dir, f'episode_{ixd}')
           save_cleaned_data(args, data_dict, output_path)
      
       total_episodes_processed += 1
      
       # Clean up memory
       del qpos, qvel, effort, action, base_action, image_dict
       if 'cleaned_data_dict' in locals():
           del cleaned_data_dict
  
   print(f"\n=== Summary ===")
   print(f"Total episodes processed: {total_episodes_processed}")
   print(f"Total frames removed: {total_frames_removed}")
   print(f"Cleaned data saved to: {output_dir}")


def save_cleaned_data(args, data_dict, dataset_path):
   """Save cleaned data to HDF5 file"""
   if not os.path.exists(dataset_path):
       os.makedirs(dataset_path)
  
   t0 = time.time()
   with h5py.File(dataset_path + '.hdf5', 'w', rdcc_nbytes=1024**2*2) as root:
       # Set attributes
       root.attrs['sim'] = False
       root.attrs['compress'] = False
       root.attrs['cleaned'] = True
       root.attrs['detection_method'] = args['detection_method']
       root.attrs['jerk_threshold'] = args['jerk_threshold']
       root.attrs['zscore_threshold'] = args['zscore_threshold']
       root.attrs['gradient_threshold'] = args['gradient_threshold']
      
       # Create groups and datasets
       obs = root.create_group('observations')
       image = obs.create_group('images')
      
       # Create image datasets
       for cam_name, images in data_dict['images'].items():
           if isinstance(images, np.ndarray):
               image.create_dataset(
                   cam_name,
                   shape=images.shape,
                   dtype='uint8',
                   chunks=(1, 480, 640, 3),
                   data=images
               )
           else:
               # Handle list of images
               images_array = np.array(images)
               image.create_dataset(
                   cam_name,
                   shape=images_array.shape,
                   dtype='uint8',
                   chunks=(1, 480, 640, 3),
                   data=images_array
               )
      
       # Create other datasets
       obs.create_dataset('qpos', data=data_dict['qpos'])
       obs.create_dataset('qvel', data=data_dict['qvel'])
       obs.create_dataset('effort', data=data_dict['effort'])
       root.create_dataset('action', data=data_dict['action'])
       root.create_dataset('base_action', data=data_dict['base_action'])
  
   print(f'Saving completed in {time.time() - t0:.1f} seconds. Saved to: {dataset_path}')


if __name__ == '__main__':
   parser = argparse.ArgumentParser(description='Detect and remove jerky frames from robot dataset HDF5 files')
   parser.add_argument('--dataset_dir', action='store', type=str, help='Dataset directory.', required=True)
   parser.add_argument('--task_name', action='store', type=str, help='Task name.',
                       default="aloha_mobile_dummy", required=False)
   parser.add_argument('--end_episode', action='store', type=int, help='Episode index to end.', default=0, required=True)
   parser.add_argument('--start_episode', action='store', type=int, help='Episode index to start.', default=0, required=True)
  
   # Jerk detection parameters
   parser.add_argument('--detection_method', action='store', type=str,
                       choices=['jerk_threshold', 'zscore', 'gradient', 'combined'],
                       help='Method for detecting jerky frames.', default='combined')
   parser.add_argument('--jerk_threshold', action='store', type=float,
                       help='Jerk threshold in rad/s³ for jerk-based detection.', default=100.0)
   parser.add_argument('--zscore_threshold', action='store', type=float,
                       help='Z-score threshold for outlier detection.', default=3.0)
   parser.add_argument('--gradient_threshold', action='store', type=float,
                       help='Gradient threshold in rad/s for gradient-based detection.', default=10.0)
  
   main(vars(parser.parse_args()))



