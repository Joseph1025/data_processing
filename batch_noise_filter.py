#!/usr/bin/env python3
"""
Batch processing script for applying enhanced noise filtering to entire datasets.
Uses the improved aggressive noise filtering with gripper separation.
"""

import os
import sys
import argparse
import glob
from pathlib import Path
import time
from typing import List, Dict, Any
import json

# Import our enhanced noise filter
from noise_filter import preprocess_with_improved_filter


def find_hdf5_files(dataset_dir: str, pattern: str = "*.hdf5") -> List[str]:
    """
    Find all HDF5 files in the dataset directory.
    
    Args:
        dataset_dir: Directory containing HDF5 files
        pattern: File pattern to match (default: "*.hdf5")
        
    Returns:
        List of HDF5 file paths
    """
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        raise ValueError(f"Dataset directory does not exist: {dataset_dir}")
    
    hdf5_files = list(dataset_path.glob(pattern))
    hdf5_files.sort()  # Sort for consistent processing order
    
    print(f"Found {len(hdf5_files)} HDF5 files in {dataset_dir}")
    return [str(f) for f in hdf5_files]


def process_dataset(input_dir: str, output_dir: str, 
                   file_pattern: str = "*.hdf5",
                   # Enhanced filtering parameters
                   jerk_threshold: float = 80.0,
                   gradient_threshold: float = 8.0,
                   zscore_threshold: float = 3.0,
                   sigma_threshold: float = 3.0,
                   final_smoothing: str = 'savgol',
                   enable_jerk_detection: bool = True,
                   # Processing options
                   skip_existing: bool = True,
                   save_stats: bool = True) -> Dict[str, Any]:
    """
    Process entire dataset with enhanced noise filtering.
    
    Args:
        input_dir: Input directory containing HDF5 files
        output_dir: Output directory for processed files
        file_pattern: Pattern to match input files
        jerk_threshold: Threshold for jerk detection (rad/s³)
        gradient_threshold: Threshold for gradient detection (rad/s)
        zscore_threshold: Z-score threshold for outlier detection
        sigma_threshold: Sigma threshold for traditional outlier detection
        final_smoothing: Final smoothing method ('savgol', 'ema', 'none')
        enable_jerk_detection: Enable aggressive jerk-based detection
        skip_existing: Skip files that already exist in output directory
        save_stats: Save processing statistics to JSON file
        
    Returns:
        Dictionary containing processing statistics
    """
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find input files
    input_files = find_hdf5_files(input_dir, file_pattern)
    
    if not input_files:
        print(f"No files found matching pattern '{file_pattern}' in {input_dir}")
        return {}
    
    # Initialize statistics
    processing_stats = {
        'total_files': len(input_files),
        'processed_files': 0,
        'skipped_files': 0,
        'failed_files': 0,
        'total_processing_time': 0.0,
        'individual_stats': {},
        'parameters': {
            'jerk_threshold': jerk_threshold,
            'gradient_threshold': gradient_threshold,
            'zscore_threshold': zscore_threshold,
            'sigma_threshold': sigma_threshold,
            'final_smoothing': final_smoothing,
            'enable_jerk_detection': enable_jerk_detection
        }
    }
    
    print(f"\n=== Batch Processing Configuration ===")
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"File pattern: {file_pattern}")
    print(f"Jerk threshold: {jerk_threshold} rad/s³")
    print(f"Gradient threshold: {gradient_threshold} rad/s")
    print(f"Z-score threshold: {zscore_threshold}")
    print(f"Sigma threshold: {sigma_threshold}")
    print(f"Final smoothing: {final_smoothing}")
    print(f"Jerk detection: {'Enabled' if enable_jerk_detection else 'Disabled'}")
    print(f"Skip existing: {skip_existing}")
    print(f"Total files to process: {len(input_files)}")
    print("=" * 50)
    
    start_time = time.time()
    
    # Process each file
    for i, input_file in enumerate(input_files, 1):
        input_path = Path(input_file)
        
        # Generate output filename
        output_filename = input_path.stem + ".hdf5"
        output_file = output_path / output_filename
        
        print(f"\n[{i}/{len(input_files)}] Processing: {input_path.name}")
        
        # Skip if output file already exists
        if skip_existing and output_file.exists():
            print(f"  Skipping (output exists): {output_file.name}")
            processing_stats['skipped_files'] += 1
            continue
        
        try:
            # Process the file
            file_start_time = time.time()
            
            result = preprocess_with_improved_filter(
                hdf5_path=str(input_file),
                output_path=str(output_file),
                sigma_threshold=sigma_threshold,
                percentile_range=(1.0, 99.0),
                median_kernel_size=5,
                final_smoothing=final_smoothing,
                savgol_window=11,
                savgol_polyorder=2,
                ema_alpha=0.1,
                outlier_method='sigma',
                interpolation_method='cubic',
                enable_jerk_detection=enable_jerk_detection,
                jerk_threshold=jerk_threshold,
                gradient_threshold=gradient_threshold,
                zscore_threshold=zscore_threshold,
                dt=0.02
            )
            
            file_processing_time = time.time() - file_start_time
            
            # Store individual file statistics
            processing_stats['individual_stats'][input_path.name] = {
                'processing_time': file_processing_time,
                'stats': result['stats'],
                'output_file': output_filename
            }
            
            processing_stats['processed_files'] += 1
            
            print(f"  ✓ Processed in {file_processing_time:.1f}s")
            print(f"  → Output: {output_filename}")
            
            # Print key statistics
            stats = result['stats']
            total_points_filled = (
                stats['left_arm']['interpolation']['total_points_filled'] +
                stats['left_gripper']['interpolation']['total_points_filled'] +
                stats['right_arm']['interpolation']['total_points_filled'] +
                stats['right_gripper']['interpolation']['total_points_filled'] +
                stats['base_actions']['interpolation']['total_points_filled']
            )
            
            if enable_jerk_detection:
                total_jerk_outliers = (
                    stats['left_arm']['aggressive_detection']['jerk_outliers'] +
                    stats['right_arm']['aggressive_detection']['jerk_outliers'] +
                    stats['base_actions']['aggressive_detection']['jerk_outliers']
                )
                print(f"  → Jerk outliers: {total_jerk_outliers}")
            
            print(f"  → Total points smoothed: {total_points_filled}")
            print(f"  → Noise reduction: {stats['total_noise_reduction']:.1f}%")
            
        except Exception as e:
            print(f"  ✗ Failed: {str(e)}")
            processing_stats['failed_files'] += 1
            processing_stats['individual_stats'][input_path.name] = {
                'error': str(e),
                'processing_time': 0.0
            }
    
    # Calculate total processing time
    total_time = time.time() - start_time
    processing_stats['total_processing_time'] = total_time
    
    # Print summary
    print(f"\n=== Processing Summary ===")
    print(f"Total files: {processing_stats['total_files']}")
    print(f"Successfully processed: {processing_stats['processed_files']}")
    print(f"Skipped (already exist): {processing_stats['skipped_files']}")
    print(f"Failed: {processing_stats['failed_files']}")
    print(f"Total processing time: {total_time:.1f}s")
    
    if processing_stats['processed_files'] > 0:
        avg_time = total_time / processing_stats['processed_files']
        print(f"Average time per file: {avg_time:.1f}s")
    
    # Save statistics to JSON file
    if save_stats:
        stats_file = output_path / "processing_stats.json"
        with open(stats_file, 'w') as f:
            json.dump(processing_stats, f, indent=2)
        print(f"Processing statistics saved to: {stats_file}")
    
    return processing_stats


def main():
    parser = argparse.ArgumentParser(
        description='Batch process HDF5 files with enhanced aggressive noise filtering',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Required arguments
    parser.add_argument('input_dir', 
                       help='Input directory containing HDF5 files')
    parser.add_argument('output_dir', 
                       help='Output directory for processed files')
    
    # File selection
    parser.add_argument('--pattern', default='*.hdf5',
                       help='File pattern to match (e.g., "episode_*.hdf5")')
    
    # Enhanced filtering parameters
    parser.add_argument('--jerk-threshold', type=float, default=80.0,
                       help='Threshold for jerk detection (rad/s³)')
    parser.add_argument('--gradient-threshold', type=float, default=8.0,
                       help='Threshold for gradient detection (rad/s)')
    parser.add_argument('--zscore-threshold', type=float, default=3.0,
                       help='Z-score threshold for outlier detection')
    parser.add_argument('--sigma-threshold', type=float, default=3.0,
                       help='Sigma threshold for traditional outlier detection')
    
    # Filtering options
    parser.add_argument('--final-smoothing', choices=['savgol', 'ema', 'none'], 
                       default='savgol', help='Final smoothing method')
    parser.add_argument('--disable-jerk-detection', action='store_true',
                       help='Disable aggressive jerk-based detection')
    
    # Processing options
    parser.add_argument('--overwrite', action='store_true',
                       help='Overwrite existing output files')
    parser.add_argument('--no-stats', action='store_true',
                       help='Do not save processing statistics')
    
    args = parser.parse_args()
    
    # Validate directories
    if not os.path.exists(args.input_dir):
        print(f"Error: Input directory does not exist: {args.input_dir}")
        sys.exit(1)
    
    try:
        # Run batch processing
        stats = process_dataset(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            file_pattern=args.pattern,
            jerk_threshold=args.jerk_threshold,
            gradient_threshold=args.gradient_threshold,
            zscore_threshold=args.zscore_threshold,
            sigma_threshold=args.sigma_threshold,
            final_smoothing=args.final_smoothing,
            enable_jerk_detection=not args.disable_jerk_detection,
            skip_existing=not args.overwrite,
            save_stats=not args.no_stats
        )
        
        # Exit with appropriate code
        if stats['failed_files'] > 0:
            print(f"\nWarning: {stats['failed_files']} files failed to process")
            sys.exit(1)
        else:
            print("\n✓ All files processed successfully!")
            sys.exit(0)
            
    except KeyboardInterrupt:
        print("\n\nProcessing interrupted by user")
        sys.exit(130)
    except Exception as e:
        print(f"\nError during batch processing: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
