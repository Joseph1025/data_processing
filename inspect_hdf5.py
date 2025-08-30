import h5py
import sys
import argparse
import os
from datetime import datetime

def truncate_value(value, max_length=100):
    """Truncate a value if it's too long"""
    if isinstance(value, str) and len(value) > max_length:
        return value[:max_length] + "..."
    elif isinstance(value, (list, tuple)) and len(str(value)) > max_length:
        return str(value)[:max_length] + "..."
    elif isinstance(value, dict) and len(str(value)) > max_length:
        return str(value)[:max_length] + "..."
    else:
        return value

def get_dataset_info(obj):
    """Get information about a dataset"""
    if isinstance(obj, h5py.Dataset):
        info = {
            'shape': obj.shape,
            'dtype': str(obj.dtype),
            'size': obj.size,
            'chunks': obj.chunks,
            'compression': obj.compression,
            'compression_opts': obj.compression_opts
        }
        
        # Try to get a sample of the data (first few elements)
        try:
            if obj.size > 0:
                if obj.ndim == 0:  # Scalar dataset
                    sample = obj[()]
                elif obj.ndim == 1:  # 1D dataset
                    sample = obj[:min(5, obj.shape[0])]
                else:  # Multi-dimensional dataset
                    sample = obj[tuple(slice(min(5, s)) for s in obj.shape)]
                info['sample'] = truncate_value(sample)
            else:
                info['sample'] = "Empty dataset"
        except Exception as e:
            info['sample'] = f"Error reading sample: {str(e)}"
        
        return info
    return None

def get_group_info(obj):
    """Get information about a group"""
    if isinstance(obj, h5py.Group):
        info = {
            'num_items': len(obj),
            'keys': list(obj.keys())
        }
        
        # Get attributes
        attrs = {}
        for key, value in obj.attrs.items():
            attrs[key] = truncate_value(value)
        info['attributes'] = attrs
        
        return info
    return None

def print_tree(name, obj):
    """Print the tree structure"""
    print(name)

def generate_summary(f, output_file=None, max_length=100):
    """Generate a comprehensive summary of the HDF5 file"""
    summary_lines = []
    
    # File header
    summary_lines.append("=" * 80)
    summary_lines.append(f"HDF5 File Summary")
    summary_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    summary_lines.append(f"File: {f.filename}")
    summary_lines.append("=" * 80)
    summary_lines.append("")
    
    def process_item(name, obj):
        summary_lines.append(f"Item: {name}")
        summary_lines.append(f"Type: {type(obj).__name__}")
        
        # Get dataset information
        dataset_info = get_dataset_info(obj)
        if dataset_info:
            summary_lines.append("Dataset Information:")
            for key, value in dataset_info.items():
                summary_lines.append(f"  {key}: {truncate_value(value, max_length)}")
        
        # Get group information
        group_info = get_group_info(obj)
        if group_info:
            summary_lines.append("Group Information:")
            for key, value in group_info.items():
                if key == 'keys':
                    summary_lines.append(f"  {key}: {truncate_value(value, max_length)}")
                elif key == 'attributes':
                    if value:
                        summary_lines.append(f"  {key}:")
                        for attr_key, attr_value in value.items():
                            summary_lines.append(f"    {attr_key}: {attr_value}")
                    else:
                        summary_lines.append(f"  {key}: None")
                else:
                    summary_lines.append(f"  {key}: {value}")
        
        summary_lines.append("-" * 40)
        summary_lines.append("")
    
    # Process all items
    f.visititems(process_item)
    
    # Write to file or print to console
    if output_file:
        with open(output_file, 'w', encoding='utf-8') as f_out:
            f_out.write('\n'.join(summary_lines))
        print(f"Summary written to: {output_file}")
    else:
        print('\n'.join(summary_lines))

def main():
    parser = argparse.ArgumentParser(description='Inspect HDF5 file structure and optionally generate summary')
    parser.add_argument('path', help='Path to the HDF5 file')
    parser.add_argument('--summary', '-s', help='Generate summary file (optional output path)')
    parser.add_argument('--max-length', '-m', type=int, default=100, 
                       help='Maximum length for truncated values (default: 100)')
    parser.add_argument('--tree-only', '-t', action='store_true', 
                       help='Only print tree structure (default behavior)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.path):
        print(f"Error: File '{args.path}' does not exist")
        sys.exit(1)
    
    try:
        with h5py.File(args.path, 'r') as f:
            if args.summary or not args.tree_only:
                # Generate summary
                output_file = args.summary if args.summary else None
                generate_summary(f, output_file, args.max_length)
            
            if args.tree_only or not args.summary:
                # Print tree structure
                print("HDF5 File Tree Structure:")
                print("=" * 40)
                f.visititems(print_tree)
    
    except Exception as e:
        print(f"Error reading HDF5 file: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

