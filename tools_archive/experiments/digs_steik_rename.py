import os

def rename_files_in_directory(base_dir):
    """
    Recursively searches for files in the given directory where the path ends with 
    '/out/StEiK/visualresults/edge_recons_norm.ply' and renames the file to 'StEik.ply',
    preserving the rest of the path. The check ensures the last three subdirectories 
    are exactly 'out', 'StEiK', and 'visualresults'.
    
    Args:
    base_dir (str): The base directory to start the search from.
    """
    for root, dirs, files in os.walk(base_dir):
        # Get the last few components of the current root path
        path_parts = os.path.normpath(root).split(os.sep)[-3:]  # Last 3 directories
        # StEiK  DiGS
        if path_parts == ['out', 'StEiK', 'visualresults']:
            for file in files:
                if file == 'edge_recons_norm.ply':
                    old_path = os.path.join(root, file)
                    new_path = os.path.join(root, 'StEiK.ply')
                    try:
                        os.rename(old_path, new_path)
                        print(f"Renamed: {old_path} -> {new_path}")
                    except Exception as e:
                        print(f"Error renaming {old_path}: {e}")

# Usage: Replace with your actual directory path
base_directory = './data/vertecol/vertecol_interval30'  # e.g., '../external_methods/'
rename_files_in_directory(base_directory)