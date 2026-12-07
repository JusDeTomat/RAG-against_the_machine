from pathlib import Path


def take_all_files_paths(path_folder: str) -> list:
    """Return paths for every file under a directory recursively.

    Args:
        path_folder: Root directory to scan.

    Returns:
        String paths for all discovered files.
    """
    folder = Path(path_folder)
    all_file = [str(f) for f in folder.rglob("*") if f.is_file()]
    return all_file
