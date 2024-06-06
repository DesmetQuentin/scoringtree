from typing import TypeVar, List, Type
import re
import os
import subprocess
from tempfile import mkdtemp
from shutil import rmtree

from bigtree import Node, list_to_tree as bigtree_list_to_tree

__all__ = [
    "dir_to_tree",
    "list_to_tree",
    "file_to_tree",
]

T = TypeVar("T", bound=Node)


def _read_tree_dir(root_path: str) -> List[str]:
    """root_path/root_name/... (root_path excludes the root)"""

    output_dirs = []
    for root, dirs, files in os.walk(root_path):
        for dir in dirs:
            full_path = os.path.relpath(os.path.join(root, dir), root_path)
            output_dirs.append(full_path)

    return output_dirs


def dir_to_tree(
    root_path: str,
    node_type: Type[T] = Node,  # type: ignore[assignment]
) -> T:
    """root_path/root_name/... (root_path excludes the root)"""

    return bigtree_list_to_tree(
        _read_tree_dir(root_path),
        sep="/",
        duplicate_name_allowed=True,
        node_type=node_type,
    )


def _expand_braces(input_string: str) -> List[str]:

    # Create a temporary directory
    temp_dir = mkdtemp()

    try:
        # Construct the mkdir -p command
        command = f"mkdir -p {os.path.join(temp_dir, input_string)}"

        # Run the command
        subprocess.run(command, shell=True, check=True)

        # Walk through the created directories and collect them
        return _read_tree_dir(temp_dir)
    finally:
        # Clean up the temporary directory
        rmtree(temp_dir)


def list_to_tree(
    paths: List[str],
    sep: str = "/",
    duplicate_name_allowed: bool = True,
    expand: bool = True,
    node_type: Type[T] = Node,  # type: ignore[assignment]
) -> T:

    if expand:
        paths = sum([_expand_braces(path) for path in paths], [])

    return bigtree_list_to_tree(
        paths, sep=sep, duplicate_name_allowed=True, node_type=node_type
    )


def _read_tree_file(file_name: str) -> str:

    # Remove comments and join lines
    def remove_comments(line: str) -> str:
        single_quotes_count = line.count("'")
        double_quotes_count = line.count('"')

        # If single and double quotes are balanced, then consider the entire line
        if single_quotes_count % 2 == 0 and double_quotes_count % 2 == 0:
            return line.split("#")[0].rstrip()
        else:
            return line.split("#", 1)[0].rstrip()

    with open(file_name, "r") as file:
        content = "".join(remove_comments(line) for line in file.readlines())

    # Pattern to match quoted text (either single or double quotes)
    quoted_text_pattern = re.compile(r'(["\'])(.*?)(\1)')

    # Find all quoted texts and store them in a list
    quoted_texts = quoted_text_pattern.findall(content)

    # Replace quoted texts with placeholders
    placeholder = "__QUOTE__"
    placeholder_texts = quoted_text_pattern.sub(placeholder, content)

    # Remove all whitespace from the placeholder text
    cleaned_text = re.sub(r"\s+", "", placeholder_texts)

    # Replace placeholders with the original quoted texts
    for quote, text, quote_end in quoted_texts:
        cleaned_text = cleaned_text.replace(placeholder, f"{quote}{text}{quote_end}", 1)

    return cleaned_text


def file_to_tree(
    file_name: str,
    node_type: Type[T] = Node,  # type: ignore[assignment]
) -> T:
    return list_to_tree(
        [_read_tree_file(file_name)],
        sep="/",
        duplicate_name_allowed=True,
        expand=True,
        node_type=node_type,
    )
