from typing import TypeVar, List, Type
import re
import os
from braceexpand import braceexpand

from bigtree import Node, list_to_tree as bigtree_list_to_tree

__all__ = [
    "dir_to_tree",
    "list_to_tree",
    "file_to_tree",
]

T = TypeVar("T", bound=Node)


def _read_tree_dir(root_path: str) -> List[str]:
    """Reads a directory structure recursively
       and returns a list of relative paths.

    Args:
        root_path (str): The base directory to read (intended to be the root).

    Returns:
        List[str]: A list of relative paths within the directory structure.
    """
    output_dirs = []
    for root, dirs, files in os.walk(root_path):
        for dir in dirs:
            full_path = os.path.relpath(
                os.path.join(root, dir), os.path.split(root_path)[0]
            )
            output_dirs.append(full_path)

    return output_dirs


def dir_to_tree(
    root_path: str,
    node_type: Type[T] = Node,  # type: ignore[assignment]
) -> T:
    """Creates a tree structure from a directory structure.

    Args:
        root_path (str): The base directory to convert into a tree
                         (intended to be the root).
        node_type (Type[T]): The type of node to use in the tree.
                             Defaults to `Node`.

    Returns:
        T: The root node of the generated tree.
    """
    return bigtree_list_to_tree(
        _read_tree_dir(root_path),
        sep="/",
        duplicate_name_allowed=True,
        node_type=node_type,
    )


def list_to_tree(
    paths: List[str],
    sep: str = "/",
    duplicate_name_allowed: bool = True,
    expand: bool = True,
    node_type: Type[T] = Node,  # type: ignore[assignment]
) -> T:
    """Creates a tree structure from a list of paths,
       with optional brace expansion.

    Args:
        paths (List[str]): A list of paths to convert into a tree.
        sep (str): The separator to use in the paths. Defaults to "/".
        duplicate_name_allowed (bool):
            Whether to allow duplicate names in the tree. Defaults to True.
        expand (bool): Whether to expand brace expressions in the paths.
                       Defaults to True.
        node_type (Type[T]): The type of node to use in the tree.
                             Defaults to `Node`.

    Returns:
        T: The root node of the generated tree.
    """
    if expand:
        paths = sum([list(braceexpand(path)) for path in paths], [])

    return bigtree_list_to_tree(
        paths,
        sep=sep,
        duplicate_name_allowed=duplicate_name_allowed,
        node_type=node_type,
    )


def _read_tree_file(file_name: str) -> str:
    """Reads a file representing a tree structure and preprocesses it.

    This function opens a file, removes comments, handles quoted text
    (single or double quotes), and removes whitespace to create a clean
    representation of the tree structure.

    Args:
        file_name (str): The name of the file to read.

    Returns:
        str: A preprocessed string representation of the tree structure.
    """

    # Removes comments and join lines
    def remove_comments(line: str) -> str:
        single_quotes_count = line.count("'")
        double_quotes_count = line.count('"')

        # If quotes are balanced, then consider the entire line
        if single_quotes_count % 2 == 0 and double_quotes_count % 2 == 0:
            return line.split("#")[0].rstrip()
        else:
            return line.split("#", 1)[0].rstrip()

    with open(file_name, "r") as file:
        content = "".join(remove_comments(line) for line in file.readlines())

    # Pattern to match quoted text (either single or double quotes)
    quoted_text_pattern = re.compile(r'(["\'])(.*?)(\1)')

    # Finds all quoted texts and store them in a list
    quoted_texts = quoted_text_pattern.findall(content)

    # Replaces quoted texts with placeholders
    placeholder = "__QUOTE__"
    placeholder_texts = quoted_text_pattern.sub(placeholder, content)

    # Removes all whitespace from the placeholder text
    cleaned_text = re.sub(r"\s+", "", placeholder_texts)

    # Replaces placeholders with the original quoted texts
    for quote, text, quote_end in quoted_texts:
        cleaned_text = cleaned_text.replace(placeholder, text, 1)

    return cleaned_text


def file_to_tree(
    file_name: str,
    node_type: Type[T] = Node,  # type: ignore[assignment]
) -> T:
    """Creates a tree structure from a file.

    This function reads the tree structure from a file and converts it into a
    tree structure using the `list_to_tree` function. The tree structure is
    assumed to be represented as a bash-like chain of characters, that is,
    optionally using brace expansion. The chain of characters may be
    "exploded", i.e., using line breaks, tabulations, or spaces. Node names
    containing spaces must be quoted using single or double quotation marks.
    The file may also be commented, using the "#" symbole (as in bash).

    Args:
        file_name (str): The name of the file to read.
        node_type (Type[T]): The type of node to use in the tree.
                             Defaults to `Node`.

    Returns:
        T: The root node of the generated tree.
    """
    return list_to_tree(
        [_read_tree_file(file_name)],
        sep="/",
        duplicate_name_allowed=True,
        expand=True,
        node_type=node_type,
    )
