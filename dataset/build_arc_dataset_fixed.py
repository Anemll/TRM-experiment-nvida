from typing import List, Tuple, Dict, Optional
from dataclasses import dataclass
import os
import json
import hashlib
import numpy as np

from argdantic import ArgParser
from pydantic import BaseModel

from dataset.common import PuzzleDatasetMetadata, dihedral_transform, inverse_dihedral_transform


"""
Augmented ARC-AGI dataset builder (fixed-augment option).

This file mirrors dataset/build_arc_dataset.py but adds a "fixed" augmentation mode
that generates up to num_aug variants per puzzle without the uniqueness filtering.
This allows apples-to-apples comparisons of dataset size/speed vs the original
uniqueness-driven builder.
"""

cli = ArgParser()


class DataProcessConfig(BaseModel):
    input_file_prefix: str
    output_dir: str
    subsets: List[str]
    test_set_name: str
    seed: int = 42
    num_aug: int = 1000
    puzzle_identifiers_start: int = 1

    # New flags
    fixed_aug: bool = False                 # If True, generate up to num_aug variants w/o uniqueness filtering
    enable_dihedral: bool = True            # Use dihedral transforms in fixed mode
    enable_color_permute: bool = True       # Use color permutations in fixed mode
    color_perms_per_example: int = 10       # Random color perms to try per-example in fixed mode


ARCMaxGridSize = 30
ARCAugmentRetriesFactor = 5

PuzzleIdSeparator = "|||"


@dataclass
class ARCPuzzle:
    id: str
    examples: List[Tuple[np.ndarray, np.ndarray]]


def arc_grid_to_np(grid: List[List[int]]):
    arr = np.array(grid)
    assert arr.ndim == 2
    assert arr.shape[0] <= ARCMaxGridSize and arr.shape[1] <= ARCMaxGridSize
    assert np.all((arr >= 0) & (arr <= 9))
    return arr.astype(np.uint8)


def np_grid_to_seq_translational_augment(inp: np.ndarray, out: np.ndarray, do_translation: bool):
    # PAD: 0, <eos>: 1, digits: 2 ... 11
    if do_translation:
        pad_r = np.random.randint(0, ARCMaxGridSize - max(inp.shape[0], out.shape[0]) + 1)
        pad_c = np.random.randint(0, ARCMaxGridSize - max(inp.shape[1], out.shape[1]) + 1)
    else:
        pad_r = pad_c = 0

    result = []
    for grid in [inp, out]:
        nrow, ncol = grid.shape
        grid = np.pad(grid + 2, ((pad_r, ARCMaxGridSize - pad_r - nrow), (pad_c, ARCMaxGridSize - pad_c - ncol)), constant_values=0)

        eos_row, eos_col = pad_r + nrow, pad_c + ncol
        if eos_row < ARCMaxGridSize:
            grid[eos_row, pad_c:eos_col] = 1
        if eos_col < ARCMaxGridSize:
            grid[pad_r:eos_row, eos_col] = 1

        result.append(grid.flatten())
    return result


def grid_hash(grid: np.ndarray):
    assert grid.ndim == 2
    assert grid.dtype == np.uint8
    buffer = [x.to_bytes(1, byteorder='big') for x in grid.shape]
    buffer.append(grid.tobytes())
    return hashlib.sha256(b"".join(buffer)).hexdigest()


def puzzle_hash(puzzle: dict):
    hashes = []
    for _example_type, example in puzzle.items():
        for input, label in example.examples:
            hashes.append(f"{grid_hash(input)}|{grid_hash(label)}")
    hashes.sort()
    return hashlib.sha256("|".join(hashes).encode()).hexdigest()


def aug(name: str):
    trans_id = np.random.randint(0, 8)
    mapping = np.concatenate([np.arange(0, 1, dtype=np.uint8), np.random.permutation(np.arange(1, 10, dtype=np.uint8))])
    name_with_aug_repr = f"{name}{PuzzleIdSeparator}t{trans_id}{PuzzleIdSeparator}{''.join(str(x) for x in mapping)}"

    def _map_grid(grid: np.ndarray):
        return dihedral_transform(mapping[grid], trans_id)

    return name_with_aug_repr, _map_grid


def convert_single_arc_puzzle(results: dict, name: str, puzzle: dict, aug_count: int, dest_mapping: Dict[str, Tuple[str, str]], cfg: DataProcessConfig):
    # Convert original
    dests = set(dest_mapping.values())
    converted = {dest: ARCPuzzle(name, []) for dest in dests}
    for example_type, examples in puzzle.items():
        dest = dest_mapping[example_type]
        converted[dest].examples.extend([(arc_grid_to_np(example["input"]), arc_grid_to_np(example["output"])) for example in examples])

    group = [converted]

    if aug_count > 0:
        if cfg.fixed_aug:
            rng = np.random.Generator(np.random.Philox(seed=(hash(name) ^ cfg.seed) & 0xFFFFFFFF))
            remaining = aug_count

            def _append_variant(transform_id: int = 0, perm: Optional[np.ndarray] = None):
                nonlocal remaining
                if remaining <= 0:
                    return
                aug_suffix = []
                if transform_id:
                    aug_suffix.append(f"t{transform_id}")
                if perm is not None:
                    aug_suffix.append(''.join(str(int(x)) for x in perm))
                aug_name = name if not aug_suffix else f"{name}{PuzzleIdSeparator}{'|'.join(aug_suffix)}"

                def _map_grid(g: np.ndarray):
                    gg = dihedral_transform(g, transform_id) if (cfg.enable_dihedral and transform_id) else g
                    if cfg.enable_color_permute and perm is not None:
                        gg = perm[gg]
                    return gg

                augmented = {dest: ARCPuzzle(aug_name, [(_map_grid(input), _map_grid(label)) for (input, label) in puzzle.examples]) for dest, puzzle in converted.items()}
                group.append(augmented)
                remaining -= 1

            # Dihedral first
            if cfg.enable_dihedral:
                for t in range(1, 8):
                    if remaining <= 0:
                        break
                    _append_variant(transform_id=t, perm=None)

            # Color permutations
            if cfg.enable_color_permute:
                tries = 0
                while remaining > 0 and tries < aug_count * 4:
                    colors = np.arange(1, 10, dtype=np.uint8)
                    rng.shuffle(colors)
                    perm = np.zeros(10, dtype=np.uint8)
                    perm[0] = 0
                    perm[1:] = colors
                    _append_variant(transform_id=0, perm=perm)
                    tries += 1
        else:
            # Original uniqueness-driven generation
            hashes = {puzzle_hash(converted)}
            for _ in range(ARCAugmentRetriesFactor * aug_count):
                aug_name, _map_grid = aug(name)
                augmented = {dest: ARCPuzzle(aug_name, [(_map_grid(input), _map_grid(label)) for (input, label) in puzzle.examples]) for dest, puzzle in converted.items()}
                h = puzzle_hash(augmented)
                if h not in hashes:
                    hashes.add(h)
                    group.append(augmented)
                if len(group) >= aug_count + 1:
                    break
            if len(group) < aug_count + 1:
                print(f"[Puzzle {name}] augmentation not full, only {len(group)}")

    # Append groups
    for dest in dests:
        dest_split, dest_set = dest
        results.setdefault(dest_split, {})
        results[dest_split].setdefault(dest_set, [])
        results[dest_split][dest_set].append([converted[dest] for converted in group])


def load_puzzles_arcagi(config: DataProcessConfig):
    train_examples_dest = ("train", "all")
    test_examples_map = {
        config.test_set_name: [(1.0, ("test", "all"))],
        "_default": [(1.0, ("train", "all"))],
    }

    test_puzzles = {}
    results = {}

    total_puzzles = 0
    for subset_name in config.subsets:
        with open(f"{config.input_file_prefix}_{subset_name}_challenges.json", "r") as f:
            puzzles = json.load(f)

        sols_filename = f"{config.input_file_prefix}_{subset_name}_solutions.json"
        if os.path.isfile(sols_filename):
            with open(sols_filename, "r") as f:
                sols = json.load(f)
            for puzzle_id in puzzles.keys():
                for idx, sol_grid in enumerate(sols[puzzle_id]):
                    puzzles[puzzle_id]["test"][idx]["output"] = sol_grid
        else:
            print(f"{subset_name} solutions not found, filling with dummy")
            for _puzzle_id, puzzle in puzzles.items():
                for example in puzzle["test"]:
                    example.setdefault("output", [[0]])

        puzzles = list(puzzles.items())
        np.random.shuffle(puzzles)

        for idx, (name, puzzle) in enumerate(puzzles):
            fraction = idx / len(puzzles)
            test_examples_dest = None
            for f, dest in test_examples_map.get(subset_name, test_examples_map["_default"]):
                if fraction < f:
                    test_examples_dest = dest
                    break
            assert test_examples_dest is not None

            if test_examples_dest[0] == "test":
                test_puzzles[name] = puzzle

            convert_single_arc_puzzle(results, name, puzzle, config.num_aug, {"train": train_examples_dest, "test": test_examples_dest}, cfg=config)
            total_puzzles += 1

    print(f"Total puzzles: {total_puzzles}")
    return results, test_puzzles


def convert_dataset(config: DataProcessConfig):
    np.random.seed(config.seed)
    data, test_puzzles = load_puzzles_arcagi(config)

    num_identifiers = config.puzzle_identifiers_start
    identifier_map: Dict[str, int] = {}
    for _split_name, split in data.items():
        for _subset_name, subset in split.items():
            for group in subset:
                for puzzle in group:
                    if puzzle.id not in identifier_map:
                        identifier_map[puzzle.id] = num_identifiers
                        num_identifiers += 1
    print(f"Total puzzle IDs (including <blank>): {num_identifiers}")

    for split_name, split in data.items():
        os.makedirs(os.path.join(config.output_dir, split_name), exist_ok=True)

        enable_translational_augment = split_name == "train"
        total_examples = 0
        total_puzzles = 0
        total_groups = 0

        for subset_name, subset in split.items():
            results = {k: [] for k in ["inputs", "labels", "puzzle_identifiers", "puzzle_indices", "group_indices"]}
            results["puzzle_indices"].append(0)
            results["group_indices"].append(0)

            example_id = 0
            puzzle_id = 0

            for group in subset:
                for puzzle in group:
                    no_aug_id = np.random.randint(0, len(puzzle.examples))
                    for _idx_ex, (inp, out) in enumerate(puzzle.examples):
                        inp, out = np_grid_to_seq_translational_augment(inp, out, do_translation=enable_translational_augment and _idx_ex != no_aug_id)
                        results["inputs"].append(inp)
                        results["labels"].append(out)
                        example_id += 1
                        total_examples += 1

                    results["puzzle_indices"].append(example_id)
                    results["puzzle_identifiers"].append(identifier_map[puzzle.id])
                    puzzle_id += 1
                    total_puzzles += 1

                results["group_indices"].append(puzzle_id)
                total_groups += 1

            for k, v in results.items():
                if k in {"inputs", "labels"}:
                    v = np.stack(v, 0)
                else:
                    v = np.array(v, dtype=np.int32)
                np.save(os.path.join(config.output_dir, split_name, f"{subset_name}__{k}.npy"), v)

        metadata = PuzzleDatasetMetadata(
            seq_len=ARCMaxGridSize * ARCMaxGridSize,
            vocab_size=12,
            pad_id=0,
            ignore_label_id=0,
            blank_identifier_id=0,
            num_puzzle_identifiers=num_identifiers,
            total_groups=total_groups,
            mean_puzzle_examples=total_examples / total_puzzles,
            total_puzzles=total_puzzles,
            sets=list(split.keys()),
        )
        with open(os.path.join(config.output_dir, split_name, "dataset.json"), "w") as f:
            json.dump(metadata.model_dump(), f)

    with open(os.path.join(config.output_dir, "identifiers.json"), "w") as f:
        ids_mapping = {v: k for k, v in identifier_map.items()}
        json.dump([ids_mapping.get(i, "<blank>") for i in range(num_identifiers)], f)

    with open(os.path.join(config.output_dir, "test_puzzles.json"), "w") as f:
        json.dump(test_puzzles, f)


@cli.command(singleton=True)
def main(config: DataProcessConfig):
    convert_dataset(config)


if __name__ == "__main__":
    cli()


