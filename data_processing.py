"""
Data Processing and Preprocessing Utilities

This module contains functions for loading, filtering, preprocessing,
and splitting event log data for process mining.
"""

import pandas as pd
import numpy as np
import random
import warnings
import os
from typing import List, Dict, Tuple, Union, Optional


def filter_log_efficiently(log: pd.DataFrame,
               min_len: int = None,
               max_len: int = None,
               n_traces: int = None,
               random_seed: int = None) -> pd.DataFrame:
    """
    Filters the log based on trace length (min_len and max_len) and the number of traces.

    Parameters:
    - log (pd.DataFrame): The event log as a pandas DataFrame.
    - min_len (int, optional): Minimum allowed length of traces. No lower limit if None.
    - max_len (int, optional): Maximum allowed length of traces. No upper limit if None.
    - n_traces (int, optional): Number of traces to include. Includes all if None.
    - random_seed (int, optional): Seed for reproducible random trace selection. No randomness if None.

    Returns:
    - pd.DataFrame: The filtered log as a pandas DataFrame.
    """

    # Filter based on min_len and max_len
    if min_len is not None or max_len is not None:
        trace_lengths = log.groupby('case:concept:name').size().reset_index(name='length')

        if min_len is not None:
            trace_lengths = trace_lengths[trace_lengths['length'] >= min_len]

        if max_len is not None:
            trace_lengths = trace_lengths[trace_lengths['length'] <= max_len]

        accepted_cases = trace_lengths['case:concept:name'].tolist()
    else:
        accepted_cases = log['case:concept:name'].unique()

    # If n_traces is None, return the filtered log
    if n_traces is None:
        return log[log['case:concept:name'].isin(accepted_cases)]

    # If n_traces is specified, limit the number of cases with reproducibility
    if random_seed is not None:
        selected_cases = pd.Series(accepted_cases).sample(n=min(len(accepted_cases), n_traces), random_state=random_seed).tolist()
    else:
        selected_cases = accepted_cases[:n_traces]

    return log[log['case:concept:name'].isin(selected_cases)]


def get_cases(log: pd.DataFrame, unique_variants: bool) -> List[str]:
    """
    Get list of case IDs, optionally filtering to keep only unique variants.

    Args:
        log (pd.DataFrame): Log DataFrame with case:concept:name and concept:name columns
        unique_variants (bool): If True, return only one case per unique sequence variant

    Returns:
        List[str]: List of case IDs
    """
    if not unique_variants:
        return log['case:concept:name'].unique().tolist()

    # Create a DataFrame with case ID and its activity sequence
    sequences = log.groupby('case:concept:name')['concept:name'].agg(tuple).reset_index()
    sequences.columns = ['case:concept:name', 'sequence']

    # Keep first case for each unique sequence
    unique_variant_cases = sequences.drop_duplicates(subset='sequence')['case:concept:name'].tolist()

    return unique_variant_cases


def get_case_variants(log_df: pd.DataFrame) -> Dict[str, Tuple[str, ...]]:
    """
    Creates a mapping of case IDs to their activity sequences.

    Parameters:
    -----------
    log_df : pd.DataFrame
        DataFrame with 'case:concept:name' and 'concept:name' columns

    Returns:
    --------
    Dict[str, Tuple[str, ...]]
        Mapping of case IDs to their activity sequences
    """

    return log_df.groupby('case:concept:name')['concept:name'].agg(tuple).to_dict()


def select_unique_variant_cases(
    cases: List[str],
    case_variants: Dict[str, Tuple[str, ...]],
    n_cases: Union[int, None] = None,
    random_seed: int = 42
) -> List[str]:
    """
    Selects cases ensuring each has a unique variant sequence, with random sampling.

    Parameters:
    -----------
    cases : List[str]
        List of case IDs to select from
    case_variants : Dict[str, Tuple[str, ...]]
        Mapping of case IDs to their variants
    n_cases : Union[int, None]
        Number of cases to select, if None selects all unique variants
    random_seed : int
        Seed for random selection, by default 42

    Returns:
    --------
    List[str]
        Selected cases with unique variants

    Raises:
    -------
    ValueError
        If n_cases is greater than the number of available unique variants
    """
    # Group cases by their variants
    variant_to_cases: Dict[Tuple[str, ...], List[str]] = {}
    for case in cases:
        variant = case_variants[case]
        if variant not in variant_to_cases:
            variant_to_cases[variant] = []
        variant_to_cases[variant].append(case)

    # Set random seed for reproducibility
    random.seed(random_seed)

    # For each variant, randomly select one case
    unique_cases = [random.choice(cases_list) for cases_list in variant_to_cases.values()]

    if n_cases is not None:
        if n_cases > len(unique_cases):
            raise ValueError(f"Requested {n_cases} cases but only {len(unique_cases)} unique variants available")
        # Randomly sample n_cases from the unique cases
        unique_cases = random.sample(unique_cases, n_cases)

    return unique_cases


def train_test_log_split_simplified(
    log_df: pd.DataFrame,
    n_train_traces: int,  # Required parameter
    n_test_traces: Optional[int] = None,  # Optional parameter
    random_seed: int = 42,
    unique_train_variants: bool = False,
    unique_test_variants: bool = False,
    allow_variant_intersection: bool = True
) -> Dict[str, pd.DataFrame]:
    """
    Splits a process log into training and testing sets with detailed variant control.

    Parameters:
    -----------
    log_df : pd.DataFrame
        DataFrame containing the log data with 'case:concept:name' and 'concept:name' columns
    n_train_traces : int
        Number of traces (cases) to include in the training set
    n_test_traces : int, optional
        Number of traces to include in the test set. If None, includes all remaining traces
    random_seed : int
        Random seed for reproducibility
    unique_train_variants : bool
        If True, ensures each variant appears only once in training set
    unique_test_variants : bool
        If True, ensures each variant appears only once in testing set
    allow_variant_intersection : bool
        If False, ensures no variant appears in both train and test sets

    Returns:
    --------
    Dict[str, pd.DataFrame]
        Dictionary containing:
        - 'train_df': Training set DataFrame
        - 'test_df': Testing set DataFrame

    Raises:
    -------
    ValueError
        - If n_train_traces or n_test_traces exceed available cases
        - If the DataFrame doesn't contain required columns
        - If variant constraints cannot be satisfied (except for empty train/test sets,
          which now produce warnings)
    """
    # Input validation
    total_cases = len(log_df['case:concept:name'].unique())

    if not 0 <= n_train_traces < total_cases:
        raise ValueError(f"n_train_traces must be between 0 and {total_cases} (total number of cases)")

    if n_test_traces is not None:
        if not 0 <= n_test_traces <= total_cases - n_train_traces:
            raise ValueError(
                f"n_test_traces must be between 0 and {total_cases - n_train_traces} "
                "(remaining cases after train set selection)"
            )

    required_cols = {'case:concept:name', 'concept:name'}
    if not required_cols.issubset(log_df.columns):
        raise ValueError(f"DataFrame must contain columns: {required_cols}")

    # Set random seed
    random.seed(random_seed)

    # Get all cases and their variants
    all_cases = log_df['case:concept:name'].unique().tolist()
    case_variants = get_case_variants(log_df)
    random.shuffle(all_cases)

    if unique_train_variants or unique_test_variants or not allow_variant_intersection:
        # Handle variant constraints
        if not allow_variant_intersection:
            # Select training cases with unique variants
            train_cases = select_unique_variant_cases(all_cases, case_variants, n_train_traces, random_seed)

            # Select test cases from remaining variants
            train_variants = {case_variants[case] for case in train_cases}
            remaining_cases = [
                case for case in all_cases
                if case_variants[case] not in train_variants
            ]

            test_cases = (
                select_unique_variant_cases(remaining_cases, case_variants, n_test_traces, random_seed)
                if unique_test_variants
                else (random.sample(remaining_cases, n_test_traces) if n_test_traces is not None else remaining_cases)
            )
        else:
            # Randomly select cases for training and testing
            # For train set: first get unique variants if needed
            if unique_train_variants:
                train_cases = select_unique_variant_cases(all_cases, case_variants, n_train_traces, random_seed)
                if len(train_cases) < n_train_traces:
                    raise ValueError(
                        f"Could not find {n_train_traces} unique variants for training set. "
                        f"Only {len(train_cases)} unique variants available."
                    )
            else:
                train_cases = random.sample(all_cases, n_train_traces)

            # Get remaining cases for test set
            remaining_cases = [case for case in all_cases if case not in train_cases]

            # For test set: handle unique variants if needed
            if unique_test_variants:
                if n_test_traces is not None:
                    test_cases = select_unique_variant_cases(remaining_cases, case_variants, n_test_traces, random_seed)
                    if len(test_cases) < n_test_traces:
                        raise ValueError(
                            f"Could not find {n_test_traces} unique variants for test set. "
                            f"Only {len(test_cases)} unique variants available in remaining cases."
                        )
                else:
                    test_cases = select_unique_variant_cases(remaining_cases, case_variants, random_seed=random_seed)
            else:
                if n_test_traces is not None:
                    test_cases = random.sample(remaining_cases, n_test_traces)
                else:
                    test_cases = remaining_cases
    else:
        # Simple split without variant constraints
        train_cases = random.sample(all_cases, n_train_traces)
        remaining_cases = [case for case in all_cases if case not in train_cases]

        if n_test_traces is not None:
            test_cases = random.sample(remaining_cases, n_test_traces)
        else:
            test_cases = remaining_cases

    # Create final DataFrames
    train_df = log_df[log_df['case:concept:name'].isin(train_cases)].copy()
    test_df = log_df[log_df['case:concept:name'].isin(test_cases)].copy()

    # Validate results: Warn instead of raising an error if one of the sets is empty.
    if len(train_df) == 0 or len(test_df) == 0:
        warnings.warn("Resulted in an empty train or test set due to variant constraints. "
                      "Returning the DataFrames as-is.", UserWarning)

    return {
        'train_df': train_df,
        'test_df': test_df
    }


def get_dataset_statistics(df: pd.DataFrame, label: str = "") -> Dict[str, Union[int, float]]:
    """
    Calculate and return comprehensive dataset statistics including trace variants and length metrics.

    Args:
        df (pd.DataFrame): Input DataFrame with 'case:concept:name' and 'concept:name' columns
        label (str): Label for logging purposes

    Returns:
        Dict[str, Union[int, float]]: Dictionary containing:
            - n_traces: Number of traces
            - n_activities: Number of unique activities
            - n_variants: Number of unique trace variants
            - variant_trace_ratio: Ratio of variants to traces
            - avg_trace_length: Average length of traces
            - median_trace_length: Median length of traces
            - min_trace_length: Minimum trace length
            - max_trace_length: Maximum trace length
            - std_trace_length: Standard deviation of trace lengths

    Raises:
        ValueError: If required columns are missing in the DataFrame
    """
    # Input validation
    required_cols = ['case:concept:name', 'concept:name']
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"DataFrame must contain columns: {required_cols}")

    # Check if the DataFrame is empty
    if df.empty:
        warnings.warn("The input DataFrame is empty. Returning default statistics.", UserWarning)
        # Return default statistics
        stats = {
            'n_traces': 0,
            'n_activities': 0,
            'n_variants': 0,
            'variant_trace_ratio': np.nan,  # undefined when there are no traces
            'avg_trace_length': np.nan,
            'median_trace_length': np.nan,
            'min_trace_length': np.nan,
            'max_trace_length': np.nan,
            'std_trace_length': np.nan
        }
        print(f"\n{label} Dataset Statistics:")
        print("The dataset is empty. No statistics to display.")
        return stats

    # Basic statistics
    n_traces = df['case:concept:name'].nunique()
    n_activities = df['concept:name'].nunique()

    # Calculate unique variants
    variants = df.groupby('case:concept:name')['concept:name'].agg(tuple)
    n_variants = len(set(variants))
    # Safe division: if n_traces is zero (should not happen here), set ratio to NaN
    variant_trace_ratio = n_variants / n_traces if n_traces > 0 else np.nan

    # Calculate trace length statistics
    trace_lengths = df.groupby('case:concept:name').size()
    avg_length = trace_lengths.mean()
    min_length = trace_lengths.min()
    max_length = trace_lengths.max()

    # Print detailed statistics
    print(f"{label} Dataset Statistics:")
    print(f"Number of traces: {n_traces}")
    print(f"Number of unique activities: {n_activities}")
    print(f"Number of unique trace variants: {n_variants}")

    print("\nTrace Length Statistics:")
    print(f"Average length: {avg_length:.2f}")
    print(f"Min length: {min_length}")
    print(f"Max length: {max_length}\n")

    return {
        'n_traces': n_traces,
        'n_activities': n_activities,
        'n_variants': n_variants,
        'variant_trace_ratio': variant_trace_ratio,
        'avg_trace_length': avg_length,
        'min_trace_length': min_length,
        'max_trace_length': max_length,
    }


def load_and_preprocess_log(
    df_name: str,
    min_len: int = None,
    max_len: int = None,
    n_traces: int = None,
    random_seed: int = None,
    path: str = None,
    subfolder: str = None,
    max_samples_per_activity: Optional[int] = None,
    stats: Optional[Dict] = None  # Pass the stats dict as reference
) -> Tuple[pd.DataFrame, Dict]:
    """
    Loads, preprocesses, and filters an event log with optional activity sampling.

    Parameters:
    - df_name (str): The filename of the CSV file to load.
    - min_len (int, optional): Minimum allowed length of traces for filtering.
    - max_len (int, optional): Maximum allowed length of traces for filtering.
    - n_traces (int, optional): Number of traces to include after filtering.
    - random_seed (int, optional): Seed for reproducible trace selection.
    - path (str, optional): The base path to the dataset directory.
    - subfolder (str, optional): Subfolder within the base path where the dataset resides.
    - max_samples_per_activity (int, optional): Maximum sequential occurrences of each activity in traces.
    - stats (Dict, optional): Dictionary to store statistics if provided.

    Returns:
    - Tuple[pd.DataFrame, Dict]: The preprocessed DataFrame and mapping dictionary
    """
    # Construct the full file path
    if path:
        full_path = os.path.join(path, subfolder) if subfolder else path
        file_path = os.path.join(full_path, df_name)
    else:
        file_path = df_name

    # Load the DataFrame from CSV
    df = pd.read_csv(file_path)

    # Keep only the required columns
    columns_to_keep = ['case:concept:name', 'concept:name']
    df = df[columns_to_keep]

    if stats is not None:
        stats['original'] = get_dataset_statistics(df, "Original")
        case_lengths = get_case_lengths(df)
        stats['original'].update({
            'avg_trace_length': case_lengths['length'].mean(),
            'median_trace_length': case_lengths['length'].median(),
            'max_trace_length': case_lengths['length'].max(),
            'min_trace_length': case_lengths['length'].min()
        })

    # Map strings to string numbers
    df, map_dict = map_columns_to_sequential_ids(df, return_map=True)

    # Assign unique numeric identifiers to each case
    df['case:concept:name'] = df.groupby('case:concept:name').ngroup().astype(str)

    # Apply activity sampling if specified
    if max_samples_per_activity is not None:
        df = sample_trace_activities(df, max_samples_per_activity)
        if stats is not None:
            stats['after_sampling'] = get_dataset_statistics(df, "After Sampling")
            case_lengths = get_case_lengths(df)
            stats['after_sampling'].update({
                'avg_trace_length': case_lengths['length'].mean(),
                'median_trace_length': case_lengths['length'].median(),
                'max_trace_length': case_lengths['length'].max(),
                'min_trace_length': case_lengths['length'].min()
            })

    # Filter the DataFrame based on trace length and number of traces
    df_filtered = filter_log_efficiently(df, min_len=min_len, max_len=max_len,
                                       n_traces=n_traces, random_seed=random_seed)

    if stats is not None:
        stats['final'] = get_dataset_statistics(df_filtered, "After Length Filtering")
        case_lengths = get_case_lengths(df_filtered)
        stats['final'].update({
            'avg_trace_length': case_lengths['length'].mean(),
            'median_trace_length': case_lengths['length'].median(),
            'max_trace_length': case_lengths['length'].max(),
            'min_trace_length': case_lengths['length'].min()
        })

    return df_filtered, map_dict


def map_columns_to_sequential_ids(
    df: pd.DataFrame,
    return_map: bool = False
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, dict]]:
    """
    Maps both 'case:concept:name' and 'concept:name' columns to sequential string integers.
    Each unique value in each column gets a sequential ID starting from '0'.
    If return_map is True, returns the mapping dictionary for 'concept:name' only.

    Args:
        df: DataFrame containing both 'case:concept:name' and 'concept:name' columns
        return_map: If True, returns both DataFrame and the concept:name mapping dictionary

    Returns:
        DataFrame with sequential string integers in both columns,
        optionally with the mapping dictionary for concept:name column

    Example:
        Input:
            case:concept:name: ['A', 'B', 'A', 'C']
            concept:name: ['register', 'review', 'register', 'approve']
        Output:
            case:concept:name: ['0', '1', '0', '2']
            concept:name: ['0', '1', '0', '2']
    """
    if not {'case:concept:name', 'concept:name'}.issubset(df.columns):
        raise KeyError("DataFrame must contain both 'case:concept:name' and 'concept:name' columns")

    result_df = df.copy()

    # Map case:concept:name column
    unique_cases = pd.unique(result_df['case:concept:name'])
    case_map = {case: str(i) for i, case in enumerate(unique_cases)}
    result_df['case:concept:name'] = result_df['case:concept:name'].map(case_map)

    # Map concept:name column
    unique_activities = pd.unique(result_df['concept:name'])
    activity_map = {activity: str(i) for i, activity in enumerate(unique_activities)}
    result_df['concept:name'] = result_df['concept:name'].map(activity_map)

    return (result_df, activity_map) if return_map else result_df


def sample_trace_activities(
    df: pd.DataFrame,
    max_samples_per_activity: int
) -> pd.DataFrame:
    """
    Samples up to `max_samples_per_activity` consecutive activities for each unique activity
    within every trace, preserving the sequential structure.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame containing columns 'case:concept:name' and 'concept:name'.
    max_samples_per_activity : int
        Maximum number of consecutive samples per activity within a trace.

    Returns
    -------
    pd.DataFrame
        DataFrame containing the sampled activities, maintaining the input columns.

    Raises
    ------
    ValueError
        If `max_samples_per_activity` < 1, or if required columns are missing.

    Example
    -------
    >>> df = pd.DataFrame({
    ...     'case:concept:name': [0, 0, 0, 0, 0],
    ...     'concept:name': ['a', 'a', 'a', 'b', 'b']
    ... })
    >>> sample_trace_activities(df, max_samples_per_activity=2)
       case:concept:name concept:name
    0                 0            a
    1                 0            a
    2                 0            b
    3                 0            b
    """
    if max_samples_per_activity < 1:
        raise ValueError("max_samples_per_activity must be at least 1.")

    required_cols = ['case:concept:name', 'concept:name']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"DataFrame must contain columns: {required_cols} (missing: {missing_cols})")

    sampled_case_ids: List = []
    sampled_activities: List = []

    for case_id, group in df.groupby('case:concept:name', sort=False):
        prev_activity = None
        count = 0

        for activity in group['concept:name']:
            if activity != prev_activity:
                count = 0  # Reset for a new activity group
            if count < max_samples_per_activity:
                sampled_case_ids.append(case_id)
                sampled_activities.append(activity)
                count += 1
            prev_activity = activity

    return pd.DataFrame({
        'case:concept:name': sampled_case_ids,
        'concept:name': sampled_activities
    })


def get_case_lengths(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates the length (number of activities) for each case in the log.

    Args:
        df (pd.DataFrame): The input DataFrame with columns 'case:concept:name' and 'concept:name'.

    Returns:
        pd.DataFrame: A DataFrame with two columns:
                     - 'case:concept:name': the case ID
                     - 'length': the number of activities in that case

    Raises:
        ValueError: If required columns are missing.

    Example:
        >>> df = pd.DataFrame({
        ...     'case:concept:name': [0, 0, 0, 1, 1],
        ...     'concept:name': ['a', 'b', 'c', 'd', 'e']
        ... })
        >>> get_case_lengths(df)
           case:concept:name  length
        0                 0       3
        1                 1       2
    """
    # Input validation
    if 'case:concept:name' not in df.columns:
        raise ValueError("DataFrame must contain column: 'case:concept:name'")

    # Group by case ID and count activities
    case_lengths = df.groupby('case:concept:name').size().reset_index()
    case_lengths.columns = ['case:concept:name', 'length']

    return case_lengths
