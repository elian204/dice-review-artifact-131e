"""
Window-Based Conformance Checking Implementation

This module contains the implementation of the window-based conformance checking
algorithm with memoization and backtracking support.
"""

import pandas as pd
import numpy as np
import copy
import math
from heapq import heappush, heappop
from collections import defaultdict, deque, Counter
from typing import Dict, List, Tuple, Any, Optional, Set
from dataclasses import dataclass

# Import custom classes
from petri_net_classes import PetriNet, Place, Transition, Arc, Marking, search_node_new, AStarSearchNode, ReachNode
from model_utils import construct_trace_model


def split_dataframe(df, window_len, overlap=0):
    if overlap >= window_len:
        raise ValueError("Overlap must be smaller than window length")

    step_size = window_len - overlap
    return [df[i:i + window_len] for i in range(0, df.shape[0], step_size)]


class MarkingAncestorNode():
    def __init__(self, ancestor_marking_node, dist, alignment):
        self.ancestor_marking = ancestor_marking_node
        self.dist = dist
        self.alignment = alignment if alignment is not None else []


class ConformanceMemo:
    """
    A memo for storing alignments computed on subtraces.

    The memo is organized as a double-indexed dictionary:

        {
            subtrace_tuple: {
                initial_marking: (alignment, final_marking, final_node.dist, final_node.nodes_opened),
                ...
            },
            ...
        }

    Where:
      - subtrace_tuple is a tuple of activity labels representing a contiguous subtrace.
      - initial_marking (as a key) is the Marking corresponding to the beginning of the alignment.
      - The stored value is a tuple containing:
            (alignment, final_marking, final_node.dist, final_node.nodes_opened)
        with:
            - alignment: A list of Transition objects computed for that subtrace.
            - final_marking: The model marking (a Marking object whose attribute is now 'places') at the end of the alignment.
            - final_node.dist: The distance value associated with the final search node.
            - final_node.nodes_opened: The number of nodes opened (as recorded in the final search node).
    """

    def __init__(self, window_length: Optional[int], n_model_places: int):
        """
        Initialize a new ConformanceMemo with the specified window length and number of model places.

        Args:
            window_length: The length of the sliding window for subtraces. If None, it will be set to a large value
                         to effectively use the full trace length.
            n_model_places: The number of places in the process model.

        Raises:
            ValueError: If window_length is not None and not a positive integer.
        """
        if window_length is not None and (not isinstance(window_length, int) or window_length <= 0):
            raise ValueError("Window length must be None or a positive integer")

        # If window_length is None, use a large value to effectively use the full trace length
        self.window_length = window_length if window_length is not None else 1000000
        self.cache: Dict[Tuple[str, ...], Dict[Marking, Tuple[List[Transition], Marking]]] = {}
        self.n_model_places = n_model_places
        self.hits = 0
        self.misses = 0

    def remove_alignment(self, subtrace_df: pd.DataFrame, initial_marking: Marking) -> None:
        """
        Removes a stored alignment for the given subtrace and initial marking.

        Args:
            subtrace_df: A DataFrame containing the 'concept:name' column with activity labels.
            initial_marking: The initial Marking corresponding to the beginning of the alignment.

        Raises:
            ValueError: If subtrace_df is empty or does not contain the required 'concept:name' column.
        """
        if subtrace_df.empty:
            raise ValueError("Subtrace DataFrame is empty")

        if "concept:name" not in subtrace_df.columns:
            raise ValueError("DataFrame must contain a 'concept:name' column")

        key = tuple(subtrace_df["concept:name"].tolist())
        if not key:
            raise ValueError("Subtrace is empty")

        if key in self.cache and initial_marking in self.cache[key]:
            del self.cache[key][initial_marking]
            # If no more alignments for this subtrace, remove the subtrace entry
            if not self.cache[key]:
                del self.cache[key]

    def print_stats(self):
        # Count the total number of subtraces (keys)
        num_subtraces = len(self.cache)
        # Count total alignments stored
        total_alignments = sum(len(subcache) for subcache in self.cache.values())
        print("ConformanceMemo Statistics:")
        print(f"  Window Length      : {self.window_length}")
        print(f"  Model Places       : {self.n_model_places}")
        print(f"  Cache Subtraces    : {num_subtraces}")
        print(f"  Total Alignments   : {total_alignments}")
        print(f"  Cache Hits         : {self.hits}")
        print(f"  Cache Misses       : {self.misses}")


    def add_alignment(self, subtrace_df: pd.DataFrame, alignment: List[Transition],
                      marking_pair: List[Marking], nodes_opened: int) -> None:
        """
        Stores the computed alignment and its final marking (plus additional final node information)
        for a given subtrace in a cache using a double-index. The double-index consists of:
          - Outer key: the subtrace represented as a tuple of activity labels (from the 'concept:name' column).
          - Inner key: the initial marking of the alignment.

        The stored value is a tuple:
            (alignment, final_marking, alignment_cost, nodes_opened)
        where:
          - alignment is the list of Transition objects representing the computed alignment.
          - final_marking is the Marking object corresponding to the final state.
          - alignment_cost is the total cost of the alignment computed from the transitions.
          - nodes_opened is the number of nodes opened during the search.

        Args:
            subtrace_df: A DataFrame that must contain a 'concept:name' column with activity labels.
            alignment: A list of Transition objects representing the computed alignment.
            marking_pair: A list or tuple containing exactly two Marking objects: [initial_marking, final_marking].
            nodes_opened: The number of nodes opened during the search.

        Raises:
            ValueError: If the subtrace DataFrame is empty, missing the 'concept:name' column,
                        or if marking_pair does not contain exactly two Marking objects.
        """
        if subtrace_df.empty:
            raise ValueError("Subtrace DataFrame is empty")

        if "concept:name" not in subtrace_df.columns:
            raise ValueError("DataFrame must contain a 'concept:name' column")

        if not marking_pair or len(marking_pair) != 2:
            raise ValueError("Marking pair must contain exactly 2 markings: initial and final")

        key = tuple(subtrace_df["concept:name"].tolist())
        if len(key) == 0:
            raise ValueError("Subtrace is empty")

        initial_marking = marking_pair[0]
        final_marking = marking_pair[1]

        # Compute the total cost of the alignment
        alignment_cost = sum(transition.weight for transition in alignment)

        if key not in self.cache:
            self.cache[key] = {}

        if initial_marking not in self.cache[key]:
            self.cache[key][initial_marking] = (
                alignment,
                final_marking,
                alignment_cost,
                nodes_opened
            )


    def lookup_alignment(self, subtrace_df: pd.DataFrame, initial_marking: Marking) -> Optional[Tuple[List[Transition], Marking, float, int]]:
        """
        Retrieves a stored alignment (along with its final marking and additional final node information)
        for the given subtrace and initial marking.

        Args:
            subtrace_df: A DataFrame containing the 'concept:name' column with activity labels.
            initial_marking: The initial Marking corresponding to the beginning of the alignment.

        Returns:
            A tuple (alignment, final_marking, final_node_dist, final_node_nodes_opened) if found,
            where:
                - alignment is a list of Transition objects computed for the subtrace,
                - final_marking is the Marking at the end of the alignment,
                - final_node_dist is the distance of the final search node,
                - final_node_nodes_opened is the number of nodes opened recorded in the final search node.
            If no entry exists, returns None.

        Raises:
            ValueError: If subtrace_df is empty or does not contain the required 'concept:name' column.
        """
        if subtrace_df.empty:
            raise ValueError("Subtrace DataFrame is empty")

        if "concept:name" not in subtrace_df.columns:
            raise ValueError("DataFrame must contain a 'concept:name' column")

        key = tuple(subtrace_df["concept:name"].tolist())
        if not key:
            raise ValueError("Subtrace is empty")

        if key in self.cache and initial_marking in self.cache[key]:
            self.hits += 1
            # Unpack the stored tuple: (alignment, final_marking, final_node.dist, final_node.nodes_opened)
            return self.cache[key][initial_marking]

        self.misses += 1
        return None


    def cross_update(self, prev_subtrace_df: pd.DataFrame, current_subtrace_df: pd.DataFrame,
                     prev_alignment: List[Transition], curr_alignment: List[Transition],
                     prev_nodes_list: List[Marking], curr_nodes_list: List[Marking]) -> None:
        """
        Performs a cross update using alignment information from a previous subtrace and the current one.

        It attempts to create overlapping full windows (of length window_length) if they are not already
        present in the cache. This is done by combining parts of the previous alignment (and corresponding
        search nodes) with parts of the current alignment (and corresponding search nodes). The function
        checks for the existence of a candidate overlapping window using a candidate initial marking derived
        from the previous nodes list; if not already present, it calls compute_cross_alignment to compute the
        full combined alignment and final node information.

        Args:
            prev_subtrace_df: DataFrame containing the previous subtrace.
            current_subtrace_df: DataFrame containing the current subtrace.
            prev_alignment: List of Transition objects representing the alignment for the previous subtrace.
            curr_alignment: List of Transition objects representing the alignment for the current subtrace.
            prev_nodes_list: List of search_node_new objects corresponding to the previous alignment.
            curr_nodes_list: List of search_node_new objects corresponding to the current alignment.

        Raises:
            ValueError: If any DataFrame is empty or missing the required 'concept:name' column, or if the
                        alignments or nodes lists are empty, or if the nodes lists do not match the expected lengths.
        """
        if prev_subtrace_df.empty or current_subtrace_df.empty:
            raise ValueError("Subtrace DataFrames cannot be empty")

        if "concept:name" not in prev_subtrace_df.columns or "concept:name" not in current_subtrace_df.columns:
            raise ValueError("DataFrames must contain a 'concept:name' column")

        if not prev_alignment or not curr_alignment:
            raise ValueError("Alignments cannot be empty")

        if not prev_nodes_list or not curr_nodes_list:
            raise ValueError("Marking lists cannot be empty")

        prev_key = tuple(prev_subtrace_df["concept:name"].tolist())
        curr_key = tuple(current_subtrace_df["concept:name"].tolist())

        # Only proceed if the previous window is full-length
        if len(prev_key) != self.window_length:
            return

        # Validate marking list lengths relative to their alignments
        if len(prev_nodes_list) != len(prev_alignment) + 1:
            raise ValueError(f"Previous marking list length mismatch: {len(prev_nodes_list)} != {len(prev_alignment) + 1}")
        if len(curr_nodes_list) != len(curr_alignment) + 1:
            raise ValueError(f"Current marking list length mismatch: {len(curr_nodes_list)} != {len(curr_alignment) + 1}")

        curr_length = len(curr_key)

        # Iterate over different splits of the window between the previous and current subtraces
        for elements_from_curr in range(1, min(curr_length + 1, self.window_length)):
            elements_from_prev = self.window_length - elements_from_curr

            # Ensure there are enough elements in the previous subtrace
            if elements_from_prev > len(prev_key) or elements_from_prev <= 0:
                continue

            # Create the new key by combining the tail of prev_key with the head of curr_key
            new_key = prev_key[-elements_from_prev:] + curr_key[:elements_from_curr]

            # Compute the initial marking cheaply from the previous alignment
            first_activity = new_key[0]
            start_idx = next(
                (i for i, transition in enumerate(prev_alignment)
                 if transition.label == first_activity and transition.move_type in ('sync', 'trace')),
                None
            )
            if start_idx is None:
                print(f"Could not find transition for first activity '{first_activity}' in previous alignment")
                continue
            initial_node = prev_nodes_list[start_idx]
            initial_marking = Marking(initial_node.marking.places[:self.n_model_places])

            # Skip computation if the window already exists in the cache
            if new_key in self.cache and initial_marking in self.cache[new_key]:
                continue

            try:
                new_alignment, new_final_marking, new_nodes_lst = self.compute_cross_alignment(
                    prev_subtrace_df, current_subtrace_df,
                    elements_from_prev, elements_from_curr,
                    prev_alignment, curr_alignment,
                    prev_nodes_list, curr_nodes_list
                )

                # Add the new alignment to the cache
                new_df = pd.DataFrame({"concept:name": list(new_key)})
                self.add_alignment(new_df, new_alignment, [initial_marking, new_final_marking], new_nodes_lst)

            except ValueError as e:
                print(f"Error in cross update for elements_from_prev={elements_from_prev} and elements_from_curr={elements_from_curr}: {e}")
                continue


    def compute_cross_alignment(
        self,
        prev_df: pd.DataFrame,
        curr_df: pd.DataFrame,
        elements_from_prev: int,
        elements_from_curr: int,
        prev_alignment: List[Transition],
        curr_alignment: List[Transition],
        prev_nodes_list: List[search_node_new],
        curr_nodes_list: List[search_node_new]
    ) -> Tuple[List[Transition], Marking, List[search_node_new]]:
        """
        Compute the cross alignment and final node information for an overlapping window.

        Constructs a target subtrace by taking the last `elements_from_prev` activities from the
        previous subtrace and the first `elements_from_curr` activities from the current subtrace.
        It then computes a combined alignment by concatenating the corresponding portions of the
        previous and current alignments. Additionally, it adjusts the distances and nodes_opened
        attributes of the nodes from the two subtraces to create a new final search node list.

        Args:
            prev_df: DataFrame containing the previous subtrace.
            curr_df: DataFrame containing the current subtrace.
            elements_from_prev: Number of activities to take from the end of the previous subtrace.
            elements_from_curr: Number of activities to take from the beginning of the current subtrace.
            prev_alignment: List of Transition objects corresponding to prev_df.
            curr_alignment: List of Transition objects corresponding to curr_df.
            prev_nodes_list: List of search_node_new objects corresponding to the previous alignment.
            curr_nodes_list: List of search_node_new objects corresponding to the current alignment.

        Returns:
            A tuple (combined_alignment, final_marking, combined_nodes_list) where:
              - combined_alignment is the list of Transition objects for the overlapping window.
              - final_marking is the final Marking derived from the current alignment.
              - combined_nodes_list is the new search node list with adjusted distance and nodes_opened.

        Raises:
            ValueError: If input validations fail (e.g. invalid element counts, empty keys,
                        alignments, or nodes lists, or if list lengths do not match expectations).
        """
        # Validate element counts
        if elements_from_prev <= 0 or elements_from_curr <= 0 or (elements_from_prev + elements_from_curr) != self.window_length:
            raise ValueError("Invalid element counts: must be positive and sum to the full window length.")

        # Build keys from the 'concept:name' columns of the dataframes
        prev_key = tuple(prev_df["concept:name"].tolist())
        curr_key = tuple(curr_df["concept:name"].tolist())
        if not prev_key or not curr_key:
            raise ValueError("Empty keys are not allowed.")

        # Validate alignments and nodes lists
        if not prev_alignment or not curr_alignment:
            raise ValueError("Empty alignments are not allowed.")
        if not prev_nodes_list or not curr_nodes_list:
            raise ValueError("Empty nodes lists are not allowed.")
        if len(prev_nodes_list) != len(prev_alignment) + 1:
            raise ValueError(f"Previous nodes list length mismatch: {len(prev_nodes_list)} != {len(prev_alignment) + 1}")
        if len(curr_nodes_list) != len(curr_alignment) + 1:
            raise ValueError(f"Current nodes list length mismatch: {len(curr_nodes_list)} != {len(curr_alignment) + 1}")

        # Construct the target subtrace key
        new_key = prev_key[-elements_from_prev:] + curr_key[:elements_from_curr]
        if len(new_key) != self.window_length:
            raise ValueError(f"Target subtrace length mismatch: {len(new_key)} != {self.window_length}")

        # Identify the transition in curr_alignment for the last activity in new_key
        last_activity = new_key[-1]
        end_idx = None
        for i, transition in enumerate(curr_alignment):
            if transition.label == last_activity and transition.move_type in ('sync', 'trace'):
                end_idx = i
                break
        if end_idx is None:
            raise ValueError(f"Could not find transition for last activity '{last_activity}' in current alignment.")
        if end_idx + 1 >= len(curr_nodes_list):
            raise ValueError("Current nodes list is too short for the computed end index.")

        # Derive the final marking from the current nodes list
        curr_final_node = curr_nodes_list[end_idx + 1]
        final_marking = Marking(curr_final_node.marking.places[:self.n_model_places])

        # Identify the transition in prev_alignment for the first activity in new_key
        first_activity = new_key[0]
        start_idx = None
        for i, transition in enumerate(prev_alignment):
            if transition.label == first_activity and transition.move_type in ('sync', 'trace'):
                start_idx = i
                break
        if start_idx is None:
            raise ValueError(f"Could not find transition for first activity '{first_activity}' in previous alignment.")

        # IMPORTANT: Deep copy the nodes sublists to avoid modifying the original objects.
        prev_nodes_sublist = copy.deepcopy(prev_nodes_list[start_idx:])
        curr_nodes_sublist = copy.deepcopy(curr_nodes_list[:end_idx + 2])

        # Normalize the previous nodes relative to the first node in the sublist
        ref_node = prev_nodes_sublist[0]
        for node in prev_nodes_sublist:
            node.dist -= ref_node.dist
            node.nodes_opened -= ref_node.nodes_opened

        # Compute cumulative adjustments from the last previous node
        cumulative_dist = prev_nodes_sublist[-1].dist
        cumulative_nodes = prev_nodes_sublist[-1].nodes_opened

        # Adjust the current nodes using the cumulative adjustments
        for node in curr_nodes_sublist:
            node.dist += cumulative_dist
            node.nodes_opened += cumulative_nodes

        # Remove the duplicate node at the junction (last node from previous sublist)
        prev_nodes_sublist.pop()

        # Combine the nodes lists and alignment parts
        combined_nodes_list = prev_nodes_sublist + curr_nodes_sublist
        combined_alignment = prev_alignment[start_idx:] + curr_alignment[:end_idx + 1]

        return combined_alignment, final_marking, combined_nodes_list



    def get_statistics(self) -> Dict[str, float]:
        """
        Returns statistics about the memo usage.

        Returns:
            Dictionary containing hits, misses, hit ratio, and number of unique entries.
        """
        total_entries = sum(len(inner) for inner in self.cache.values())
        total_lookups = self.hits + self.misses

        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_ratio": self.hits / total_lookups if total_lookups > 0 else 0,
            "unique_entries": total_entries
        }

    def get_all_keys(self) -> Set[Tuple[str, ...]]:
        """
        Returns all subtrace keys stored in the memo.

        Returns:
            Set of all subtrace tuples used as keys in the memo.
        """
        return set(self.cache.keys())

    def clear(self) -> None:
        """Clears the memo cache and resets statistics."""
        self.cache.clear()
        self.hits = 0
        self.misses = 0



class SyncProduct(PetriNet):

    def __init__(self, net, trace_model, cost_function=None, init_mark=None,
                 final_mark=None, fancy_cost_function=None):

        super().__init__()
        net.assign_model_transitions_move_type()
        trace_model.assign_trace_transitions_move_type()

        self.net = net
        self.trace_model = trace_model
        self.trace_transitions = pd.DataFrame(
            {'concept:name': [t.label for t in trace_model.transitions]}
        )

        self.places = self.net.places + self.trace_model.places
        self.transitions = self.net.transitions + self.trace_model.transitions
        self.arcs = self.net.arcs + self.trace_model.arcs

        new_sync_transitions = self.net._generate_all_sync_transitions(self.trace_model, cost_function)
        self.add_transitions_with_arcs(new_sync_transitions)
        self.update_sync_product_trans_names()

        self.places_indices = {place.name: idx for idx, place in enumerate(self.places)}
        self.transitions_indices = {transition.name: idx for idx, transition in enumerate(self.transitions)}
        self._incidence_matrix = None  # Initialize as None
        self._consumption_matrix = None

        try:
            import gurobipy as gp
            from gurobipy import GRB
            GUROBI_AVAILABLE = True
            self.gp = gp
            self.GRB = gp.GRB
        except ImportError:
            GUROBI_AVAILABLE = False

        if fancy_cost_function is not None and cost_function is not None:
            raise ValueError("Both cost function and fancy cost function are not None")

        if fancy_cost_function is not None:
            for t in self.transitions:
                t.weight = fancy_cost_function(t)

        self.init_mark = Marking(self.net.init_mark.places + self.trace_model.init_mark.places) if init_mark is None else init_mark
        self.final_mark = Marking(self.net.final_mark.places + self.trace_model.final_mark.places) if final_mark is None else final_mark

    def __deepcopy__(self, memo):
        """Custom deepcopy implementation to handle circular references."""
        if id(self) in memo:
            return memo[id(self)]

        # Use parent class __deepcopy__ to handle basic PetriNet properties
        dup = super().__deepcopy__(memo)

        # Copy SyncProduct-specific attributes
        dup.net = copy.deepcopy(self.net, memo)
        dup.trace_model = copy.deepcopy(self.trace_model, memo)

        return dup

    def update_sync_product_trans_names(self, sync_product=None):
        if sync_product is None:
            transitions = self.transitions
        else:
            transitions = sync_product.transitions

        for trans in transitions:
            if trans.move_type == 'model':
                if not hasattr(self.net, '_sync_names_updated') or not self.net._sync_names_updated:
                    trans.name = f'(>>, {trans.name})'
            elif trans.move_type == 'trace':
                trans.name = f'({trans.name}, >>)'
            else:
                trans.name = f'({trans.name}, {trans.name})'

        if not hasattr(self.net, '_sync_names_updated'):
            self.net._sync_names_updated = True

        transitions_indices = {transitions[i].name: i for i in range(len(transitions))}

        if sync_product is not None:
            sync_product.transitions_indices = transitions_indices
            return sync_product
        else:
            self.transitions_indices = transitions_indices

    def get_mandatory_transitions(self, marking):
        """
        Get the set of mandatory transitions for a given marking.

        Args:
            marking: The marking to check for mandatory transitions

        Returns:
            set: Set of mandatory transition labels
        """
        # Extract the net places from the marking (first part of the marking)
        net_places = marking.places[:len(self.net.places)]

        # Look up mandatory transitions in the net's mandatory_transitions_map
        if hasattr(self.net, 'mandatory_transitions_map') and net_places in self.net.mandatory_transitions_map:
            return self.net.mandatory_transitions_map[net_places]

        # If no mandatory transitions map or marking not found, return empty set
        return set()

    def estimate_alignment_heuristic(self, new_marking, trace_activities_multiset=None, tight_breaking_factor=1.00001):
        """
        Estimates the heuristic alignment cost based on the remaining activities in trace_activities_multiset
        and missing mandatory transitions associated with new_marking.

        Args:
            new_marking (Marking): A Marking object representing the current state.
            trace_activities_multiset (Counter): A Counter object representing the frequency of activities in the trace.
            tight_breaking_factor (float): A factor to prioritize synchronous moves over nonsynchronous moves.

        Returns:
            float: The estimated heuristic cost based on remaining activity counts and missing mandatory transitions.
        """

        # Get the set of mandatory model moves that should occur
        mandatory_model_moves = self.get_mandatory_transitions(new_marking)

        if trace_activities_multiset is None:
            # If trace_activities_multiset is None, consider only the missing required transitions
            missing_required_transitions = mandatory_model_moves
            return len(missing_required_transitions) * tight_breaking_factor

        net_places = new_marking.places[:len(self.net.places)]

        if net_places not in self.net.alive_transitions_map:
            raise KeyError(f"Marking place '{net_places}' not found in net's alive_transitions_map dictionary.")

        reachable_transitions = self.net.alive_transitions_map[net_places]['reachable_transitions']
        temp_multiset = trace_activities_multiset.copy()

        # Remove reachable transitions from the multiset of trace activities
        for t_label in list(temp_multiset.keys()):
            if t_label in reachable_transitions:
                del temp_multiset[t_label]

        heuristic_log_moves_cost = sum(temp_multiset.values())

        # Identify missing required transitions by checking those not in the remaining trace
        missing_required_transitions = mandatory_model_moves - set(trace_activities_multiset.keys())

        return heuristic_log_moves_cost + len(missing_required_transitions) * tight_breaking_factor


    def construct_synchronous_product(self, trace_model, cost_function, net_init_mark=None, net_final_mark=None):
        return SyncProduct(net=self, trace_model=trace_model, cost_function=cost_function,
                           net_init_mark=net_init_mark, net_final_mark=net_final_mark)


    def conformance_checking(self, trace_model, hist_prob_dict=None, lamda=0.5,
                             partial_conformance=False, return_net_final_marking=False):

        sync_prod = self.construct_synchronous_product(trace_model, self.cost_function)

        return sync_prod._dijkstra_no_rg_construct(prob_dict=hist_prob_dict, lamda=lamda,
                                                   partial_conformance=partial_conformance,
                                                   return_net_final_marking=return_net_final_marking)



    def _dijkstra_no_rg_construct(self, prob_dict=None, lamda=0.5, partial_conformance=False,
                                  return_net_final_marking=False, n_unique_final_markings=1,
                                  overlap_size=0, trace_activities_multiset=None,
                                  use_heuristic_distance=False, trace_recovery=False,
                                  max_hist_len=None):
        distance_min_heap = []
        marking_distance_dict = {}
        visited_markings = set()
        final_nodes = []
        final_markings_unique = set()
        nodes_opened = 0

        init_node = self._initialize_dijkstra_node(trace_activities_multiset, use_heuristic_distance)
        heappush(distance_min_heap, init_node)

        while distance_min_heap:
            current_node = heappop(distance_min_heap)

            if current_node.marking.places in visited_markings:
                continue

            if self._is_dijkstra_final_node(current_node, partial_conformance, n_unique_final_markings, final_markings_unique):
                final_nodes.append(current_node)
                if len(final_nodes) == n_unique_final_markings:
                    break
                continue

            nodes_opened += 1
            available_transitions = self._find_available_transitions(current_node.marking.places)

            for transition in available_transitions:
                new_node = self._create_dijkstra_successor_node(current_node, transition, prob_dict, lamda, max_hist_len,
                                                                use_heuristic_distance)

                if self._should_add_dijkstra_node(new_node, marking_distance_dict):
                    marking_distance_dict[new_node.marking.places] = new_node.dist
                    heappush(distance_min_heap, new_node)

            visited_markings.add(current_node.marking.places)


        return (self._process_dijkstra_final_node(final_nodes,
                                                  partial_conformance,
                                                  overlap_size,
                                                  trace_recovery,
                                                  return_net_final_marking),
                                                  nodes_opened)

    def _dijkstra_no_rg_construct_with_backtrack(
        self,
        partial_conformance: bool = False,
        trace_activities_multiset: Optional[Any] = None,
        use_heuristic_distance: bool = False,
        portion: float = None,
        should_backtrack: bool = False,
        prev_window_nonsync_density: float = None,
        prev_window_final_portion_nonsync_density: float = None,
        nonsync_density_tolerance: float = 0,
        memo=None
    ) -> Tuple[Any, bool]:
        """
        Performs a variant of Dijkstra's algorithm on the process model to construct a conformance graph,
        optionally using memoization to retrieve previously computed alignments. During the search,
        if the backtracking condition is met, the function may return early with a previously stored
        alignment via the memo (if provided).

        Returns:
            A tuple (result, backtrack_flag) where:
              - If backtracking is triggered (i.e., the density conditions indicate early termination),
                result is None and backtrack_flag is True.
              - Otherwise, result is one of the following:
                  * A tuple (alignment, cost, final_marking, nodes_opened) obtained via a
                    memo lookup (if available and memo is not None), with backtrack_flag set to False.
                  * A processed final node tuple computed from the final node encountered during the Dijkstra search,
                    with backtrack_flag set to False.
              - backtrack_flag is a boolean indicating whether backtracking was triggered.

        Args:
            partial_conformance: If True, computes a partial conformance.
            trace_activities_multiset: An optional multiset of trace activities.
            use_heuristic_distance: If True, heuristic distances are used to guide the search.
            portion: The portion of the trace to analyze.
            should_backtrack: If True, enables backtracking based on density thresholds.
            prev_window_nonsync_density: The nonsynchronous density from the previous window.
            prev_window_final_portion_nonsync_density: The nonsynchronous density for the final portion of the previous window.
            nonsync_density_tolerance: The tolerance value for comparing nonsynchronous densities.
            memo: An optional memoization object that provides a method lookup_alignment(subtrace, marking)
                  to retrieve previously computed alignments.

        Raises:
            ValueError: If no final marking is found during the Dijkstra search.
        """
        # ---------- Initialize Data Structures ----------
        min_heap: List[Any] = []
        marking_distance: Dict[Any, float] = {}
        visited_markings: Set[Any] = set()
        nodes_opened: int = 0
        num_activities_to_analyze = math.ceil((len(self.trace_model.places) - 1) * portion)

        init_node = self._initialize_dijkstra_node(trace_activities_multiset, use_heuristic_distance)
        heappush(min_heap, init_node)

        # ---------- Main Dijkstra Loop ----------
        while min_heap:
            current_node = heappop(min_heap)
            current_marking = current_node.marking.places

            if should_backtrack and current_node.total_trace_moves >= num_activities_to_analyze:
                partial_alignment = self._recover_dijkstra_trace(current_node)
                curr_nonsync_density = calculate_nonsync_density(partial_alignment)
                effective_threshold = prev_window_nonsync_density + nonsync_density_tolerance

                if (prev_window_final_portion_nonsync_density >= effective_threshold or
                    curr_nonsync_density >= effective_threshold):
                    return None, True
                else:
                    should_backtrack = False
                    # Only attempt memo lookup if a memo is provided.
                    if partial_conformance and memo is not None:
                        subtrace = self.trace_transitions
                        model_marking = Marking(self.init_mark.places[:len(self.net.places)])
                        memo_lookup = memo.lookup_alignment(subtrace, model_marking)
                        if memo_lookup is not None:
                            (curr_alignment, curr_model_final_marking, curr_cost,
                             nodes_opened) = memo_lookup
                            return (
                                (curr_alignment, curr_cost, curr_model_final_marking, nodes_opened),
                                should_backtrack
                            )

            if current_marking in visited_markings:
                continue

            if self._is_dijkstra_final_node(current_node, partial_conformance):
                processed_final_node = self._process_dijkstra_final_node(current_node)
                return processed_final_node, False

            nodes_opened += 1

            available_transitions = self._find_available_transitions(current_marking)
            for transition in available_transitions:
                successor_node = self._create_dijkstra_successor_node(
                    current_node=current_node,
                    transition=transition,
                    prob_dict=None,
                    lamda=None,
                    max_hist_len=None,
                    use_heuristic_distance=use_heuristic_distance,
                    nodes_opened=nodes_opened
                )
                if self._should_add_dijkstra_node(successor_node, marking_distance):
                    marking_distance[successor_node.marking.places] = successor_node.dist
                    heappush(min_heap, successor_node)

            visited_markings.add(current_marking)

        # Instead of returning a default value, raise an error if no final marking is found.
        raise ValueError("No final marking was found during Dijkstra search.")


    def _initialize_dijkstra_node(self, trace_activities_multiset, use_heuristic_distance):
        """
        Initialize a new node for Dijkstra's algorithm.

        Args:
            trace_activities_multiset: Multiset of trace activities
            use_heuristic_distance: Boolean flag to determine if heuristic should be used

        Returns:
            A new search node initialized with the initial marking and calculated heuristic
        """
        # Calculate initial heuristic if enabled, otherwise use 0
        init_heuristic = (self.estimate_alignment_heuristic(self.init_mark, trace_activities_multiset)
                         if use_heuristic_distance else 0)

        # Ensure trace_activities_multiset is a set if None
        trace_activities_multiset = trace_activities_multiset or set()

        # Create and return new search node
        return search_node_new(
            marking=self.init_mark,
            dist=0,
            trace_activities_multiset=trace_activities_multiset.copy(),
            heuristic_distance=init_heuristic,
            total_model_moves=0
        )

    def _is_dijkstra_final_node(self, node, partial_conformance):
        """
        Determines whether the given node is a final node according to the Dijkstra criteria.

        In partial conformance mode, it checks whether the tail portion of the node's marking
        (with length equal to the trace model's places) matches the trace model's final marking.
        If so, it extracts the model's marking from the node and records it.

        In full conformance mode, it checks whether the entire marking of the node matches the final marking.

        Args:
            node: The node to evaluate, which has a 'marking' attribute.
            partial_conformance (bool): Flag indicating whether partial conformance is used.

        Returns:
            bool: True if the node qualifies as a final node; otherwise, False.
        """
        if partial_conformance:
            # Define the length of the trace model's marking segment.
            trace_places_count = len(self.trace_model.places)
            # Extract the tail portion from the node's marking.
            node_tail_marking = node.marking.places[-trace_places_count:]
            # Compare with the trace model's final marking.
            if node_tail_marking == self.trace_model.final_mark.places:
                # Extract the model portion from the node's marking.
                model_marking = node.marking.places[:len(self.net.places)]
                return True
        else:
            # For full conformance, compare the entire marking.
            if node.marking.places == self.final_mark.places:
                return True
        return False

    def _create_dijkstra_successor_node(self, current_node, transition, prob_dict, lamda, max_hist_len, use_heuristic_distance, nodes_opened):
        new_marking = self._fire_transition(current_node.marking, transition)
        conditioned_transition_weight = self.compute_conditioned_weight(current_node.path_prefix, transition, prob_dict, max_length=max_hist_len, lamda=lamda)
        new_path_prefix = current_node.path_prefix + [transition.label] if transition.label is not None else current_node.path_prefix

        heuristic_distance, leftover_trace_activities_multiset = self._compute_dijkstra_heuristic(current_node, transition, new_marking, use_heuristic_distance)

        total_model_moves = current_node.total_model_moves + (1 if transition.move_type in {'model', 'sync'} else 0)
        total_trace_moves = current_node.total_trace_moves + (1 if transition.move_type in {'trace', 'sync'} else 0)

        return search_node_new(new_marking, dist=current_node.dist + conditioned_transition_weight,
                               ancestor=current_node, transition_to_ancestor=transition,
                               heuristic_distance=heuristic_distance, path_prefix=new_path_prefix,
                               trace_activities_multiset=leftover_trace_activities_multiset,
                               total_model_moves=total_model_moves, total_trace_moves=total_trace_moves,
                               nodes_opened=nodes_opened)

    def _compute_dijkstra_heuristic(self, current_node, transition, new_marking, use_heuristic_distance):

        if not use_heuristic_distance:
            return 0, set()

        leftover_trace_activities_multiset = current_node.trace_activities_multiset.copy()
        if transition.move_type in {'trace', 'sync'}:
            leftover_trace_activities_multiset = subtract_activities(leftover_trace_activities_multiset, transition.label)

        heuristic_distance = self.estimate_alignment_heuristic(new_marking, leftover_trace_activities_multiset)

        return heuristic_distance, leftover_trace_activities_multiset

    def _should_add_dijkstra_node(self, new_node, marking_distance_dict):
        return (new_node.marking.places not in marking_distance_dict or
                marking_distance_dict[new_node.marking.places] > new_node.dist)

    def _process_dijkstra_final_node(self, final_node):
        """
        Processes the final node obtained from the Dijkstra search to build the alignment path,
        calculate the total cost, and extract the final marking and node path.

        The function performs the following steps:
          1. Validates that the final node is not None.
          2. Builds the alignment path and computes the total distance using `_build_dijkstra_path`.
          3. Extracts the net's final marking (only considering places corresponding to the net).
          4. Constructs the complete node path from the initial node to the final node.
          5. Retrieves the count of nodes opened during the search.

        Args:
            final_node: The final node from the Dijkstra search. Must not be None.

        Returns:
            A tuple containing:
              - alignment: A list of Transition objects representing the alignment path.
              - total_distance: A float representing the total cost/distance of the path.
              - net_final_marking: A Marking object for the net's final marking (using only the net's places).
              - node_path: A list of node objects representing the complete path from the initial node to the final node.
              - nodes_opened: An integer count of nodes opened during the search.

        Raises:
            ValueError: If the provided final_node is None.
        """
        if final_node is None:
            raise ValueError("Final search node during Dijkstra search is None.")

        # Build the alignment path and compute the total distance.
        alignment, total_distance = self._build_dijkstra_path(final_node)

        # Extract the net's final marking (only include places corresponding to the net).
        net_final_marking = Marking(final_node.marking.places[:len(self.net.places)])

        # Reconstruct the complete node path from initial to final.
        node_path = []
        current = final_node
        while current:
            node_path.append(current)
            current = current.ancestor
        node_path.reverse()  # Now the path is from the initial node to the final node.

        nodes_opened = final_node.nodes_opened

        return alignment, total_distance, net_final_marking, nodes_opened


    def _recover_dijkstra_trace(self, node):
        alignment_lst = []
        while node.ancestor:
            alignment_lst.append(node.transition_to_ancestor)
            node = node.ancestor
        return alignment_lst[::-1]

    def _build_dijkstra_path(self, node):
        path = []
        total_distance = 0
        curr_node = node

        # Build the alignment (path) and compute the cost from the cutoff point
        while curr_node is not None and curr_node.ancestor:
            path.append(curr_node.transition_to_ancestor)
            total_distance += curr_node.transition_to_ancestor.weight
            curr_node = curr_node.ancestor

        return path[::-1], total_distance


def generate_new_marking_for_new_window(curr_model_marking, trace_model):
    if curr_model_marking is None:
        return None

    trace_mark = tuple([1] + [0] * (len(trace_model.places) - 1))
    model_mark = curr_model_marking.places

    return Marking(model_mark + trace_mark)


def select_top_n_unique_markings(candidate_triplets_lst, n_unique_markings, last_window=False):
    candidate_triplets_lst.sort(key=lambda x: x[1] + x[4])

    # In the last window all markings are the same -- i.e., final place in the model net and thus taking best alignments with same final marking
    if last_window:
        return candidate_triplets_lst[:n_unique_markings]

    # Set to keep track of unique third elements
    unique_third_elements = set()

    # List to store the selected triplets
    alignment_dist_marking_triplets = []

    for triplet in candidate_triplets_lst:
        if triplet[2].places not in unique_third_elements:
            alignment_dist_marking_triplets.append(triplet)
            unique_third_elements.add(triplet[2].places)
        if len(alignment_dist_marking_triplets) == n_unique_markings:
            break

    return alignment_dist_marking_triplets


def horizon_based_conformance_with_backtrack(
    net: PetriNet,
    trace_df: pd.DataFrame,
    window_len: int = 3,
    cost_function: Any = None,
    partial_conformance: bool = True,
    use_heuristics: bool = False,
    portion: float = 0.2,
    nonsync_density_tolerance: float = 0.1,
    max_successive_merges: int = 5,
    memo: Optional[Any] = None
) -> Tuple[float, List[Any], int]:
    """
    Computes horizon-based conformance between a process net and a trace by splitting the trace
    into windows, aligning each window with the process model, and aggregating the results.

    For each window, the function builds a trace model, computes an alignment using a synchronous product,
    and accumulates the total cost and alignment. Optionally, memoization can be applied to cache and
    retrieve previously computed alignments for faster backtracking. If a memo object is provided
    (i.e., memo is not None), it will be used; otherwise, no memoization is performed.

    Args:
        net: The process model.
        trace_df: A DataFrame representing the trace, which must contain a 'concept:name' column.
        window_len: The length of each window. If None, the full trace is used.
        cost_function: A function used to compute alignment costs.
        partial_conformance: Whether to allow partial conformance (disabled for the last window).
        use_heuristics: If True, heuristics are applied to guide the alignment based on the trace activities multiset.
        portion: The fraction of the trace to analyze for nonsynchronous density calculations.
        nonsync_density_tolerance: Tolerance value for differences in nonsynchronous densities.
        max_successive_merges: Maximum number of successive merges allowed before forcing backtracking to be disabled.
                              Must be >= 1. Default is 1 (original behavior).
        memo: Optional memoization object for caching computed alignments.

    Returns:
        tuple: A tuple (cumulative_cost, extended_alignment, total_nodes_opened), where:
            - cumulative_cost (float): The total cost accumulated over all windows.
            - extended_alignment (list): The aggregated alignment (list of transitions) across all windows.
            - total_nodes_opened (int): The total number of nodes opened during the search.

    Raises:
        ValueError: If any required data (e.g., trace_df or required columns) is missing or invalid,
                   or if max_successive_merges is less than 1.
    """
    # Validate input parameters
    if max_successive_merges < 1:
        raise ValueError("max_successive_merges must be >= 1")

    # Use full trace length if no window length is specified.
    if window_len is None:
        window_len = len(trace_df)

    # Split the trace into windows.
    subtraces = split_dataframe(trace_df, window_len)

    # Initialize tracking variables.
    total_nodes_opened = 0
    cumulative_cost = 0.0
    extended_alignment: List[Any] = []
    subtrace_alignments: List[Any] = []
    model_final_marking_position: List[Any] = []
    prev_model_final_marking = None
    prev_window_nonsync_density = None
    prev_window_final_portion_nonsync_density = None

    # Track successive merges instead of using a simple boolean flag
    successive_merge_count = 0

    # Initialize the trace activities multiset for heuristics if enabled.
    trace_activities_multiset = {}
    if use_heuristics:
        trace_activities_multiset = get_activity_multiset_single_trace(trace_df)

    # Process each window sequentially.
    idx = 0
    while idx < len(subtraces):
        curr_subtrace = subtraces[idx]
        is_last_window = (idx == len(subtraces) - 1)

        # Build trace model for current window.
        trace_model = construct_trace_model(curr_subtrace)

        # Determine window-specific settings.
        current_partial_conformance = partial_conformance and not is_last_window
        current_use_heuristics = use_heuristics and not is_last_window

        # Generate initial marking for current window.
        curr_init_sync_marking = generate_new_marking_for_new_window(
            prev_model_final_marking,
            trace_model
        )

        # Create synchronous product and run alignment algorithm.
        sync_prod = SyncProduct(
            net,
            trace_model,
            cost_function,
            init_mark=curr_init_sync_marking
        )

        # Determine if backtracking should be enabled based on successive merge count
        should_backtrack = (
            idx > 0 and  # Not the first subtrace
            successive_merge_count < max_successive_merges  # Haven't exceeded max successive merges
        )

        result, backtrack_flag = sync_prod._dijkstra_no_rg_construct_with_backtrack(
            partial_conformance=current_partial_conformance,
            trace_activities_multiset=trace_activities_multiset,
            use_heuristic_distance=current_use_heuristics,
            portion=portion,
            should_backtrack=should_backtrack,
            prev_window_nonsync_density=prev_window_nonsync_density,
            prev_window_final_portion_nonsync_density=prev_window_final_portion_nonsync_density,
            nonsync_density_tolerance=nonsync_density_tolerance,
            memo=memo
        )

        if backtrack_flag:
            # Increment successive merge counter
            successive_merge_count += 1

            # 1. SETUP: Retrieve previous backtracing data.
            prev_subtrace = subtraces[idx - 1]

            # Safely determine previous markings, accounting for successive merges
            if len(model_final_marking_position) >= 2:
                # We have at least 2 markings: can safely access the second-to-last
                prev_model_initial_marking = model_final_marking_position[-2]
                prev_model_final_marking = model_final_marking_position[-2]
            else:
                # Not enough markings available (likely due to successive merges)
                # Use None to indicate we should start from the initial net marking
                prev_model_initial_marking = None
                prev_model_final_marking = None

            # Update cumulative cost and opened nodes.
            cumulative_cost = cumulative_cost - curr_cost
            total_nodes_opened = total_nodes_opened - nodes_opened

            # Replace the last appended alignment with the truncated alignment.
            del extended_alignment[-len(curr_alignment):]

            # Update subtrace alignments and final marking.
            subtrace_alignments.pop()
            model_final_marking_position.pop()

            # Update the trace activities multiset using the previous subtrace.
            trace_activities_multiset = add_activities(trace_activities_multiset, prev_subtrace)

            # 3. MERGE: Merge previous and current subtraces.
            merged_subtrace = pd.concat([prev_subtrace, curr_subtrace])

            # 3a. UPDATE SUBTRACES LIST: Replace the two individual subtraces with the merged one
            # This ensures that future iterations see the correct merged subtrace
            subtraces[idx - 1] = merged_subtrace  # Replace previous subtrace with merged version
            del subtraces[idx]  # Remove current subtrace (it's now part of the merged one)

            # 3b. CONTINUE WITH MERGED SUBTRACE: Process the merged subtrace at the previous index
            # We'll continue processing from the merged subtrace position (idx - 1)
            idx = idx - 1
            curr_subtrace = merged_subtrace  # Update curr_subtrace to point to the merged subtrace

            # 4. BUILD NEW MODELS: Create a new trace model and synchronous product based on merged data.
            merged_trace_model = construct_trace_model(merged_subtrace)

            # Use the model marking from where the previous subtrace alignment started
            merged_init_sync_marking = generate_new_marking_for_new_window(
                prev_model_initial_marking,  # Use the initial model marking of the previous subtrace
                merged_trace_model
            )
            merged_sync_prod = SyncProduct(
                net,
                merged_trace_model,
                cost_function,
                init_mark=merged_init_sync_marking
            )

            # Clean up memoization cache for the previous alignment that triggered backtracking
            if memo is not None:
                # Remove the previous alignment that led to backtracking
                memo.remove_alignment(prev_subtrace, prev_model_initial_marking)

            # 5. RE-ALIGN: Run the alignment algorithm on the merged data.
            result, backtrack_flag = merged_sync_prod._dijkstra_no_rg_construct_with_backtrack(
                partial_conformance=current_partial_conformance,
                trace_activities_multiset=trace_activities_multiset,
                use_heuristic_distance=current_use_heuristics,
                portion=portion,
                should_backtrack=False,  # Never allow backtracking on merged subtraces
                prev_window_nonsync_density=prev_window_nonsync_density,
                prev_window_final_portion_nonsync_density=prev_window_final_portion_nonsync_density,
                nonsync_density_tolerance=nonsync_density_tolerance,
                memo=memo
            )

        else:
            # Reset the successive merge counter if no backtracking occurred
            successive_merge_count = 0

        # Unpack the result with clear naming.
        curr_alignment, curr_cost, curr_model_final_marking, nodes_opened = result

        # If memoization is enabled, look up the cached alignment and add if not found.
        if memo is not None:
            memo_lookup = memo.lookup_alignment(curr_subtrace, prev_model_final_marking)
            if memo_lookup is None:
                memo.add_alignment(
                    curr_subtrace,
                    curr_alignment,
                    [prev_model_final_marking, curr_model_final_marking],
                    nodes_opened
                )
                if backtrack_flag:
                    prev_subtrace_end_marking, prev_partial_alignment, original_prev_subtrace = get_model_marking_and_segment_at_prev_subtrace_end(
                        curr_alignment, prev_subtrace, merged_sync_prod, window_len
                    )
                    memo.add_alignment(
                        original_prev_subtrace,
                        prev_partial_alignment,
                        [prev_model_final_marking, prev_subtrace_end_marking],
                        nodes_opened
                    )

        # Update cumulative results.
        total_nodes_opened += nodes_opened
        cumulative_cost += curr_cost
        extended_alignment.extend(curr_alignment)
        subtrace_alignments.append(curr_alignment)
        model_final_marking_position.append(curr_model_final_marking)

        # Prepare for next window: update the trace activities multiset and marking.
        prev_model_final_marking = curr_model_final_marking.copy()
        prev_window_nonsync_density = calculate_nonsync_density(curr_alignment)

        tail_portion_alignment = extract_alignment_tail_portion(curr_alignment, portion)
        prev_window_final_portion_nonsync_density = calculate_nonsync_density(tail_portion_alignment)

        if use_heuristics:
            trace_activities_multiset = subtract_activities(trace_activities_multiset, curr_subtrace)

        # Move to next window
        idx += 1

    return cumulative_cost, extended_alignment, total_nodes_opened


def add_activities(multiset, trace_df):
    """
    Adds the activities in trace_df to the given multiset.
    The function handles both a DataFrame of activities and a single activity string.

    Args:
        multiset (Counter): The original multiset of activities.
        trace_df (Union[pd.DataFrame, str]): DataFrame containing the column 'concept:name' with activity labels to add,
                                             or a single activity string to be added.

    Returns:
        Counter: The updated multiset after addition.

    Raises:
        TypeError: If trace_df is neither a pandas DataFrame nor a string.
    """
    # Create a new Counter if multiset is an empty dict
    if isinstance(multiset, dict) and not multiset:
        multiset = Counter()

    # Check if trace_df is a single string (single activity) and convert it to a Counter
    if isinstance(trace_df, str):
        trace_activities = Counter([trace_df])
    elif isinstance(trace_df, pd.DataFrame):
        trace_activities = Counter(trace_df['concept:name'])
    else:
        print(f'received the following type={type(trace_df)} which equals to {trace_df}')
        raise TypeError("trace_df must be either a pandas DataFrame or a string representing a single activity.")

    # Add activities
    for activity, count in trace_activities.items():
        multiset[activity] += count

    return multiset  # Returning the updated multiset for clarity


def subtract_activities(multiset, trace_df):
    """
    Subtracts the activities in trace_df from the given multiset and raises an error if any count goes negative.
    The function handles both a DataFrame of activities and a single activity string.

    Args:
    multiset (Counter): The original multiset of activities.
    trace_df (Union[pd.DataFrame, str]): DataFrame containing the column 'concept:name' with activity labels to subtract,
                                         or a single activity string to be subtracted.

    Returns:
    Counter: The updated multiset after subtraction.

    Raises:
    ValueError: If subtracting any activity results in a negative count.
    """
    if isinstance(multiset, dict) and not multiset:
        return multiset
    # Check if trace_df is a single string (single activity) and convert it to a Counter
    if isinstance(trace_df, str):
        trace_activities = Counter([trace_df])
    elif isinstance(trace_df, pd.DataFrame):
        trace_activities = Counter(trace_df['concept:name'])
    else:
        print(f'received the following type={type(trace_df)} which equals to {trace_df}')
        raise TypeError("trace_df must be either a pandas DataFrame or a string representing a single activity.")

    # Subtract activities
    for activity, count in trace_activities.items():
        if multiset[activity] < count or activity not in multiset:
            raise ValueError(f"Cannot subtract {count} instances of '{activity}' as it would result in a negative count.")
        multiset[activity] -= count
        if multiset[activity] == 0:
            del multiset[activity]

    return multiset  # Returning the updated multiset for clarity


def calculate_nonsync_density(alignment: List[Any]) -> float:
    """
    Calculates the density of nonsynchronous moves in the complete alignment.
    Quiet moves (where move.label is None) are ignored in density calculations.

    Args:
        alignment: List of transitions representing the alignment.

    Returns:
        float: Density of nonsynchronous moves (ratio of nonsync moves to total valid moves)

    Raises:
        ValueError: If the alignment is empty.
    """
    if not alignment:
        return 0.0

    valid_moves = 0
    nonsync_moves = 0

    for move in alignment:
        # Skip quiet moves
        if move.label is None:
            continue

        valid_moves += 1

        # Count nonsynchronous moves (model-only or trace-only)
        if move.move_type in ('model', 'trace'):
            nonsync_moves += 1

    # Handle case with no valid moves
    if valid_moves == 0:
        raise ValueError("No valid moves in Alignment")

    # Return the density as a float
    return float(nonsync_moves) / float(valid_moves)


def extract_alignment_tail_portion(alignment: List[Any], portion: float) -> List[Any]:
    """
    Extracts the tail portion of an alignment corresponding to a given fraction of its total trace/sync moves.

    This function first counts the total number of moves in the alignment with move_type 'trace' or 'sync'.
    It then calculates the number of moves to include (rounded up) based on the provided fraction (portion).
    Finally, it iterates backward through the alignment to locate the index where the cumulative count
    of such moves meets or exceeds the calculated number and returns the slice from that index to the end.

    Args:
        alignment (List[Any]): A list of transition objects, each with a 'move_type' attribute.
        portion (float): A fraction (between 0 and 1) specifying the portion of moves to extract from the end.

    Returns:
        List[Any]: The tail portion of the alignment containing the specified fraction of moves.

    Raises:
        ValueError: If the alignment is empty or if no moves with move_type 'trace' or 'sync' are found.
    """
    if not alignment:
        raise ValueError("Alignment cannot be empty")

    # Count total moves of interest ('trace' or 'sync')
    total_moves = sum(1 for move in alignment if move.move_type in {'trace', 'sync'})
    moves_to_extract = math.ceil(total_moves * portion)

    # Find the starting index of the tail portion by counting backwards
    count = 0
    tail_start_index = None
    for i in range(len(alignment) - 1, -1, -1):
        if alignment[i].move_type in {'trace', 'sync'}:
            count += 1
            if count >= moves_to_extract:
                tail_start_index = i
                break

    if tail_start_index is None:
        raise ValueError("No moves with move_type 'trace' or 'sync' found in the alignment")

    return alignment[tail_start_index:]


def get_activity_multiset_single_trace(trace_df):
    """
    Constructs a multiset of activity labels for a single trace.

    Args:
    trace_df (pd.DataFrame): DataFrame containing the column 'concept:name' with activity labels.

    Returns:
    Counter: A Counter object representing the multiset of activity labels.
    """
    # Creating a multiset from the 'concept:name' column
    activity_multiset = Counter(trace_df['concept:name'])

    return activity_multiset


def prepare_df_cols_for_discovery(df):
    """
    Prepares a DataFrame for process discovery by performing the following steps:

    1. Validates that the required columns are present:
       - 'case:concept:name': Used to group events by case.
       - 'concept:name': Typically used to describe the activity name.

    2. Ensures that a 'time:timestamp' column is present and in datetime format:
       - If 'time:timestamp' exists, it is converted to datetime.
       - Otherwise, an 'order' column is computed as the cumulative count of events
         within each case, and a 'time:timestamp' column is created by converting the
         'order' column to datetime objects (as a fallback mechanism).

    Parameters:
    -----------
    df : pandas.DataFrame
        The input DataFrame containing process event logs.

    Returns:
    --------
    pandas.DataFrame
        A modified copy of the DataFrame with the 'time:timestamp' column ensured in datetime format.
        The 'order' column is added only when 'time:timestamp' is missing.

    Raises:
    -------
    ValueError
        If either 'case:concept:name' or 'concept:name' is missing from the DataFrame.
    """

    # Check that required columns exist
    required_cols = ['case:concept:name', 'concept:name']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"The following required columns are missing from the DataFrame: {', '.join(missing_cols)}")

    df_copy = df.copy()

    if 'time:timestamp' in df_copy.columns:
        df_copy['time:timestamp'] = pd.to_datetime(df_copy['time:timestamp'])
    else:
        df_copy.loc[:, 'order'] = df_copy.groupby('case:concept:name').cumcount()
        df_copy.loc[:, 'time:timestamp'] = pd.to_datetime(df_copy['order'])

    return df_copy


def get_model_marking_and_segment_at_prev_subtrace_end(
    merged_alignment: List[Transition],
    original_prev_subtrace_df: pd.DataFrame,
    merged_sync_prod: 'SyncProduct',
    window_len: int,
) -> Tuple[Marking, List[Transition]]:
    """
    Replays a merged alignment to find the model marking and the alignment segment
    after the original previous subtrace was aligned.

    Args:
        merged_alignment: The alignment list (of Transitions) for the merged subtrace.
        original_prev_subtrace_df: The DataFrame of the original previous subtrace
                                   (before merging occurred).
        merged_sync_prod: The SyncProduct object that was used to align the merged subtrace.

    Returns:
        A tuple containing:
            - Marking: A Marking object representing the model's state after the
                       original_prev_subtrace_df was fully aligned.
            - List[Transition]: The portion of merged_alignment corresponding to the
                                original_prev_subtrace_df.

    Raises:
        ValueError: If the merged_alignment does not seem to cover the original_prev_subtrace_df.
    """
    num_activities_in_original_prev = len(original_prev_subtrace_df[:window_len])
    partial_alignment_segment: List[Transition] = []
    current_marking = merged_sync_prod.init_mark

    if num_activities_in_original_prev == 0:
        # If the original previous subtrace was empty, this is an error condition
        # as we should not be trying to merge empty subtraces
        raise ValueError(
            "Cannot process empty previous subtrace. This indicates an error in the "
            "backtracking logic as empty subtraces should not be merged."
        )

    trace_sync_moves_counted = 0
    target_marking_found = False

    for transition in merged_alignment:
        # Add transition to the current segment
        partial_alignment_segment.append(transition)

        # Fire the current transition to get the next marking
        next_marking = merged_sync_prod._fire_transition(current_marking, transition)
        current_marking = next_marking

        # Count moves that consume trace activities
        if transition.move_type in ('sync', 'trace'):
            trace_sync_moves_counted += 1

        # Check if we've just completed aligning the original_prev_subtrace
        if trace_sync_moves_counted == window_len:
            target_marking_found = True
            break  # Stop as soon as the original previous subtrace is covered

    if not target_marking_found:
        raise ValueError(
            "Could not find the target marking. The merged alignment appears shorter "
            "than the original previous subtrace required."
        )

    # Extract the model-specific part of the current_marking
    num_model_places = len(merged_sync_prod.net.places)
    model_specific_marking = Marking(current_marking.places[:num_model_places])

    return model_specific_marking, partial_alignment_segment, original_prev_subtrace_df[:window_len]
