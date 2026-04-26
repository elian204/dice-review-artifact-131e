"""
Process Model Construction and Utilities

This module contains functions for constructing, converting, and manipulating
Petri net models for process mining conformance checking.
"""

import pandas as pd
import numpy as np
import copy
import time
from typing import Dict, Tuple, Optional, Any, List
from collections import defaultdict, deque
from lxml import etree

import pm4py
from pm4py.objects.petri_net.semantics import enabled_transitions, execute
from pm4py.objects.conversion.wf_net.converter import apply as pt_converter
from pm4py.objects.process_tree.obj import ProcessTree, Operator
from pm4py.objects.petri_net.utils import petri_utils as pm4py_petri_utils
from pm4py.objects.petri_net.obj import PetriNet as pm4py_PetriNet

# Import custom classes
from petri_net_classes import PetriNet, Place, Transition, Arc, Marking, PetriNetNode


# ============================================================================
# Functions from conformance_experiments.py
# ============================================================================

def select_cost_function(cost_function):
    if cost_function == 'logarithmic':
        return lambda x: -np.log(x) / 4.7
    elif cost_function == 'linear':
        return lambda x: 1 - x
    return cost_function


def prepare_model(train_df: pd.DataFrame, non_sync_penalty: int):
    """
    Prepares a PetriNet model by discovering it from the provided data and computing the necessary transition mappings.

    Parameters:
    - train_df (pd.DataFrame): The training data as a pandas DataFrame.
    - non_sync_penalty (int): Penalty value for non-synchronous moves.

    Returns:
    - model: The prepared PetriNet model.
    """
    train_df = prepare_df_cols_for_discovery(train_df)
    net, init_marking, final_marking = pm4py.discover_petri_net_inductive(train_df)
    model = from_discovered_model_to_PetriNet(
        net,
        non_sync_move_penalty=non_sync_penalty,
        pm4py_init_marking=init_marking,
        pm4py_final_marking=final_marking
    )

    return model


def add_transition_mappings_to_model(model):
    """
    Computes the mandatory and alive transitions for the given PetriNet model.

    Parameters:
    - model: The PetriNet model object.

    Returns:
    - model: The updated PetriNet model with mandatory and alive transitions computed.
    """
    # Measure time for computing mandatory transitions
    if model.mandatory_transitions_map is None:
        print('Starting to compute mandatory transitions...')
        start_time = time.time()

        model.mandatory_transitions_map = compute_mandatory_transitions(
            model.pm4py_net,
            model.pm4py_initial_marking,
            model.pm4py_final_marking,
            model.place_mapping
        )

        end_time = time.time()
        print(f"Mandatory transitions computed in {end_time - start_time:.4f} seconds")

    # Measure time for computing alive transitions
    if model.alive_transitions_map is None:
        print('Starting to compute alive transitions...')
        start_time = time.time()

        model.alive_transitions_map = map_markings_to_reachable_transitions(model)

        end_time = time.time()
        print(f"Alive transitions computed in {end_time - start_time:.4f} seconds")

    return model


# ============================================================================
# Functions from utils.py
# ============================================================================

def construct_trace_model(trace_df, non_sync_move_penalty=1, add_heuristic=False):
    trace_df = trace_df.reset_index(drop=True)
    places = [Place(f'place_{i}') for i in range(len(trace_df) + 1)]
    transitions = []
    transition_to_idx_dict = {}
    curr_idx = 0

    if not isinstance(trace_df['concept:name'].iloc[0], list):
        trace_df['concept:name'] = trace_df['concept:name'].apply(lambda x: [x])


    if add_heuristic:
        for i in trace_df.index:
            for idx, activity in enumerate(trace_df.loc[i,'concept:name']):
                prob = trace_df.loc[i,'probs'][idx]
                weight = non_sync_move_penalty - np.log(prob) / 10**5
                new_transition = Transition(f'{activity}_{i+1}', activity, move_type='trace', prob=prob, weight=weight)
                transitions.append(new_transition)
                transition_to_idx_dict[f'{activity}_{i+1}'] = curr_idx
                curr_idx += 1

    # ---original 08/05/24---
    # else:
    #     for i in trace_df.index:
    #         for idx, activity in enumerate(trace_df.loc[i,'concept:name']):
    #             new_transition = Transition(f'{activity}_{i+1}', move_type='trace', label=activity, prob=trace_df.loc[i,'probs'][idx], weight=non_sync_move_penalty)
    #             transitions.append(new_transition)
    #             transition_to_idx_dict[f'{activity}_{i+1}'] = curr_idx
    #             curr_idx += 1

    else:
        for i in trace_df.index:
            for idx, activity in enumerate(trace_df.loc[i,'concept:name']):
                new_transition = Transition(f'{activity}_ts={i}', move_type='trace', label=activity, prob=trace_df.loc[i,'probs'][idx], weight=non_sync_move_penalty)
                transitions.append(new_transition)
                transition_to_idx_dict[f'{activity}_{i+1}'] = curr_idx
                curr_idx += 1

    trace_model_net = PetriNet('trace_model', places, transitions)

    for i in trace_df.index:
        for activity in trace_df.loc[i, 'concept:name']:
            trace_model_net.add_arc_from_to(places[i], transitions[transition_to_idx_dict[f'{activity}_{i+1}']])
            trace_model_net.add_arc_from_to(transitions[transition_to_idx_dict[f'{activity}_{i+1}']], places[i+1])

    init_mark = tuple([1] + [0] * len(trace_df))
    final_mark = tuple([0] * len(trace_df) + [1])

    trace_model_net.init_mark = Marking(init_mark)
    trace_model_net.final_mark = Marking(final_mark)

    return trace_model_net


def pre_process_log(df_log):
    df_log = copy.deepcopy(df_log)
    clean_df_log = df_log[['concept:name', 'case:concept:name']]
    clean_df_log['probs'] = [[1.0]] * len(clean_df_log)
    clean_df_log['probs'].astype('object')
    clean_df_log['concept:name'] = clean_df_log['concept:name'].apply(lambda activity: [activity])

    return clean_df_log


def sort_places(places):
    init_mark = [place for place in places if place.name == 'source']
    final_mark = [place for place in places if place.name == 'sink']
    inner_places = [place for place in places if place.name not in {'source', 'sink'}]
    inner_places_sorted = sorted(inner_places, key=lambda x: float(x.name[2:]))
    places_sorted = init_mark + inner_places_sorted + final_mark

    return places_sorted


def from_discovered_model_to_PetriNet(discovered_model, non_sync_move_penalty=1, name='discovered_net',
                                      cost_function=None, conditioned_prob_compute=False,
                                      quiet_moves_weight=1e-8, sync_moves_weight=1e-6, return_mapping=False,
                                      pm4py_init_marking=None, pm4py_final_marking=None):
    """
    Convert a discovered pm4py model to a PetriNet object.
    Args:
        discovered_model: The pm4py discovered model to convert.
        non_sync_move_penalty: Penalty for non-synchronous moves. Default is 1.
        name: Name of the new PetriNet. Default is 'discovered_net'.
        cost_function: Cost function for the PetriNet. Default is None.
        conditioned_prob_compute: Flag for conditioned probability computation. Default is False.
        quiet_moves_weight: Weight for quiet moves. Default is 0.0000001.
        return_mapping: If True, returns the place_mapping in addition to the PetriNet object. Default is False.
    Returns:
        A PetriNet object with additional pm4py-related fields.
        If return_mapping is True, returns a tuple (PetriNet, place_mapping).
    """
    def create_arc(source, target):
        arc = Arc(source, target)
        petri_new_arcs.append(arc)
        return arc

    # Sort and create new places
    sorted_places = sort_places(discovered_model.places)
    places = [Place(p.name) for p in sorted_places]

    # Create place mapping
    place_mapping = {old_p: idx for idx, old_p in enumerate(sorted_places)}
    reverse_place_mapping = {idx: old_p for idx, old_p in enumerate(sorted_places)}

    # Create transitions
    transitions = [Transition(t.name, t.label, set(), set(), 'model',
                              weight=quiet_moves_weight if t.label is None else non_sync_move_penalty)
                   for t in discovered_model.transitions]
    # Create mappings for efficient lookup
    place_dict = {p.name: p for p in places}
    trans_dict = {t.name: t for t in transitions}
    # Create arcs
    petri_new_arcs = []
    for t in discovered_model.transitions:
        new_t = trans_dict[t.name]
        for arc in t.in_arcs:
            new_arc = create_arc(place_dict[arc.source.name], new_t)
            new_t.in_arcs.add(new_arc)
        for arc in t.out_arcs:
            new_arc = create_arc(new_t, place_dict[arc.target.name])
            new_t.out_arcs.add(new_arc)
    # Set transition names to labels if available
    for t in transitions:
        if t.label is not None:
            t.name = t.label

    # Create and setup new PetriNet
    new_PetriNet = PetriNet(name)
    new_PetriNet.add_places(places)
    new_PetriNet.add_transitions(transitions)
    new_PetriNet.init_mark = Marking((1,) + (0,) * (len(places) - 1))
    new_PetriNet.final_mark = Marking((0,) * (len(places) - 1) + (1,))
    new_PetriNet.arcs = petri_new_arcs
    new_PetriNet.cost_function = cost_function
    new_PetriNet.conditioned_prob_compute = conditioned_prob_compute
    new_PetriNet.epsilon = sync_moves_weight

    # Add pm4py-related fields
    new_PetriNet.pm4py_net = discovered_model
    new_PetriNet.pm4py_initial_marking = pm4py_init_marking
    new_PetriNet.pm4py_final_marking = pm4py_final_marking
    new_PetriNet.place_mapping = place_mapping
    new_PetriNet.reverse_place_mapping = reverse_place_mapping

    if return_mapping:
        return new_PetriNet, place_mapping
    else:
        return new_PetriNet


def convert_marking(pm4py_marking, place_mapping):
    """
    Convert a pm4py marking to a custom Marking object.

    Args:
        pm4py_marking: A dictionary mapping pm4py Place objects to token counts.
        place_mapping: A dictionary mapping pm4py Place objects to indices in the custom Marking.

    Returns:
        A custom Marking object.
    """
    marking_list = [0] * len(place_mapping)
    for place, tokens in pm4py_marking.items():
        if place in place_mapping:
            marking_list[place_mapping[place]] = tokens
    return Marking(marking_list)


def argmax_stochastic_trace(stochastic_trace_df):
    determ_df = pd.DataFrame(columns=['concept:name', 'case:concept:name', 'probs'])
    # display(stochastic_trace_df.head())
    for i in range(len(stochastic_trace_df)):
        max_val = max(stochastic_trace_df.iloc[i,2])
        max_idx = stochastic_trace_df.iloc[i,2].index(max_val)
        highest_prob_activity = stochastic_trace_df.iloc[i,0][max_idx]
        case_id =  stochastic_trace_df.iloc[i,1]
        new_row = pd.DataFrame({'concept:name': [highest_prob_activity], 'case:concept:name': [case_id], 'probs': [[1.0]]})
        determ_df = pd.concat([determ_df, new_row], ignore_index=True)
        # determ_df = determ_df.append({'concept:name': highest_prob_activity, 'case:concept:name': case_id, 'probs':[1.0]}, ignore_index=True)

    return determ_df


def from_lists_to_PetriNet(
    places,
    transitions,
    arcs,
    non_sync_move_penalty=1,
    name='discovered_net',
    cost_function=None,
    conditioned_prob_compute=False,
    quiet_moves_weight=0.0001,
    return_markings=True,
    sync_moves_weight=1e-6
):
    # Deep copy the inputs to avoid accidental modifications
    places = copy.deepcopy(places)
    transitions = copy.deepcopy(transitions)
    arcs = copy.deepcopy(arcs)

    # Identify the initial and final places
    initial_place = next((place for place in places if 'init' in place.properties), None)
    final_place = next((place for place in places if place.name == 'end'), None)

    # Adjusted sorting logic to avoid type error
    def place_sort_key(place):
        if place is initial_place:
            return (0,)  # Initial place gets the first position
        elif place is final_place:
            return (2,)  # Final place gets the last position
        else:
            return (1, place.name)  # Other places are sorted alphabetically

    sorted_places = sorted(places, key=place_sort_key)

    transitions = [Transition(transition.name, transition.label, transition.in_arcs,
                  transition.out_arcs, 'model', weight=non_sync_move_penalty) \
                  for transition in transitions]

    assert len([tran.name for tran in transitions]) == len(set([tran.name for tran in transitions]))
    assert len([place.name for place in sorted_places]) == len(set([place.name for place in sorted_places]))

    for trans in transitions:
        if trans.label is None:
            trans.weight = quiet_moves_weight
        else:
            trans.label = trans.label.split('+')[0]
            trans.weight = non_sync_move_penalty
            trans.name = trans.label  # Use label as the name if defined

    tran2idx = {tran.name: i for i, tran in enumerate(transitions)}
    place2idx = {place.name: i for i, place in enumerate(sorted_places)}
    petri_new_arcs = []

    for i in range(len(transitions)):
        new_in_arcs = set()
        for arc in transitions[i].in_arcs:
            new_in_arc = Arc(sorted_places[place2idx[arc.source.name]], transitions[i])
            new_in_arcs.add(new_in_arc)
            petri_new_arcs.append(new_in_arc)

        new_out_arcs = set()
        for arc in transitions[i].out_arcs:
            new_out_arc = Arc(transitions[i], sorted_places[place2idx[arc.target.name]])
            new_out_arcs.add(new_out_arc)
            petri_new_arcs.append(new_out_arc)

        transitions[i].in_arcs = new_in_arcs
        transitions[i].out_arcs = new_out_arcs

    # Initialize markings based on the sorted places
    init_mark = tuple([1] + [0] * (len(sorted_places) - 1))
    final_mark = tuple([0] * (len(sorted_places) - 1) + [1])

    # Create and setup the PetriNet object
    new_PetriNet = PetriNet(name)
    new_PetriNet.add_places(sorted_places)
    new_PetriNet.add_transitions(transitions)
    new_PetriNet.init_mark = Marking(init_mark)
    new_PetriNet.final_mark = Marking(final_mark)
    new_PetriNet.arcs = petri_new_arcs
    new_PetriNet.cost_function = cost_function
    new_PetriNet.conditioned_prob_compute = conditioned_prob_compute
    new_PetriNet.epsilon = sync_moves_weight

    # pm4py-related fields
    pm4py_net = pm4py_PetriNet(name)

    pm4py_places = [pm4py.objects.petri_net.obj.PetriNet.Place(p.name) for p in sorted_places]
    for place in pm4py_places:
        pm4py_net.places.add(place)

    pm4py_transitions = [pm4py.objects.petri_net.obj.PetriNet.Transition(t.name, t.label) for t in transitions]
    for t in pm4py_transitions:
        pm4py_net.transitions.add(t)

    # Create arcs in pm4py PetriNet
    for arc in petri_new_arcs:
        if isinstance(arc.source, Place):
            pm4py_petri_utils.add_arc_from_to(pm4py_places[place2idx[arc.source.name]], pm4py_transitions[tran2idx[arc.target.name]], pm4py_net)
        else:
            pm4py_petri_utils.add_arc_from_to(pm4py_transitions[tran2idx[arc.source.name]], pm4py_places[place2idx[arc.target.name]], pm4py_net)

    pm4py_init_marking = pm4py.objects.petri_net.obj.Marking()
    pm4py_init_marking[pm4py_places[0]] = 1

    pm4py_final_marking = pm4py.objects.petri_net.obj.Marking()
    pm4py_final_marking[pm4py_places[-1]] = 1

    new_PetriNet.pm4py_net = pm4py_net
    new_PetriNet.pm4py_initial_marking = pm4py_init_marking
    new_PetriNet.pm4py_final_marking = pm4py_final_marking

    # Create place mapping to map between your PetriNet places and their indices
    place_mapping = {place: idx for idx, place in enumerate(pm4py_places)}
    reverse_place_mapping = {idx: place for idx, place in enumerate(pm4py_places)}
    new_PetriNet.place_mapping = place_mapping
    new_PetriNet.reverse_place_mapping = reverse_place_mapping

    if return_markings:
        return new_PetriNet, new_PetriNet.init_mark, new_PetriNet.final_mark

    return new_PetriNet


def generate_model_from_file(file_path, activity_mapping_dict=None, return_markings=True):
    """
    Generates a Petri net model from a file and optionally applies an activity mapping
    to transition labels. Raises a KeyError with details if a required mapping is missing.

    Parameters:
        file_path (str): The path to the file to parse.
        activity_mapping_dict (dict, optional): A dictionary mapping base activity labels
            to new labels. If provided, each transition's label (split at '+') is replaced
            by the corresponding value in this dictionary.
        return_markings (bool): If True, returns the net along with initial and final markings.

    Returns:
        If return_markings is True:
            tuple: (net, initial_marking, final_marking)
        Otherwise:
            net

    Raises:
        KeyError: If a transition's base label is not found in activity_mapping_dict.
    """
    # Parse the file to get places, transitions, and arcs
    places, transitions, arcs = parse_file(file_path)

    # Apply the activity mapping if provided
    if activity_mapping_dict is not None:
        for transition in transitions:
            # Extract the base label (before any '+')
            base_label = transition.label.split('+')[0]
            if base_label not in activity_mapping_dict:
                available_keys = list(activity_mapping_dict.keys())
                raise KeyError(
                    f"Mapping for activity '{base_label}' not found in activity_mapping_dict. "
                    f"Available keys: {available_keys}"
                )
            # Update the transition's label with the mapped value
            transition.label = activity_mapping_dict[base_label]

    # Convert the lists into a Petri net model
    if return_markings:
        net, initial_marking, final_marking = from_lists_to_PetriNet(
            places, transitions, arcs, return_markings=True
        )
        return net, initial_marking, final_marking
    else:
        net = from_lists_to_PetriNet(
            places, transitions, arcs, return_markings=False
        )
        return net


def parse_file(file_path):
    places_dict = {}
    transitions_dict = {}
    arcs = []

    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip().rstrip(';')  # Remove trailing semicolons
            if line.startswith('place'):
                parts = line.split()
                name = parts[1].strip('"')
                properties = {}
                if 'init' in line:
                    properties['init'] = int(parts[-1].rstrip(';'))
                place = Place(name, properties=properties)
                places_dict[name] = place
            elif line.startswith('trans'):
                parts = line.split('~')
                trans_parts = parts[0].split()
                name = trans_parts[1].strip('"')
                label = parts[1].split()[0].strip('"')

                in_out_part = ' '.join(parts[1].split()[1:]).replace(';', '')
                in_places_names, out_places_names = in_out_part.split(' out ')
                in_places_names = in_places_names.replace('in', '').strip().split('" "')
                out_places_names = out_places_names.strip().split('" "')

                transition = Transition(name, label)
                transitions_dict[name] = transition

                # Process arcs
                for place_name in in_places_names:
                    place_name = place_name.replace('"', '').strip()
                    if place_name in places_dict:
                        arc = Arc(places_dict[place_name], transition)
                        arcs.append(arc)
                        places_dict[place_name].out_arcs.add(arc)
                        transition.in_arcs.add(arc)

                for place_name in out_places_names:
                    place_name = place_name.replace('"', '').strip()
                    if place_name in places_dict:
                        arc = Arc(transition, places_dict[place_name])
                        arcs.append(arc)
                        transition.out_arcs.add(arc)
                        places_dict[place_name].in_arcs.add(arc)

    # Convert dictionaries to lists as requested
    places_list = list(places_dict.values())
    transitions_list = list(transitions_dict.values())

    return places_list, transitions_list, arcs


# ============================================================================
# Functions from preprocessing.py
# ============================================================================

def compute_mandatory_transitions(net, init_marking, final_marking, places_mapping=None):
    original_result_dict = map_markings_to_mandatory_transitions(net, init_marking, final_marking)

    if places_mapping is None:
        _, places_mapping = from_discovered_model_to_PetriNet(net, return_mapping=True)

    new_result_dict = {}
    for key, value in original_result_dict.items():
        new_marking = convert_marking(key, places_mapping)
        new_result_dict[new_marking.places] = value

    return new_result_dict


def map_markings_to_reachable_transitions(model):
    """
    Maps marking places to their reachable transitions in a Petri net model.

    This function performs a breadth-first traversal of the Petri net's reachability graph,
    starting from the initial marking. It tracks information about each marking place,
    including its parent marking places and reachable transitions.

    Args:
        model: The Petri net model to analyze.

    Returns:
        A dictionary mapping markings to their associated details (parents, reachable transitions).
    """

    visited = set()
    initial_marking_node = PetriNetNode(marking_places=model.init_mark.places)
    queue = deque([initial_marking_node])
    marking_details = defaultdict(default_info)

    while queue:
        current_node = queue.popleft()
        marking_places = current_node.marking_places

        if marking_places in visited:
            continue

        visited.add(marking_places)

        available_transitions = model._find_available_transitions(marking_places)
        available_transitions_labels = {t.label for t in available_transitions if t.label}
        update_reachable_transitions(marking_places, marking_details, available_transitions_labels)

        for transition in available_transitions:
            successor_marking = model._fire_transition(marking_places, transition)
            successor_places = successor_marking.places
            marking_details[successor_places]['parents'].add(marking_places)

            if successor_places not in visited:
                new_node = PetriNetNode(parent=current_node, transition_to_parent=transition, marking_places=successor_places)
                queue.append(new_node)

            else:
                update_reachable_transitions(marking_places, marking_details,
                                             marking_details[successor_places]['reachable_transitions'])

    return marking_details


def update_reachable_transitions(marking_places, marking_details, available_transitions_labels):
    """
    Iteratively updates reachable transitions for a set of marking places and their ancestors.

    Args:
        marking_places: A tuple representing a marking within the process model whose reachable transitions are to be updated.
        marking_details: A dictionary containing marking details for each marking.
        available_transitions_labels: The set of available transition labels.
    """

    stack = [marking_places]  # Stack of current markings
    visited = set()

    while stack:
        current_marking = stack.pop()

        if current_marking in visited:
            continue

        visited.add(current_marking)

        try:
            marking_details[current_marking]['reachable_transitions'].update(available_transitions_labels)
        except KeyError:
            print(f"Warning: Marking place '{current_marking}' not found in marking details.")
            continue

        for parent_marking in marking_details[current_marking]['parents']:
            if parent_marking not in visited:
                stack.append(parent_marking)


def default_info():
    return {'parents': set(), 'reachable_transitions': set()}


def get_leaves(node):
    l = []
    if not node.children:
        if node.label:
            l.append(node.label)
    else:
        for child in node.children:
            l.extend(get_leaves(child))
    return l


def filter_tree(node, performed_transitions):
    if not node.children:
        if node.label:
            return node
        else:
            return None

    if node.operator == Operator.LOOP:
        filtered_children = []
        for i in range(len(node.children) - 1):
            res = filter_tree(node.children[i], performed_transitions)
            if res is not None:
                filtered_children.append(res)
        node.children = filtered_children
        if filtered_children:
            return node
        else:
            return None

    elif node.operator == Operator.XOR:
        # Initialize variable to keep track of the child to retain
        favorite_son = None

        for child in node.children:
            # Get the leaves of the current child, not the entire node
            leaves = get_leaves(child)

            if leaves:
                # Check if any of the performed transitions are in the leaves of this child
                for item in performed_transitions:
                    if item in leaves:
                        favorite_son = child
                        break  # Stop once we find the correct child

            if favorite_son:
                break  # No need to check other children if we've found the correct one

        if favorite_son:
            # Recursively filter the subtree rooted at the favorite child
            filter_tree(favorite_son, performed_transitions)
            # Set the XOR node's children to only include the favorite child
            node.children = [favorite_son]
            return node
        else:
            # If no child is found, remove this XOR node from the tree
            return None

    else:
        filtered_children = []
        for child in node.children:
            res = filter_tree(child, performed_transitions)
            if res is not None:
                filtered_children.append(res)
        if filtered_children:
            node.children = filtered_children
            return node
        else:
            return None


def get_mandatory_transitions_for_marking(process_tree, performed_transitions):
    process_tree_copy = copy.deepcopy(process_tree)

    # Filter the process tree
    filtered_process_tree = filter_tree(process_tree_copy, performed_transitions)

    # Extract mandatory transitions
    if filtered_process_tree:
        mandatory_transitions = set(get_leaves(filtered_process_tree))

        # Remove the TAU transitions from the list of mandatory transitions
        mandatory_transitions = {t for t in mandatory_transitions if not t.startswith("!TAU_") and t not in performed_transitions}
        return mandatory_transitions

    else:
        return set()


def map_markings_to_mandatory_transitions(net, initial_marking, final_marking):
    # Add a label to tau transitions with a unique prefix
    for transition in net.transitions:
        if transition.label is None:
            transition.label = "!TAU_" + transition.name

    # Construct the process tree
    process_tree = pt_converter(net, initial_marking, final_marking)

    markings_dict = {}
    visited = []
    queue = [(initial_marking, [])]

    markings_dict[final_marking] = set()

    while queue:
        current_marking = queue.pop(0)
        visited.append(current_marking[0])

        if current_marking[0] in markings_dict:
            continue

        mandatory_transitions = get_mandatory_transitions_for_marking(process_tree, current_marking[1])

        markings_dict[current_marking[0]] = mandatory_transitions

        available_transitions = enabled_transitions(net, current_marking[0])
        for transition in available_transitions:
            new_marking = execute(transition, net, current_marking[0])
            if new_marking not in visited and new_marking not in [q[0] for q in queue]:
                queue.append((new_marking, current_marking[1] + [transition.label]))

    return markings_dict


# ============================================================================
# Helper function required by prepare_model (imported from utils.py)
# ============================================================================

def prepare_df_cols_for_discovery(df):
    """
    Prepare DataFrame columns for PM4Py process discovery.
    Adds a timestamp column if not present, as required by PM4Py.
    """
    df = df.copy()
    if 'case:concept:name' not in df.columns:
        raise ValueError("DataFrame must contain 'case:concept:name' column")
    if 'concept:name' not in df.columns:
        raise ValueError("DataFrame must contain 'concept:name' column")

    # Add timestamp column if not present (required by PM4Py)
    if 'time:timestamp' not in df.columns:
        # Create sequential timestamps for each event within each case
        df['time:timestamp'] = pd.to_datetime('2020-01-01')
        df['time:timestamp'] = df.groupby('case:concept:name').cumcount().apply(
            lambda x: pd.to_datetime('2020-01-01') + pd.Timedelta(seconds=x)
        )

    return df
