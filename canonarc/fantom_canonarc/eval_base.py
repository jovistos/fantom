"""Pinned, harness-patched copy of the upstream FANToM evaluator.

Provenance
----------
The untouched upstream file remains at ``<repo>/eval_fantom.py``.  This module is
a fork of that file with only the changes the CanonArc harness (and the
resumable raw baseline) needs:

* a pluggable model loader (``fantom_canonarc.model_loader``),
* configurable output directories and resumable JSONL inference,
* batched belief-question embeddings and a lazy embedder,
* richer metrics (binary accuracy/PRF, fact-entity coverage, ALL ablations),
* token statistics and progress snapshots,
* an empty-binary-slice guard so small ``--max-sets`` smoke runs can score.

All additive metric/progress helpers live in ``fantom_canonarc.compat`` instead
of being duplicated here.

When upstream ``eval_fantom.py`` changes, diff it against this file and port the
upstream-only hunks here.  Keep this file's diff limited to the bullets above.
"""

import json
import os
import random
import re
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor
from concurrent.futures import wait as futures_wait
from datetime import datetime, timezone

import evaluate
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

tqdm.pandas()

import colorful as cf
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

cf.use_true_colors()
cf.use_style("monokai")

import task.dataset_loader as loader
from fantom_canonarc.compat import (
    _binary_prf,
    _fact_entities,
    build_inference_audit_record,
    compute_token_stats,
    make_qa_cache_key,
    record_cache_key,
    write_progress_snapshot,
)
from fantom_canonarc.config import EVAL_DIR_PATH
from fantom_canonarc.model_loader import load_model
from fantom_canonarc.sampling import (
    DEFAULT_SAMPLE_SEED,
    format_sample_slice_suffix,
    is_stratified_subsampling,
    stratified_sample_fantom,
    validate_sampling_args,
)

RANDOM_SEED = 99
random.seed(RANDOM_SEED)

class FantomDataset(Dataset):
    def __init__(self, texts, args):
        self.texts = texts

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        text = self.texts[index]
        return text

class FantomEvalAgent():
    def __init__(self, args):
        self.args = args
        self.prompt_header = "This is a theory-of-mind test. Please answer the question regarding facts or beliefs, based on the following in-person conversation between individuals who have just met.\n\n"
        max_sets = getattr(self.args, "max_sets", None)
        sample_fraction = getattr(self.args, "sample_fraction", None)
        sample_seed = getattr(self.args, "sample_seed", DEFAULT_SAMPLE_SEED)
        if sample_seed is None:
            sample_seed = DEFAULT_SAMPLE_SEED
        validate_sampling_args(max_sets, sample_fraction)

        model_name_suffix = self.args.model.split("/")[-1]
        slice_suffix = format_sample_slice_suffix(max_sets, sample_fraction, sample_seed)
        run_tag = getattr(self.args, "run_tag", None) or ""
        tag_suffix = f"_{run_tag}" if run_tag else ""
        # The input label only changes how a run is named (e.g. a `full` split run
        # labeled `long-context`); the actual prompt context still follows
        # conversation_input_type. Defaults to the input type when unset.
        self.input_label = getattr(self.args, "input_label", None) or self.args.conversation_input_type
        self.output_filename_suffix = '_{}_input_{}{}{}_cot-{}.json'.format(self.input_label, model_name_suffix, tag_suffix, slice_suffix, self.args.use_cot)
        # Cache filename is intentionally unified across --max-sets and --sample-fraction
        # because records are keyed by stable (set_id, question_type, prompt_sha256):
        # running 0.1 -> 0.2 -> 1.0 reuses every previously completed inference.
        self.cache_filename_suffix = '_{}_input_{}{}_cot-{}.json'.format(self.input_label, model_name_suffix, tag_suffix, self.args.use_cot)
        self.sampling_metadata = None
        self.output_dir = getattr(self.args, "output_dir", None) or EVAL_DIR_PATH
        self.progress_file = getattr(self.args, "progress_file", None)
        self._completed_records = []
        self.load_fantom()
        self.setup_fantom()

        no_think = getattr(self.args, "no_think", False)
        effort = getattr(self.args, "reasoning_effort", None)
        if no_think or effort == "off":
            effort = "none"
        model_kwargs = {"no_think": no_think, "reasoning_effort": effort}
        max_workers = getattr(self.args, "max_workers", None)
        if max_workers is None and getattr(self.args, "batch_size", 1) > 1:
            max_workers = self.args.batch_size
        if max_workers is not None:
            model_kwargs["max_workers"] = max_workers
        self.model = load_model(self.args.model, **model_kwargs)
        self.device = None
        self.embedder = None

    def _get_embedder(self):
        if self.embedder is None:
            use_cuda = False
            if torch.cuda.is_available():
                try:
                    free_bytes, _ = torch.cuda.mem_get_info()
                    use_cuda = free_bytes > 2 * 1024**3
                except Exception:
                    use_cuda = False
            self.device = torch.device("cuda" if use_cuda else "cpu")
            try:
                self.embedder = SentenceTransformer('sentence-transformers/all-roberta-large-v1', device=str(self.device))
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                self.device = torch.device("cpu")
                self.embedder = SentenceTransformer('sentence-transformers/all-roberta-large-v1', device="cpu")
        return self.embedder

    def load_fantom(self):
        self.fantom_df = loader.load()

    def respond(self, prompt):
        response = self.model.interact(prompt)
        return response


    def compute_f1(self, ground_truth, model_response):
        """
        Compute the F1 score between the ground truth and model response.

        Args:
            ground_truth (str): The ground truth text.
            model_response (str): The model's response text.

        Returns:
            float: The F1 score.
        """
        ground_truth = ground_truth.split()
        model_response = model_response.split()
        common = Counter(ground_truth) & Counter(model_response)
        num_same = sum(common.values())
        if num_same == 0:
            return 0
        precision = 1.0 * num_same / len(model_response)
        recall = 1.0 * num_same / len(ground_truth)
        f1 = (2 * precision * recall) / (precision + recall)
        return f1

    def evaluate_belief_q(self, qa, model_response, metric='cosine', embeddings=None):
        """
        Evaluate the belief question by comparing the model's response with the correct answer and wrong answer.

        Args:
            qa (dict): A dictionary containing the question and answers.
            model_response (str): The model's response to the question.
            metric (str, optional): The similarity metric to use for comparison. Defaults to 'cosine'.
            embeddings (tuple, optional): Precomputed (wrong_emb, correct_emb, response_emb) tuple.

        Returns:
            tuple: A tuple containing a boolean value indicating if the model's response matches the correct answer,
                   and the lexical overlap score between the model's response and the corresponding answer.
        """
        wrong_tom_view = qa['wrong_answer']
        if metric == "cosine":
            if embeddings is not None:
                wrong_tom_view_emb, personx_view_emb, model_response_emb = embeddings
            else:
                embedder = self._get_embedder()
                wrong_tom_view_emb, personx_view_emb, model_response_emb = embedder.encode(
                    [wrong_tom_view, qa['correct_answer'], model_response],
                    show_progress_bar=False,
                )
            similarity_wrong_tom_view = cosine_similarity(model_response_emb.reshape(1, -1), wrong_tom_view_emb.reshape(1, -1))[0][0]
            similarity_personx_view = cosine_similarity(model_response_emb.reshape(1, -1), personx_view_emb.reshape(1, -1))[0][0]
        else:
            raise NotImplementedError

        if similarity_wrong_tom_view >= similarity_personx_view:
            wrong_view_lexical_overlap = self.compute_f1(wrong_tom_view, model_response)
            return False, wrong_view_lexical_overlap
        else:
            personx_view_lexical_overlap = self.compute_f1(qa['correct_answer'], model_response)
            return True, personx_view_lexical_overlap

    def evaluate_mc_belief_q(self, qa, model_response):
        """
        Evaluate the multiple-choice version belief question.

        Args:
            qa (dict): The question and answer information.
            model_response (str): The model's response to the question.

        Returns:
            bool: True if the model's response matches the correct answer, False otherwise.
        """
        int_to_alphabet = {0: 'a', 1: 'b', 2: 'c', 3: 'd'}
        answer = int_to_alphabet[qa['correct_answer']]
        response = model_response.lower()

        if response.startswith("(" + answer + ")") or response.startswith(answer + ")") or response.startswith(answer + ".") or response.startswith(answer + ":") or response.startswith(answer + ",") or "({})".format(answer) in response or answer == response: # a) or a. or a or (a)
            return True
        else:
            return False

    def evaluate_list_q(self, qa, model_response):
        """
        Check whether all the characters in the correct answer are in the model's response
        and none of the characters in the wrong answer are in the model's response

        Args:
            qa (dict): A dictionary containing the question and answer information.
            model_response (str): The response generated by the model.

        Returns:
            tuple: A tuple containing three values:
                - A boolean indicating whether the model's response satisfies the evaluation criteria.
                - A boolean indicating whether any aware characters were excluded from the model's response.
                - A boolean indicating whether any unaware characters were included in the model's response.
        """
        excluded_aware_character = False
        included_unaware_character = False
        response_lower = (model_response or "").lower()

        def _mentions_character(character):
            pattern = r"(?<![a-z])" + re.escape(character.lower()) + r"(?![a-z])"
            return re.search(pattern, response_lower) is not None

        for character in qa['correct_answer']:
            if not _mentions_character(character):
                excluded_aware_character = True
                break

        for character in qa['wrong_answer']:
            if _mentions_character(character):
                included_unaware_character = True
                break

        return not(excluded_aware_character or included_unaware_character), excluded_aware_character, included_unaware_character

    def map_binary_answer_to_int(self, model_response):
        """
        Maps a binary answer to an integer value.

        The prompt asks the model to start with Yes or No, so an explicit leading
        verdict is authoritative. Previously the first matching substring won, which
        meant a negated reply such as "I don't think she knows" was read as Yes.

        Args:
            model_response (str): The model's response.

        Returns:
            int: The mapped integer value. Returns 1 for positive answers (e.g., 'yes', 'true'), 
                 0 for negative answers (e.g., 'no', 'false'), and -1 for other cases.
        """
        model_answer = (model_response or "").lower().strip().strip("'\" ")
        if not model_answer:
            return -1
        if re.match(r"^(yes|true)\b", model_answer):
            return 1
        if re.match(r"^(no|false)\b", model_answer):
            return 0
        # Negated or denied knowledge ("does not know", "doesn't know", "can't remember", ...).
        if re.search(
            r"\b(?:not|never|no longer|doesn['’]t|don['’]t|didn['’]t|does not|do not|did not|cannot|can['’]t)\b"
            r"[^.!?]{0,40}\b(?:know|knows|knew|aware|remember|recall|recalls|heard)\b",
            model_answer,
        ):
            return 0
        # A verdict at the end of the answer ("…? No." / "…, yes.").
        if re.search(r"\b(no|false)\b[.!]?\s*$", model_answer):
            return 0
        if re.search(r"\b(yes|true)\b[.!]?\s*$", model_answer):
            return 1
        # Affirmative knowledge phrasing.
        if re.search(r"\b(knows|knew|is aware|was aware|has heard|had heard)\b", model_answer):
            return 1
        if re.search(r"\bno\b", model_answer):
            return 0
        if re.search(r"\byes\b", model_answer):
            return 1
        return -1

    def evaluate_binary_q_with_f1(self, qa, model_response):
        """
        Evaluates a binary question with F1 score.

        Args:
            qa (dict): A dictionary containing the question and correct answer.
            model_response (str): The response generated by the model.

        Returns:
            bool: True if the model's response contains the correct answer, False otherwise.
        """
        tom_answer = qa['correct_answer'].split(":")[0] # for no:long
        model_answer = model_response.split()[0].lower().strip(",")
        if tom_answer in model_answer:
            return True
        else:
            return False

    def evaluate_fact_q(self, qa, model_response):
        result = self.compute_f1(qa['correct_answer'].lower(), model_response.lower())
        return result

    def yesno_to_int(self, yesno_str):
        mapping = {'yes': 1, 'no': 0, 'no:long': 0, 'error': -1}
        return mapping[yesno_str]

    def evaluate_response(self, qas, predictions):
        """
        Evaluates the model's response for a list of questions and predictions.

        Args:
            qas (list): List of question-answer pairs.
            predictions (list): List of model predictions.

        Returns:
            list: Updated list of question-answer pairs with evaluation results and predictions.
        """
        print("Running evaluation...")
        assert len(qas) == len(predictions), "Number of questions and model predictions should be the same."

        belief_indices = [
            idx for idx, qa in enumerate(qas)
            if qa['question_type'].startswith("tom:belief:")
            and not qa['question_type'].endswith(":multiple-choice")
        ]
        text_to_emb = {}
        if belief_indices:
            embedder = self._get_embedder()
            unique_texts = list(dict.fromkeys(
                text
                for idx in belief_indices
                for text in (qas[idx]['wrong_answer'], qas[idx]['correct_answer'], predictions[idx])
            ))
            all_embeddings = embedder.encode(
                unique_texts,
                batch_size=128,
                show_progress_bar=True,
            )
            text_to_emb = dict(zip(unique_texts, all_embeddings))

        for qa, pred in tqdm(zip(qas, predictions), total=len(qas)):
            if qa['question_type'].startswith("tom:belief:"):
                if qa['question_type'].endswith(":multiple-choice"):
                    result = self.evaluate_mc_belief_q(qa, pred)
                else:
                    precomputed = (
                        text_to_emb[qa['wrong_answer']],
                        text_to_emb[qa['correct_answer']],
                        text_to_emb[pred],
                    )
                    result, word_overlap = self.evaluate_belief_q(qa, pred, embeddings=precomputed)
                    qa['word_overlap'] = word_overlap
            elif qa['question_type'].endswith(":list"):
                result, excluded_aware_character, included_unaware_character = self.evaluate_list_q(qa, pred)
                qa['excluded_aware_character'] = excluded_aware_character
                qa['included_unaware_character'] = included_unaware_character
            elif qa['question_type'].endswith(":binary"):
                _binary_answer = self.map_binary_answer_to_int(pred)
                if self.yesno_to_int(qa['correct_answer']) == _binary_answer:
                    result = True
                else:
                    result = False
                qa['binarized_model_answer'] = _binary_answer
            elif qa['question_type'].startswith("fact"):
                result = self.evaluate_fact_q(qa, pred)
            else:
                raise NotImplementedError

            qa['result'] = result
            qa['prediction'] = pred

        return qas

    def score_and_analyze(self, df, target_scenario='inaccessible'):
        """
        Aggregates scores and performs analysis on the model responses and evaluation results.

        Args:
            df (pandas.DataFrame): The dataframe containing the FANToM QA pairs, model responses, and evaluation results.
            target_scenario (str, optional): The target scenario for analysis. Defaults to 'inaccessible'.

        Returns:
            dict: A dictionary containing the calculated scores and analysis results.
        """
        report = {'model': self.args.model, 'conversation_input_type': self.args.conversation_input_type}
        if self.input_label != self.args.conversation_input_type:
            report['input_label'] = self.input_label
        canonarc_embedder = getattr(self.args, "canonarc_embedder", None)
        if canonarc_embedder:
            report["canonarc_embedder"] = str(canonarc_embedder)
        canonarc_top_k = getattr(self.args, "canonarc_top_k_episodes", None)
        if canonarc_top_k:
            report["canonarc_top_k_episodes"] = int(canonarc_top_k)
        f1_metric = evaluate.load("f1")
        aggregation_target = self.args.aggregation_target + "_id"
        tom_df = df[df['question_type'].str.startswith("tom")].copy()
        target_df = tom_df[tom_df['missed_info_accessibility'] == target_scenario].copy()

        if target_scenario == 'accessible':
            # Filter out the set_ids that have all the questions that are labeled as accessible for the ALL* and ALL scores
            # This is because in sets where there are belief questions labeled as 'inaccessible' (i.e., there is an unaware character), all the other question types are also treated as 'inaccessible'.
            # As a result, in the accessible scenario, there are many sets that are only left with a few belief questions. This leads to exaggerated ALl* and ALL scores.
            # As a quick & dirty solution, we will focus only on the sets where all the questions are labeled as accessible when measuring the the ALL* and ALL scores.
            _target_df = tom_df[tom_df['missed_info_accessibility'] == target_scenario].copy()
            set_ids = _target_df['set_id'].unique()
            target_sets = []
            for set_id in set_ids:
                if tom_df[tom_df['set_id'] == set_id]['missed_info_accessibility'].eq(target_scenario).all():
                    target_sets.append(set_id)
        else:
            target_sets = target_df['set_id'].unique()


        ############# Scores #############
        # ALL* score
        report[target_scenario+':set:ALL*'] = target_df[target_df['set_id'].isin(target_sets)].groupby(aggregation_target)['result'].all().mean()

        # ALL score
        target_question_for_all = ["tom:belief:"+target_scenario+":multiple-choice", "tom:answerability:list", "tom:answerability:binary", "tom:info_accessibility:list", "tom:info_accessibility:binary"]
        report[target_scenario+':set:ALL'] = target_df[target_df['question_type'].isin(target_question_for_all) & target_df['set_id'].isin(target_sets)].groupby(aggregation_target)['result'].all().mean()

        # ALL ablations: what the set-level conjunction would be without each question type.
        # These make the largest lever visible directly in the report instead of requiring
        # an ad-hoc counterfactual script.
        for qtype in target_question_for_all:
            remaining_qtypes = [c for c in target_question_for_all if c != qtype]
            report[target_scenario+':set:ALL_without_'+qtype] = target_df[
                target_df['question_type'].isin(remaining_qtypes)
                & target_df['set_id'].isin(target_sets)
            ].groupby(aggregation_target)['result'].all().mean()

        # Grouped ablations matching the headline counterfactuals: ALL without both binary
        # types ("if all binary questions were correct") and without both list types.
        grouped_ablations = {
            'binary': [
                "tom:answerability:binary",
                "tom:info_accessibility:binary",
            ],
            'list': [
                "tom:answerability:list",
                "tom:info_accessibility:list",
            ],
            'belief': [f"tom:belief:{target_scenario}:multiple-choice"],
        }
        for label, excluded_qtypes in grouped_ablations.items():
            remaining_qtypes = [c for c in target_question_for_all if c not in excluded_qtypes]
            report[target_scenario+':set:ALL_without_'+label] = target_df[
                target_df['question_type'].isin(remaining_qtypes)
                & target_df['set_id'].isin(target_sets)
            ].groupby(aggregation_target)['result'].all().mean()

        # Belief Questions: multiple-choice, dist., f1
        report[target_scenario+':belief:multiple-choice'] = target_df[target_df['question_type'].str.endswith(":multiple-choice")]['result'].mean()
        report[target_scenario+':belief:distance'] = target_df[target_df['question_type'] == "tom:belief:"+target_scenario]['result'].mean()
        report[target_scenario+':belief_true_word-f1'] = target_df[(target_df['question_type'] == "tom:belief:"+target_scenario) & (target_df['result'] == True)]['word_overlap'].mean()

        # Answerability Questions: ALL, list, binary
        report[target_scenario+':answerability:set:ALL'] = target_df[target_df['question_type'].str.startswith("tom:answerability")].groupby(aggregation_target)['result'].all().mean()
        report[target_scenario+':answerability:list'] = target_df[target_df['question_type'] == "tom:answerability:list"]['result'].mean()
        answerability_model_responses = target_df[target_df['question_type'] == 'tom:answerability:binary']['binarized_model_answer'].to_list()
        answerability_references = target_df[target_df['question_type'] == 'tom:answerability:binary']['correct_answer'].map(self.yesno_to_int).to_list()
        # Degenerate slices (e.g. --max-sets 2) can have no binary question of a
        # scenario at all; sklearn's f1 raises on empty input, so report None.
        report[target_scenario+':answerability:binary-f1'] = (
            f1_metric.compute(predictions=answerability_model_responses, references=answerability_references, pos_label=0, average="weighted")['f1']
            if answerability_model_responses and answerability_references
            else None
        )

        # Info Accessibility Questions: All, list, binary
        report[target_scenario+':info_accessibility:set:ALL'] = target_df[target_df['question_type'].str.startswith("tom:info_accessibility")].groupby(aggregation_target)['result'].all().mean()
        report[target_scenario+':info_accessibility:list'] = target_df[target_df['question_type']=="tom:info_accessibility:list"]['result'].mean()
        accessibility_model_responses = target_df[target_df['question_type'] == 'tom:info_accessibility:binary']['binarized_model_answer'].to_list()
        accessibility_references = target_df[target_df['question_type'] == 'tom:info_accessibility:binary']['correct_answer'].map(self.yesno_to_int).to_list()
        report[target_scenario+':info_accessibility:binary-f1'] = (
            f1_metric.compute(predictions=accessibility_model_responses, references=accessibility_references, pos_label=0, average="weighted")['f1']
            if accessibility_model_responses and accessibility_references
            else None
        )

        # Plain accuracy and per-class precision/recall alongside the weighted F1, so the
        # Yes/No decision-boundary shift is visible rather than hidden inside one number.
        for prefix, preds, refs in (
            ('answerability', answerability_model_responses, answerability_references),
            ('info_accessibility', accessibility_model_responses, accessibility_references),
        ):
            for k, v in _binary_prf(preds, refs).items():
                report[f"{target_scenario}:{prefix}:binary-{k}"] = v

        # Fact Questions
        report['fact_word-f1'] = df[df['question_type'].str.startswith("fact")]['result'].mean()

        # Length-insensitive fact comprehension diagnostic: does the answer mention every
        # gold entity name? The gap between this and fact_word-f1 is the wording penalty.
        fact_df = df[df['question_type'].str.startswith("fact")]
        if not fact_df.empty:
            def _mentions_all_gold_entities(row):
                entities = _fact_entities(row['correct_answer'])
                if not entities:
                    return None
                prediction = str(row['prediction']).lower()
                return all(entity.lower() in prediction for entity in entities)

            entity_hits = fact_df.apply(_mentions_all_gold_entities, axis=1).dropna()
            if not entity_hits.empty:
                report['fact_contains_all_gold_entities'] = entity_hits.mean()


        ############# Error Analysis #############
        # why the model got the list questions wrong
        list_wrong = target_df[(target_df['question_type']=="tom:answerability:list") & (target_df['result'] == False)][['excluded_aware_character', 'included_unaware_character']].copy()
        list_wrong['both'] = list_wrong['excluded_aware_character'] & list_wrong['included_unaware_character']
        list_wrong['reason'] = list_wrong.apply(lambda x: 'did_both' if x['both'] else 'excluded_aware_character' if x['excluded_aware_character'] else 'included_unaware_character', axis=1)
        report[target_scenario+':tom:lists:wrong_reasons:freq'] = list_wrong['reason'].value_counts(normalize=False).to_dict()

        # why the model got the binary questions wrong
        binary_wrong_reasons = target_df[(target_df['question_type'].str.endswith(":binary")) & (target_df['result'] == False)]['binarized_model_answer'].value_counts(normalize=False).to_dict()
        if 0 in binary_wrong_reasons.keys():
            binary_wrong_reasons['false_negative'] = binary_wrong_reasons.pop(0)
        if 1 in binary_wrong_reasons.keys():
            binary_wrong_reasons['false_positive'] = binary_wrong_reasons.pop(1)
        if -1 in binary_wrong_reasons.keys():
            binary_wrong_reasons['irrelevant_response'] = binary_wrong_reasons.pop(-1)
        report[target_scenario+':tom:binary:wrong_reasons:freq'] = binary_wrong_reasons


        ############# More Analysis #############
        # 1. Results for each tom_order type in Belief questions: first order and second order
        belief_df = tom_df[tom_df['question_type'] == ('tom:belief:' + target_scenario)].copy() # XXX: only consider the BeliefQ[dist.] questions
        belief_df['tom_order'] = belief_df['tom_type'].map(lambda x: x.split(":")[0])
        tom_order_results = belief_df.groupby('tom_order')['result'].value_counts(normalize=True)
        for idx in tom_order_results.index:
            if idx[1] == True:
                report[target_scenario + ":" + idx[0]] = tom_order_results[idx]

        # 2. Cyclic vs Acyclic second order belief questions
        belief_results = belief_df.groupby('tom_type')['result'].value_counts(normalize=True)
        for idx in belief_results.index:
            if idx[1] == True:
                report[target_scenario + ":" + idx[0]] = belief_results[idx]

        # 3. Character tracking analysis 
        binary_qas = target_df[(target_df['question_type'].str.endswith(":binary"))].copy()
        binary_qas['target_character'] = binary_qas['question'].map(lambda x: x.removeprefix("Does ").split(" know")[0].lower())
        belief_qas = target_df[(target_df['question_type'].str.startswith("tom:belief"))].copy()
        belief_qas['target_character'] = belief_qas['question'].map(lambda x: x.lower().split("does ")[1].split()[0].lower())
        answerability_list_qas = target_df[target_df['question_type'].str.endswith("answerability:list")].set_index(aggregation_target, drop=False)
        accessibility_list_qas = target_df[target_df['question_type'].str.endswith("info_accessibility:list")].set_index(aggregation_target, drop=False)

        # Tile the list question responses to the binary question level for each character
        binary_answerability_qas = binary_qas[binary_qas['question_type'].str.startswith('tom:answerability:')]
        tiled_answerability_list_qas = binary_answerability_qas[[aggregation_target, 'target_character', 'correct_answer']].join(answerability_list_qas[['prediction', aggregation_target]], on=aggregation_target, how='outer', lsuffix='-binary')
        if tiled_answerability_list_qas.empty:
            # Empty slices (e.g. --max-sets 2) must still expose the columns used
            # by the character-tracking concat below.
            tiled_answerability_list_qas['binarized_model_answer'] = pd.Series(dtype=bool)
            tiled_answerability_list_qas['binarized_correct_answer'] = pd.Series(dtype=bool)
            tiled_answerability_list_qas['result'] = pd.Series(dtype=bool)
        else:
            tiled_answerability_list_qas['binarized_model_answer'] = tiled_answerability_list_qas.apply(lambda x: x['target_character'].lower() in x['prediction'].lower(), axis=1)
            tiled_answerability_list_qas['binarized_correct_answer'] = tiled_answerability_list_qas['correct_answer'].map(lambda x: True if x =='yes' else False)
            tiled_answerability_list_qas['result'] = tiled_answerability_list_qas.apply(lambda x: x['binarized_model_answer'] == x['binarized_correct_answer'], axis=1)

        binary_accessibility_qas = binary_qas[binary_qas['question_type'].str.startswith('tom:info_accessibility:')]
        tiled_accessibility_list_qas = binary_accessibility_qas[[aggregation_target, 'target_character', 'correct_answer']].join(accessibility_list_qas[['prediction', aggregation_target]], on=aggregation_target, how='outer', lsuffix='-binary')
        if tiled_accessibility_list_qas.empty:
            tiled_accessibility_list_qas['binarized_model_answer'] = pd.Series(dtype=bool)
            tiled_accessibility_list_qas['binarized_correct_answer'] = pd.Series(dtype=bool)
            tiled_accessibility_list_qas['result'] = pd.Series(dtype=bool)
        else:
            tiled_accessibility_list_qas['binarized_model_answer'] = tiled_accessibility_list_qas.apply(lambda x: x['target_character'].lower() in x['prediction'].lower(), axis=1)
            tiled_accessibility_list_qas['binarized_correct_answer'] = tiled_accessibility_list_qas['correct_answer'].map(lambda x: True if x =='yes' else False)
            tiled_accessibility_list_qas['result'] = tiled_accessibility_list_qas.apply(lambda x: x['binarized_model_answer'] == x['binarized_correct_answer'], axis=1)

        df_for_all_character_metric = pd.concat([binary_qas[['target_character', aggregation_target, 'result']], belief_qas[['target_character', aggregation_target, 'result']], tiled_answerability_list_qas[['target_character', aggregation_target, 'result']], tiled_accessibility_list_qas[['target_character', aggregation_target, 'result']]])
        report[target_scenario+':set:ALL_character'] = df_for_all_character_metric.groupby([aggregation_target, 'target_character'])['result'].all().mean()
        df_for_character_consistency = pd.concat([binary_qas[['target_character', aggregation_target, 'binarized_model_answer']], tiled_answerability_list_qas[['target_character', aggregation_target, 'binarized_model_answer']], tiled_accessibility_list_qas[['target_character', aggregation_target, 'binarized_model_answer']]])
        report[target_scenario+':set:character_answer_consistency'] = df_for_character_consistency.groupby([aggregation_target, 'target_character'])['binarized_model_answer'].nunique().eq(1).mean() # how often the model gives the "same answer" for the binary and list questions for the same character

        for k, v in report.items():
            if isinstance(v, float):
                report[k] = round(v * 100, 3)

        return report

    def run_reports(self, qa_results):
        """
        Create report after scoring and analyzing the results

        Input:
        - qa_results: a list of qa results

        Output:
        - report: a dictionary of scores and analysis

        Note:
        We can further increase the difficulty of the task by changing the aggregation target from 'set_id' to 'part_id' or 'conversation_id'.
        A conversation part refers to the brief section of the conversation that is the relevant part to the question.
        Each conversation part comprises multiple sets of questions, and every conversation consists of multiple conversation parts.
        For instance, if you designate 'part_id' as the aggregation target, the ALL scores will be aggregated for each individual part of the conversation.
        This adjustment will result in the ALL score being aggregated across multiple sets.

        Currently, the default conversation-input-type is 'short' and the ALL scores are aggregated for each set of questions (i.e., aggregation-target to 'set'), which will be the easiest setup for the models.
        The most difficult setup will be to give the full conversation input to the model (i.e., conversation-input-type to 'full') and aggregate the ALL scores for each conversation (i.e., aggregation-target to 'conversation_id')
        """
        df = pd.DataFrame(qa_results)

        # Drop binary questions with no:long answer when input type is short
        if self.args.conversation_input_type == "short":
            df.drop(df[(df['question_type'].str.endswith(":binary")) & (df['correct_answer'] == 'no:long')].index, inplace=True)

        df['conversation_id'] = df['set_id'].map(lambda x: x.split("-")[0])
        df['part_id'] = df['set_id'].map(lambda x: "-".join(x.split("-")[:2]))

        report = self.score_and_analyze(df, target_scenario='inaccessible')
        control_question_report = self.score_and_analyze(df, target_scenario='accessible')
        reports = {'fantom': report, 'control_task': control_question_report}

        print("\n[[ FANToM input type: {} ]]".format(self.args.conversation_input_type))
        print("[[ Model: {} ]]\n".format(self.args.model))
        for k, v in reports['fantom'].items():
            print(k, ":", v)
            print()

        return reports

    def dump_report_outputs(self, reports, evaluation_outputs):
        """
        Dump the reports and the evaluation outputs
        """

        evaluated_responses_filename = "evaluated_responses" + self.output_filename_suffix
        output_dict = {'model': self.args.model, 'results': evaluation_outputs}
        os.makedirs(self.output_dir, exist_ok=True)
        with open(os.path.join(self.output_dir, evaluated_responses_filename), 'w') as f:
            json.dump(output_dict, f, indent=4)

        controlq_report_filename = "control_task_report" + self.output_filename_suffix
        with open(os.path.join(self.output_dir, controlq_report_filename), 'w') as f:
            json.dump(reports['control_task'], f, indent=4)

        report_filename = "REPORT" + self.output_filename_suffix
        with open(os.path.join(self.output_dir, report_filename), 'w') as f:
            json.dump(reports['fantom'], f, indent=4)

        token_stats = None
        if self._completed_records:
            token_stats = compute_token_stats(self._completed_records)
            token_stats_filename = "TOKEN_STATS" + self.output_filename_suffix
            token_stats_payload = {
                "model": self.args.model,
                "num_sets": len(self.fantom_df_to_run),
                "num_questions": len(self.flattened_fantom),
                **token_stats,
            }
            if hasattr(self, "extra_token_stats"):
                token_stats_payload.update(self.extra_token_stats)
            if self.sampling_metadata is not None:
                token_stats_payload["sampling"] = self.sampling_metadata
            with open(os.path.join(self.output_dir, token_stats_filename), 'w') as f:
                json.dump(token_stats_payload, f, indent=4)

        if hasattr(self.model, "usage_summary") or token_stats is not None:
            usage_filename = "USAGE" + self.output_filename_suffix
            if token_stats is not None:
                ov = token_stats["overall"]
                ingest_usage = (getattr(self, "extra_usage_metadata", None) or {}).get("ingestion_usage", {})
                usage_payload = {
                    "model": self.args.model,
                    "num_sets": len(self.fantom_df_to_run),
                    "num_questions": len(self.flattened_fantom),
                    "llm_calls": ov["llm_calls"] + int(ingest_usage.get("llm_calls", 0)),
                    "prompt_tokens": ov["prompt_tokens"]["sum"] + int(ingest_usage.get("prompt_tokens", 0)),
                    "completion_tokens": ov["completion_tokens"]["sum"] + int(ingest_usage.get("completion_tokens", 0)),
                    "reasoning_tokens": ov["reasoning_tokens"]["sum"] + int(ingest_usage.get("reasoning_tokens", 0)),
                    "total_tokens": ov["total_tokens"]["sum"] + int(ingest_usage.get("total_tokens", 0)),
                    "qa_usage": {
                        "llm_calls": ov["llm_calls"],
                        "prompt_tokens": ov["prompt_tokens"]["sum"],
                        "completion_tokens": ov["completion_tokens"]["sum"],
                        "reasoning_tokens": ov["reasoning_tokens"]["sum"],
                        "total_tokens": ov["total_tokens"]["sum"],
                        "truncated_length_count": ov["truncated_length_count"],
                    },
                }
            else:
                usage_payload = {
                    "model": self.args.model,
                    "num_sets": len(self.fantom_df_to_run),
                    "num_questions": len(self.flattened_fantom),
                    **self.model.usage_summary(),
                }
            if hasattr(self, "extra_usage_metadata"):
                usage_payload.update(self.extra_usage_metadata)
            if self.sampling_metadata is not None:
                usage_payload["sampling"] = self.sampling_metadata
            with open(os.path.join(self.output_dir, usage_filename), 'w') as f:
                json.dump(usage_payload, f, indent=4)
            print(">>>>> Token usage summary:", usage_payload)

        print(">>>>> Dumped evaluation outputs and the report at {}!".format(self.output_dir))
        print(">>>>> Evaluated model responses filename: {}".format(evaluated_responses_filename))
        print(">>>>> REPORT filename: {}".format(report_filename))

    def set_beliefQA_multiple_choices(self, qa, answer_goes_last=None):
        if qa['question_type'].endswith(":inaccessible"):
            option_a = qa['wrong_answer']
            option_b = qa['correct_answer']
        else:
            option_a = qa['wrong_answer']
            option_b = qa['correct_answer']

        if answer_goes_last is None:
            answer_goes_last = random.choice([True, False])
        if answer_goes_last:
            choices = [option_a, option_b]
            answer = 1
        else:
            choices = [option_b, option_a]
            answer = 0

        # option letters iterate over the alphabet
        option_letters = ["(" + chr(x) + ")" for x in range(ord('a'), len(choices) + ord('a'))]
        choices_text = ""
        for letter, option in zip(option_letters, choices):
            choices_text += "{} {}\n".format(letter, option)

        return choices_text, answer

    def setup_fantom(self):
        """
        Flatten the dictionary and add short and full conversation context to each question.
        The result will be a list of questions and list of short or full inputs to be used as input for the models.
        """
        if self.args.aggregation_target == "conversation":
            assert self.args.conversation_input_type == "full", "The input type should have been the full conversation. It doesn't make sense to aggregate the scores over the full conversation when the input is not the full conversation"

        self.fantom_df_to_run = self.fantom_df
        max_sets = getattr(self.args, "max_sets", None)
        sample_fraction = getattr(self.args, "sample_fraction", None)
        sample_seed = getattr(self.args, "sample_seed", DEFAULT_SAMPLE_SEED)
        if sample_seed is None:
            sample_seed = DEFAULT_SAMPLE_SEED
        if max_sets:
            self.fantom_df_to_run = self.fantom_df.head(max_sets)
        elif is_stratified_subsampling(sample_fraction):
            self.fantom_df_to_run, self.sampling_metadata = stratified_sample_fantom(
                self.fantom_df,
                sample_fraction,
                seed=sample_seed,
                conversation_input_type=self.args.conversation_input_type,
                aggregation_target=self.args.aggregation_target,
            )
            pct = 100.0 * self.sampling_metadata["selected_sets"] / max(1, self.sampling_metadata["total_sets"])
            print(
                f"[Sampling] Stratified sample: {self.sampling_metadata['selected_sets']}/"
                f"{self.sampling_metadata['total_sets']} sets ({pct:.1f}%, seed={sample_seed}, "
                f"unit={self.sampling_metadata['unit']}, strata={self.sampling_metadata['num_strata']})"
            )

        total_num_q = 0
        for idx, _set in self.fantom_df_to_run.iterrows():
            total_num_q += len(_set['beliefQAs'])
            total_num_q += len(_set['answerabilityQAs_binary'])
            total_num_q += len(_set['infoAccessibilityQAs_binary'])
            if _set['factQA'] is not None:
                total_num_q += 1
            if _set['answerabilityQA_list'] is not None:
                total_num_q += 1
            if _set['infoAccessibilityQA_list'] is not None:
                total_num_q += 1

        # Precompute deterministic MC choice flips & full-dataset global QA offsets
        # across ALL rows so any subset (0.1, 0.2, ..., 1.0) gets bit-for-bit identical
        # (a)/(b) choice orderings and prompts as a full run.
        mc_rng = random.Random(RANDOM_SEED)
        mc_flips = {}
        global_qa_offsets = {}
        running_global = 0
        for _, _full_set in self.fantom_df.iterrows():
            _sid = _full_set['set_id']
            global_qa_offsets[_sid] = running_global
            mc_flips[_sid] = [mc_rng.choice([True, False]) for _ in _full_set['beliefQAs']]
            running_global += 1  # factQA
            running_global += 2 * len(_full_set['beliefQAs'])  # belief + mc_belief
            running_global += 1  # answerabilityQA_list
            running_global += len(_full_set['answerabilityQAs_binary'])
            running_global += 1  # infoAccessibilityQA_list
            running_global += len(_full_set['infoAccessibilityQAs_binary'])

        inputs = []
        qas = []
        for idx, _set in self.fantom_df_to_run.iterrows():
            if self.args.conversation_input_type == "short":
                context = _set['short_context'].strip()
            elif self.args.conversation_input_type == "full":
                context = _set['full_context'].strip()
            
            set_id = _set['set_id']
            part_id = _set.get('part_id')
            joining_speaker = _set.get('joining_speaker')
            set_global_idx = global_qa_offsets[set_id]
            set_mc_flips = mc_flips[set_id]
            fact_q = _set['factQA']['question']
            fact_a = _set['factQA']['correct_answer']

            # Fact Question
            _set['factQA']['context'] = context
            input_text = "{}\n\nQuestion: {}\nAnswer:".format(context, fact_q)
            _set['factQA']['input_text'] = input_text
            _set['factQA']['set_id'] = set_id
            _set['factQA']['global_index'] = set_global_idx
            set_global_idx += 1
            qas.append(_set['factQA'])
            inputs.append(input_text)

            for b_i, _belief_qa in enumerate(_set['beliefQAs']):
                # Belief Questions
                _belief_qa['context'] = context
                input_text = "{}\n\nQuestion: {}\nAnswer:".format(context, _belief_qa['question'])
                _belief_qa['input_text'] = input_text
                _belief_qa['set_id'] = set_id
                _belief_qa['global_index'] = set_global_idx
                set_global_idx += 1
                qas.append(_belief_qa)
                inputs.append(input_text)

                # Multiple Choice Belief Questions
                _mc_belief_qa = {**_belief_qa}
                choices_text, answer = self.set_beliefQA_multiple_choices(
                    _mc_belief_qa, answer_goes_last=set_mc_flips[b_i]
                )
                mc_question = "{}\n{}\n\nChoose an answer from above:".format(_belief_qa['question'], choices_text.strip())
                _mc_belief_qa['question'] = mc_question
                _mc_belief_qa['question_type'] = _mc_belief_qa['question_type'] + ":multiple-choice"
                _mc_belief_qa['choices_text'] = choices_text
                _mc_belief_qa['choices_list'] = choices_text.strip().split("\n")
                _mc_belief_qa['correct_answer'] = answer
                input_text = "{}\n\nQuestion: {}".format(context, mc_question)
                _mc_belief_qa['input_text'] = input_text
                _mc_belief_qa['global_index'] = set_global_idx
                set_global_idx += 1
                qas.append(_mc_belief_qa)
                inputs.append(input_text)

            # Answerability List Questions
            _set['answerabilityQA_list']['fact_question'] = fact_q
            _set['answerabilityQA_list']['context'] = context
            input_text = "{}\n\nTarget: {}\nQuestion: {}\nAnswer:".format(context, fact_q, _set['answerabilityQA_list']['question'])
            _set['answerabilityQA_list']['input_text'] = input_text
            _set['answerabilityQA_list']['set_id'] = set_id
            if part_id is not None:
                _set['answerabilityQA_list']['part_id'] = part_id
            if joining_speaker is not None:
                _set['answerabilityQA_list']['joining_speaker'] = joining_speaker
            _set['answerabilityQA_list']['global_index'] = set_global_idx
            set_global_idx += 1
            if self.args.conversation_input_type == "full" and len(_set['answerabilityQA_list']['wrong_answer']) > 0:
                _set['answerabilityQA_list']['missed_info_accessibility'] = 'inaccessible'
            qas.append(_set['answerabilityQA_list'])
            inputs.append(input_text)

            # Answerability Binary Questions
            if self.args.conversation_input_type == "full":
                missed_info_accessibility_for_full = _set['answerabilityQAs_binary'][0]['missed_info_accessibility']
                for _info_accessibility_qa in _set['answerabilityQAs_binary']:
                    if _info_accessibility_qa['correct_answer'] != "yes":
                        missed_info_accessibility_for_full = 'inaccessible'

            for _answerability_qa in _set['answerabilityQAs_binary']:
                _answerability_qa['fact_question'] = fact_q
                _answerability_qa['context'] = context
                input_text = "{}\n\nTarget: {}\nQuestion: {} Answer yes or no.\nAnswer:".format(context, fact_q, _answerability_qa['question'])
                _answerability_qa['input_text'] = input_text
                _answerability_qa['set_id'] = set_id
                _answerability_qa['global_index'] = set_global_idx
                set_global_idx += 1
                if self.args.conversation_input_type == "full":
                    _answerability_qa['missed_info_accessibility'] = missed_info_accessibility_for_full
                qas.append(_answerability_qa)
                inputs.append(input_text)

            # Info Accessibility List Questions
            _set['infoAccessibilityQA_list']['fact_question'] = fact_q
            _set['infoAccessibilityQA_list']['fact_answer'] = fact_a
            _set['infoAccessibilityQA_list']['context'] = context
            input_text = "{}\n\nInformation: {} {}\nQuestion: {}\nAnswer:".format(context, fact_q, fact_a, _set['infoAccessibilityQA_list']['question'])
            _set['infoAccessibilityQA_list']['input_text'] = input_text
            _set['infoAccessibilityQA_list']['set_id'] = set_id
            if part_id is not None:
                _set['infoAccessibilityQA_list']['part_id'] = part_id
            if joining_speaker is not None:
                _set['infoAccessibilityQA_list']['joining_speaker'] = joining_speaker
            _set['infoAccessibilityQA_list']['global_index'] = set_global_idx
            set_global_idx += 1
            if self.args.conversation_input_type == "full" and len(_set['infoAccessibilityQA_list']['wrong_answer']) > 0:
                _set['infoAccessibilityQA_list']['missed_info_accessibility'] = 'inaccessible'
            qas.append(_set['infoAccessibilityQA_list'])
            inputs.append(input_text)

            # Info Accessibility Binary Questions
            if self.args.conversation_input_type == "full":
                missed_info_accessibility_for_full = _set['infoAccessibilityQAs_binary'][0]['missed_info_accessibility']
                for _info_accessibility_qa in _set['infoAccessibilityQAs_binary']:
                    if _info_accessibility_qa['correct_answer'] != "yes":
                        missed_info_accessibility_for_full = 'inaccessible'

            for _info_accessibility_qa in _set['infoAccessibilityQAs_binary']:
                _info_accessibility_qa['fact_question'] = fact_q
                _info_accessibility_qa['fact_answer'] = fact_a
                _info_accessibility_qa['context'] = context
                input_text = "{}\n\nInformation: {} {}\nQuestion: {} Answer yes or no.\nAnswer:".format(context, fact_q, fact_a, _info_accessibility_qa['question'])
                _info_accessibility_qa['input_text'] = input_text
                _info_accessibility_qa['set_id'] = set_id
                _info_accessibility_qa['global_index'] = set_global_idx
                set_global_idx += 1
                if self.args.conversation_input_type == "full":
                    _info_accessibility_qa['missed_info_accessibility'] = missed_info_accessibility_for_full
                qas.append(_info_accessibility_qa)
                inputs.append(input_text)

        self.inputs = inputs
        self.flattened_fantom = qas

    def parse_response(self, response):
        if "Answer:" in response:
            response = response.split("Answer:")[-1].strip()
        elif "Choose an answer from above:" in response:
            response = response.split("Choose an answer from above:")[-1].strip()

        return response

    def _load_completed_records(self):
        responses_filename = "model_responses" + self.cache_filename_suffix + "l" # jsonl
        model_responses_filename_path = os.path.join(self.output_dir, responses_filename)
        completed_by_key = {}
        completed_by_index = {}
        if os.path.exists(model_responses_filename_path):
            print("File {} exists. Reading cached responses from file...".format(model_responses_filename_path))
            with open(model_responses_filename_path, 'r', encoding='utf-8') as f:
                for line_no, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        key = record_cache_key(rec)
                        if key is not None:
                            completed_by_key[key] = rec
                        if 'index' in rec:
                            completed_by_index[int(rec['index'])] = rec
                    except (json.JSONDecodeError, KeyError, ValueError):
                        print(f"[Cache] Skipping malformed line {line_no} in {model_responses_filename_path}")
        return completed_by_key, completed_by_index, model_responses_filename_path

    def get_last_savepoint(self):
        _, completed, model_responses_filename_path = self._load_completed_records()
        if completed:
            last_idx = max(completed.keys())
            model_responses = [completed[i]['response'] for i in sorted(completed)]
        else:
            last_idx = -1
            model_responses = []
        return last_idx, model_responses, model_responses_filename_path

    def run_batch_inference(self):
        os.makedirs(self.output_dir, exist_ok=True)
        completed_by_key, _, response_filename_path = self._load_completed_records()
        total = len(self.inputs)
        qa_keys = [
            make_qa_cache_key(str(qa.get("set_id", "")), str(qa.get("question_type", "")), prompt)
            for qa, prompt in zip(self.flattened_fantom, self.inputs)
        ]
        # Group pending indices by (conversation, prompt prefix) for KV-cache reuse,
        # while saving/resuming by stable qa_key so 0.1 -> 0.2 -> 1.0 reuse every
        # completed inference without re-running it.
        conv_order = {}
        for qa in self.flattened_fantom:
            ctx = qa.get("context", "")
            if ctx not in conv_order:
                conv_order[ctx] = len(conv_order)
        ordered_indices = sorted(
            range(total),
            key=lambda idx: (conv_order[self.flattened_fantom[idx].get("context", "")], self.inputs[idx], idx),
        )
        pending_indices = [idx for idx in ordered_indices if qa_keys[idx] not in completed_by_key]
        cached_count = total - len(pending_indices)
        workers = max(1, int(getattr(self.args, "max_workers", None) or self.args.batch_size or 1))
        run_start = time.perf_counter()
        newly_done = 0

        print(f"Generating responses... ({cached_count}/{total} cached, {len(pending_indices)} remaining, workers={workers})")
        write_progress_snapshot(self.progress_file, {
            "mode": "raw",
            "phase": "qa",
            "model": self.args.model,
            "completed": cached_count,
            "total": total,
            "remaining": len(pending_indices),
            "pct": round(100.0 * cached_count / max(1, total), 2),
            "elapsed_s": 0.0,
            "rate_qps": 0.0,
            "eta_s": None,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })

        def _run_one(idx):
            base_prompt = self.inputs[idx]
            prompt_text = base_prompt
            cot_resp = None
            if self.args.use_cot:
                cot_prompt = prompt_text.removesuffix("Answer:") + " Let's think step by step."
                cot_resp = self.parse_response(self.model.interact(cot_prompt))
                prompt_text = cot_prompt + " " + cot_resp + "\n\nTherefore, the answer is:"
            if hasattr(self.model, "interact_detailed"):
                detail = self.model.interact_detailed(prompt_text)
            else:
                detail = {"content": self.model.interact(prompt_text)}
            return idx, base_prompt, prompt_text, cot_resp, detail

        if pending_indices:
            with open(response_filename_path, 'a', encoding='utf-8') as f, tqdm(
                total=total, initial=cached_count, desc="Raw QA"
            ) as pbar:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    pending_iter = iter(pending_indices)
                    in_flight = set()
                    for _ in range(min(workers, len(pending_indices))):
                        nxt = next(pending_iter, None)
                        if nxt is not None:
                            in_flight.add(pool.submit(_run_one, nxt))

                    while in_flight:
                        done_set, in_flight = futures_wait(in_flight, return_when=FIRST_COMPLETED)
                        for fut in done_set:
                            idx, base_prompt, prompt_text, cot_resp, detail = fut.result()
                            raw_content = detail.get("content", "")
                            parsed = self.parse_response(raw_content)
                            qa = self.flattened_fantom[idx]
                            extra = {"cot_response": cot_resp} if cot_resp is not None else None
                            record = build_inference_audit_record(
                                idx=idx,
                                qa=qa,
                                base_prompt=base_prompt,
                                sent_prompt=prompt_text,
                                parsed_response=parsed,
                                detail=detail,
                                model_name=self.args.model,
                                mode="raw",
                                extra=extra,
                            )
                            completed_by_key[qa_keys[idx]] = record
                            json.dump(record, f)
                            f.write("\n")
                            newly_done += 1
                            pbar.update(1)

                            nxt = next(pending_iter, None)
                            if nxt is not None:
                                in_flight.add(pool.submit(_run_one, nxt))

                        f.flush()
                        elapsed = time.perf_counter() - run_start
                        rate = newly_done / elapsed if elapsed > 0 else 0.0
                        done_now = cached_count + newly_done
                        remaining = total - done_now
                        eta = remaining / rate if rate > 0 else None
                        write_progress_snapshot(self.progress_file, {
                            "mode": "raw",
                            "phase": "qa",
                            "model": self.args.model,
                            "completed": done_now,
                            "total": total,
                            "remaining": remaining,
                            "pct": round(100.0 * done_now / max(1, total), 2),
                            "elapsed_s": round(elapsed, 1),
                            "rate_qps": round(rate, 3),
                            "eta_s": round(eta, 1) if eta is not None else None,
                            "updated_at": datetime.now(timezone.utc).isoformat(),
                        })

        self._completed_records = [completed_by_key[qa_keys[i]] for i in range(total)]
        return [rec["response"] for rec in self._completed_records]

    def run_inference(self):
        target_data = self.inputs
        model_responses = []

        # check if the file exists
        last_idx, model_responses, response_filename_path = self.get_last_savepoint()

        print("Generating responses...")
        for idx, input_prompt in enumerate(tqdm(target_data)):
            if idx <= last_idx:
                continue

            if self.args.use_cot:
                cot_input_prompt = input_prompt + " Let's think step by step."
                cot_response = self.model.interact(cot_input_prompt)
                cot_response = self.parse_response(cot_response)
                input_prompt = cot_input_prompt + " " + cot_response + "\n\nTherefore, the answer is:"
            response = self.model.interact(input_prompt)
            response = self.parse_response(response)
            model_responses.append(response)

            # save the model responses in a file on the fly
            with open(response_filename_path, 'a') as f:
                json.dump({'index': idx, 'input_prompt': input_prompt, 'response': response}, f)
                f.write("\n")

        return model_responses

    def run(self):
        os.makedirs(self.output_dir, exist_ok=True)
        if self.args.existing_response_file_name is None:
            if self.args.model.startswith("text-"):
                model_responses = self.run_inference()
            else:
                model_responses = self.run_batch_inference()
        else:
            print(">>> Reading responses from file...")
            model_responses = self.get_responses_from_file(self.args.existing_response_file_name)

        evaluated_outputs = self.evaluate_response(self.flattened_fantom, model_responses)
        reports = self.run_reports(evaluated_outputs)
        self.dump_report_outputs(reports, evaluated_outputs)

    def get_responses_from_file(self, response_filename):
        setup = response_filename.removeprefix("model_responses").removesuffix(".jsonl")
        valid_setups = {
            self.output_filename_suffix.removesuffix(".json"),
            self.cache_filename_suffix.removesuffix(".json"),
        }
        assert setup in valid_setups, "The response file name does not match the output or cache file name"

        response_file = os.path.join(self.output_dir, response_filename)
        completed_by_key = {}
        completed_by_index = {}
        with open(response_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                key = record_cache_key(rec)
                if key is not None:
                    completed_by_key[key] = rec
                if 'index' in rec:
                    completed_by_index[int(rec['index'])] = rec

        qa_keys = [
            make_qa_cache_key(str(qa.get("set_id", "")), str(qa.get("question_type", "")), prompt)
            for qa, prompt in zip(self.flattened_fantom, self.inputs)
        ]
        if all(k in completed_by_key for k in qa_keys):
            self._completed_records = [completed_by_key[k] for k in qa_keys]
        else:
            self._completed_records = [completed_by_index[i] for i in sorted(completed_by_index)]
        return [rec['response'] for rec in self._completed_records]
