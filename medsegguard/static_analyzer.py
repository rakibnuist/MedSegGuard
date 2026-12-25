"""Static Analysis Engine for MedSegGuard supporting 4 controlled evaluation modes:
  1. 'regex'         : Naive lexical regex baseline (suffers high FPR on comments & safe idioms).
  2. 'security_only' : Bandit-style Python security-only baseline (only MSG-09 & MSG-10).
  3. 'ast_syntax'    : Syntax-only AST checks without intra-procedural dataflow/taint tracking.
  4. 'full'          : Full AST + Intra-Procedural Dataflow & Symbol Taint Analysis (MedSegGuard).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .rules import RULES, Finding

MEDICAL_SPLIT_HINTS = (
    "slice", "slices", "mri", "ct", "scan", "img", "image", "images", "mask", "masks",
    "volume", "lesion", "tumor", "polyp", "fundus", "ultrasound", "xray", "dataset", "samples"
)
PATIENT_SAFE_HINTS = (
    "groupkfold", "stratifiedgroupkfold", "groupshufflesplit", "patient_id", "patient_ids",
    "subject_id", "subject_ids", "case_id", "case_ids", "groups=", "split_by_patient",
    "patient_split", "unique_patients"
)
SMOOTH_HINTS = ("eps", "epsilon", "smooth", "1e-", "1e-5", "1e-6", "1e-7", "1e-8", "clamp")
VAL_FUNC_HINTS = ("val", "valid", "validate", "eval", "evaluate", "test", "infer", "predict")
MASK_VAR_HINTS = ("mask", "label", "seg", "target", "gt", "y_true", "annot")
SEED_FUNCS = ("manual_seed", "manual_seed_all", "seed_everything", "set_seed")


def _make_finding(rule_id: str, file_path: str, line: int, evidence: str,
                  stage: str, custom_msg: Optional[str] = None) -> Finding:
    spec = RULES[rule_id]
    return Finding(
        rule_id=rule_id,
        file_path=str(file_path),
        line=max(1, int(line)),
        severity=spec.severity,
        pillar=spec.pillar,
        message=custom_msg or spec.name,
        evidence=evidence.strip()[:140],
        remediation=spec.remediation,
        analyzer_stage=stage,
    )


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, ast.Call):
        return _dotted_name(node.func)
    return ""


def _get_line(lines: List[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()
    return ""


def _expr_names(node: ast.AST) -> Set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _expr_contains_call(node: ast.AST, targets: Tuple[str, ...]) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            dn = _dotted_name(sub.func).lower()
            if any(t in dn for t in targets):
                return True
    return False


# =============================================================================
# BASELINE 1: Naive Lexical Regex Matcher (Weak Baseline for Week 8 Rigor)
# =============================================================================
def _analyze_regex(source: str, file_path: str) -> List[Finding]:
    findings: List[Finding] = []
    lines = source.splitlines()
    seen: Set[Tuple[str, int]] = set()

    def emit(rid: str, lineno: int):
        if (rid, lineno) not in seen:
            seen.add((rid, lineno))
            findings.append(_make_finding(rid, file_path, lineno, _get_line(lines, lineno), "Regex"))

    full_low = source.lower()
    for idx, line in enumerate(lines, 1):
        low = line.lower()
        if re.search(r"\b(train_test_split|random_split)\s*\(", low):
            emit("MSG-01", idx)
        if re.search(r"\bfit_transform\s*\(", low):
            emit("MSG-02", idx)
        if re.search(r"dataloader\s*\(.*shuffle\s*=\s*true", low) and any(k in low for k in ("val", "test")):
            emit("MSG-03", idx)
        if re.search(r"(bcewithlogitsloss|crossentropyloss)", low) and "sigmoid" in full_low:
            emit("MSG-04", idx)
        if re.search(r"def\s+(val|eval|test)\w*\s*\(", low) and "no_grad" not in full_low:
            emit("MSG-05", idx)
        if re.search(r"2\s*\*", low) and "/" in low and "dice" in full_low:
            emit("MSG-06", idx)
        if re.search(r"(resize|interpolate)\s*\(", low) and any(m in low for m in ("mask", "label", "seg")):
            emit("MSG-07", idx)
        if re.search(r"\btorch\.load\s*\(|\bpickle\.load\s*\(|\bjoblib\.load\s*\(", low):
            emit("MSG-09", idx)
        if re.search(r"(from_pretrained|torch\.hub\.load)\s*\(", low):
            emit("MSG-10", idx)
        if re.search(r"\+=\s*loss\b", low):
            emit("MSG-11", idx)

    if "backward()" in full_low and "manual_seed" not in full_low:
        emit("MSG-08", 1)
    if "backward()" in full_low and "cuda" in full_low and "autocast" not in full_low:
        emit("MSG-12", 1)

    return findings


# =============================================================================
# FULL AST + INTRA-PROCEDURAL DATAFLOW TAINT ENGINE (and Ablation Modes)
# =============================================================================
class MedSegASTAnalyzer:
    """Performs Python AST inspection + intra-procedural dataflow/taint analysis.

    Modes:
      - 'security_only': Bandit-style security rules only (MSG-09, MSG-10)
      - 'ast_syntax'   : Local AST patterns only (no variable/class taint propagation)
      - 'full'         : Full AST + intra-procedural dataflow & model-activation taint tracking
    """

    def __init__(self, source: str, file_path: str, mode: str = "full"):
        self.source = source
        self.lines = source.splitlines()
        self.file_path = file_path
        self.mode = mode
        self.tree = ast.parse(source)
        self.findings: List[Finding] = []
        self._dedup: Set[Tuple[str, int]] = set()

        # Module-level summaries built in Pass 1 (inter-class & global awareness)
        self.activated_model_classes: Set[str] = set()
        self.has_seed_pinning: bool = False
        self.has_cudnn_det: bool = False
        self.has_training_backward: bool = False
        self.has_cuda_usage: bool = False
        self.has_amp_autocast: bool = False
        self.has_sha256_check: bool = False
        self.first_backward_line: int = 1
        self.module_logit_losses: Set[str] = set()
        self.module_activated_models: Set[str] = set()

    def _emit(self, rule_id: str, lineno: int, msg: Optional[str] = None):
        if self.mode == "security_only" and rule_id not in ("MSG-09", "MSG-10"):
            return
        key = (rule_id, lineno)
        if key not in self._dedup:
            self._dedup.add(key)
            stage = {
                "security_only": "Security-AST",
                "ast_syntax": "AST-Syntax",
                "full": "AST+Dataflow",
            }[self.mode]
            self.findings.append(
                _make_finding(rule_id, self.file_path, lineno, _get_line(self.lines, lineno), stage, msg)
            )

    # ------------------------------------------------------------------
    # Pass 1: Collect Class-level forward() return activations & globals
    # ------------------------------------------------------------------
    def _pass1_module_summary(self):
        has_trainer_class = False
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ClassDef):
                self._inspect_model_class(node)
                base_str = " ".join(_dotted_name(b).lower() for b in node.bases)
                if (
                    "module" in base_str
                    or "loss" in node.name.lower()
                    or "sam" in node.name.lower()
                    or "tam" in node.name.lower()
                ):
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            self.nn_module_method_nodes.add(id(item))
                if any(k in node.name.lower() for k in ("trainer", "engine", "runner", "solver", "fitter", "finder")):
                    has_trainer_class = True
            elif isinstance(node, ast.Call):
                dn = _dotted_name(node.func).lower()
                if any(s in dn for s in SEED_FUNCS):
                    self.has_seed_pinning = True
                if dn.endswith(".backward") or dn == "backward":
                    self.has_training_backward = True
                    if self.first_backward_line == 1:
                        self.first_backward_line = node.lineno
                if "autocast" in dn or "scale_loss" in dn or "gradscaler" in dn:
                    self.has_amp_autocast = True
                if "sha256" in dn or "verify_checksum" in dn or "check_hash" in dn:
                    self.has_sha256_check = True
                if dn.endswith(".cuda") or dn == "cuda":
                    self.has_cuda_usage = True
                # Check `.to("cuda")` or `device="cuda"`
                for a in node.args:
                    if isinstance(a, ast.Constant) and isinstance(a.value, str) and "cuda" in a.value.lower():
                        self.has_cuda_usage = True
                for kw in node.keywords:
                    if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str) and "cuda" in kw.value.value.lower():
                        self.has_cuda_usage = True
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    tname = _dotted_name(tgt).lower()
                    if "cudnn.deterministic" in tname:
                        self.has_cudnn_det = True

        fname_base = Path(self.file_path).name.lower()
        is_helper_filename = any(
            k in fname_base for k in ("trainer", "engine", "training_utils", "train_utils", "solver", "lr_finder")
        )
        if not self.has_entrypoint_main and (has_trainer_class or is_helper_filename):
            self.is_library_trainer_module = True

    def _inspect_model_class(self, cls: ast.ClassDef):
        """Detect nn.Module subclasses whose forward() returns sigmoid/softmax probabilities."""
        act_attrs: Set[str] = set()
        for item in cls.body:
            if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                for sub in ast.walk(item):
                    if isinstance(sub, ast.Assign) and isinstance(sub.value, ast.Call):
                        cd = _dotted_name(sub.value.func).lower()
                        if any(k in cd for k in ("nn.sigmoid", "sigmoid", "nn.softmax", "softmax")):
                            for tgt in sub.targets:
                                if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                                    act_attrs.add(tgt.attr)
                        # Check nn.Sequential ending in Sigmoid/Softmax
                        if "sequential" in cd and sub.value.args:
                            last_arg = sub.value.args[-1]
                            if isinstance(last_arg, ast.Call):
                                ld = _dotted_name(last_arg.func).lower()
                                if any(k in ld for k in ("sigmoid", "softmax")):
                                    for tgt in sub.targets:
                                        if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == "self":
                                            act_attrs.add(tgt.attr)
            elif isinstance(item, ast.FunctionDef) and item.name == "forward":
                act_vars: Set[str] = set()
                for stmt in ast.walk(item):
                    if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
                        cd = _dotted_name(stmt.value.func).lower()
                        is_act = any(k in cd for k in ("sigmoid", "softmax"))
                        if not is_act and isinstance(stmt.value.func, ast.Attribute):
                            if isinstance(stmt.value.func.value, ast.Name) and stmt.value.func.value.id == "self":
                                if stmt.value.func.attr in act_attrs:
                                    is_act = True
                        if is_act:
                            for tgt in stmt.targets:
                                if isinstance(tgt, ast.Name):
                                    act_vars.add(tgt.id)
                    elif isinstance(stmt, ast.Return) and stmt.value is not None:
                        ret = stmt.value
                        if isinstance(ret, ast.Name) and ret.id in act_vars:
                            self.activated_model_classes.add(cls.name)
                        elif isinstance(ret, ast.Call):
                            cd = _dotted_name(ret.func).lower()
                            if any(k in cd for k in ("sigmoid", "softmax")):
                                self.activated_model_classes.add(cls.name)
                            elif isinstance(ret.func, ast.Attribute) and isinstance(ret.func.value, ast.Name) and ret.func.value.id == "self":
                                if ret.func.attr in act_attrs:
                                    self.activated_model_classes.add(cls.name)

    # ------------------------------------------------------------------
    # Pass 2: Analyze Each Function / Module Block with Dataflow Tracking
    # ------------------------------------------------------------------
    def run(self) -> List[Finding]:
        # Track which functions are nn.Module methods (used for MSG-11 Loss.forward & MSG-07 SAM logit hardening)
        self.nn_module_method_nodes: Set[int] = set()
        self.has_entrypoint_main = (
            '__main__' in self.source
            or 'argparse' in self.source
            or 'ArgumentParser' in self.source
            or 'def main(' in self.source
        )
        self.is_library_trainer_module = False
        self._pass1_module_summary()

        # Analyze top-level module statements as one block
        self._analyze_block(self.tree.body, func_name="<module>", is_eval_func=False)

        # Analyze all function/method definitions
        for node in ast.walk(self.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fname_low = node.name.lower()
                fn_src_low = ast.unparse(node).lower()
                # Exclude training functions (e.g., train_and_eval) from pure eval MSG-05 check
                is_train_func = "train" in fname_low or ".backward(" in fn_src_low
                # v1.1 wild hardening (FP-5): skip private helper methods (_mirror_predict, _validate)
                # whose caller manages model.eval()/torch.inference_mode(), and inline shape smoke tests.
                is_private_helper = node.name.startswith("_")
                arg_names_low = " ".join(a.arg.lower() for a in node.args.args)
                has_loop_or_loader = (
                    any(isinstance(sub, (ast.For, ast.AsyncFor, ast.While)) for sub in ast.walk(node))
                    or any(k in arg_names_low for k in ("loader", "data", "dataset", "batch", "iter", "path"))
                )
                is_smoke_test = fname_low.startswith("test_") and not has_loop_or_loader
                is_eval = (
                    (not is_train_func)
                    and (not is_private_helper)
                    and (not is_smoke_test)
                    and any(
                        fname_low == h or fname_low.startswith(h + "_") or fname_low.endswith("_" + h)
                        for h in VAL_FUNC_HINTS
                    )
                )
                in_nn_mod = id(node) in self.nn_module_method_nodes
                self._analyze_block(
                    node.body,
                    func_name=node.name,
                    is_eval_func=is_eval,
                    func_node=node,
                    in_nn_module=in_nn_mod,
                )

        # Module-level training checks (MSG-08, MSG-12)
        if self.has_training_backward:
            # v1.1 wild hardening (FP-6): library trainer classes/utils (no __main__/argparse,
            # defining a Trainer class or helper module filename) delegate seeding to CLI entrypoints.
            if not self.has_seed_pinning and not self.is_library_trainer_module:
                self._emit(
                    "MSG-08",
                    self.first_backward_line,
                    "Training pipeline lacks deterministic seed pinning (torch.manual_seed).",
                )
            if self.has_cuda_usage and not self.has_amp_autocast:
                self._emit(
                    "MSG-12",
                    self.first_backward_line,
                    "CUDA backward loop runs in FP32 without torch.amp.autocast mixed precision.",
                )

        return sorted(self.findings, key=lambda f: (f.line, f.rule_id))

    def _analyze_block(self, stmts: List[ast.stmt], func_name: str, is_eval_func: bool,
                       func_node: Optional[ast.AST] = None, in_nn_module: bool = False):
        # Intra-procedural taint sets (used in 'full' mode; empty/local in 'ast_syntax' mode)
        logit_loss_vars: Set[str] = set(self.module_logit_losses) if self.mode == "full" else set()
        activated_model_vars: Set[str] = set(self.module_activated_models) if self.mode == "full" else set()
        activated_tensor_vars: Set[str] = set()
        loss_tensor_vars: Set[str] = set()
        unsplit_fitted_vars: Dict[str, int] = {}      # array_var -> lineno where fit_transform/global norm happened
        split_done_vars: Set[str] = set()             # vars created AFTER a split
        scaler_fitted_before_split: Dict[str, int] = {}  # scaler_var -> lineno
        bad_mask_transforms: Set[str] = set()         # transform var using bilinear Resize
        smoothed_denom_vars: Set[str] = set()         # vars holding `+ eps` / `+ 1e-5` / `+ 1.0`

        # Track eval/no_grad inside validation functions
        saw_model_eval = False
        saw_no_grad = False
        eval_forward_line: Optional[int] = None
        eval_func_has_model_call = False
        has_decorator_no_grad = False
        if isinstance(func_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in func_node.decorator_list:
                if any(k in _dotted_name(dec).lower() for k in ("no_grad", "inference_mode")):
                    has_decorator_no_grad = True
                    saw_no_grad = True

        # Check whether the whole block/file already uses patient-level grouping
        block_src_low = ast.unparse(func_node).lower() if func_node is not None else self.source.lower()
        has_patient_grouping_in_scope = any(h in block_src_low for h in PATIENT_SAFE_HINTS)
        # v1.1 wild hardening (FP-4): detect explicit zero-denominator guard or post-div NaN sanitization
        has_zero_div_guard_in_fn = bool(
            re.search(r"(==\s*0\b|count_nonzero\([^)]+\)\s*==\s*0|np\.where\(|if\s+not\s+\w+\.sum|isnan\(|nan_to_num\()", block_src_low)
        )
        # v1.1 wild hardening (FP-2): Loss module forward/helper that returns the summed loss tensor for backprop
        is_loss_module_forward = (
            (in_nn_module and func_name in ("forward", "_dice_loss", "compute_loss", "reduce_loss"))
            or (
                any(k in func_name.lower() for k in ("loss", "criterion"))
                and ".backward(" not in block_src_low
            )
            or (
                isinstance(func_node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and func_name == "forward"
                and ".backward(" not in block_src_low
            )
        )
        # v1.1 wild hardening (FP-3): SAM/MedSAM continuous logit mask post-processing context
        is_sam_logit_upsample_ctx = (
            in_nn_module
            or any(k in func_name.lower() for k in ("postprocess", "mask_postprocessing", "forward"))
            or any(k in self.file_path.lower() for k in ("segment_anything", "sam.py", "efficienttam", "onnx.py"))
        )

        def visit_stmt_list(stmt_list: List[ast.stmt], in_no_grad: bool = False, in_loop: bool = False,
                            loop_assigned_vars: Optional[Set[str]] = None):
            nonlocal saw_model_eval, saw_no_grad, eval_forward_line, eval_func_has_model_call
            local_loop_assigned = loop_assigned_vars if loop_assigned_vars is not None else set()

            for stmt in stmt_list:
                # --- Context Managers (`with torch.no_grad():`, MONAI `with eval_mode(model):`) ---
                if isinstance(stmt, ast.With):
                    enters_ng = in_no_grad
                    for item in stmt.items:
                        ctx_name = _dotted_name(item.context_expr).lower()
                        if any(k in ctx_name for k in ("no_grad", "inference_mode")):
                            enters_ng = True
                            saw_no_grad = True
                        if "eval_mode" in ctx_name:
                            saw_model_eval = True
                    visit_stmt_list(stmt.body, in_no_grad=enters_ng, in_loop=in_loop,
                                    loop_assigned_vars=local_loop_assigned)
                    continue

                # --- Loops & Conditionals (preserve order & context) ---
                if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                    visit_stmt_list(stmt.body, in_no_grad=in_no_grad, in_loop=True,
                                    loop_assigned_vars=set())
                    if stmt.orelse:
                        visit_stmt_list(stmt.orelse, in_no_grad=in_no_grad, in_loop=in_loop,
                                        loop_assigned_vars=local_loop_assigned)
                    continue
                if isinstance(stmt, ast.If):
                    visit_stmt_list(stmt.body, in_no_grad=in_no_grad, in_loop=in_loop,
                                    loop_assigned_vars=local_loop_assigned)
                    if stmt.orelse:
                        visit_stmt_list(stmt.orelse, in_no_grad=in_no_grad, in_loop=in_loop,
                                        loop_assigned_vars=local_loop_assigned)
                    continue
                if isinstance(stmt, ast.Try):
                    visit_stmt_list(stmt.body, in_no_grad=in_no_grad, in_loop=in_loop,
                                    loop_assigned_vars=local_loop_assigned)
                    for h in stmt.handlers:
                        visit_stmt_list(h.body, in_no_grad=in_no_grad, in_loop=in_loop,
                                        loop_assigned_vars=local_loop_assigned)
                    visit_stmt_list(stmt.finalbody, in_no_grad=in_no_grad, in_loop=in_loop,
                                    loop_assigned_vars=local_loop_assigned)
                    continue

                # --- Assignments: update dataflow taint state ---
                if isinstance(stmt, ast.Assign):
                    target_names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
                    if in_loop:
                        local_loop_assigned.update(target_names)
                    # Also unpack tuple targets: X_train, X_val = train_test_split(...)
                    tuple_targets: List[str] = []
                    for t in stmt.targets:
                        if isinstance(t, (ast.Tuple, ast.List)):
                            for elt in t.elts:
                                if isinstance(elt, ast.Name):
                                    tuple_targets.append(elt.id)

                    val = stmt.value
                    # Inspect calls inside RHS (for tuple unpack `img, mask = f(), g()`, bind each target to its own element)
                    if (
                        len(stmt.targets) == 1
                        and isinstance(stmt.targets[0], (ast.Tuple, ast.List))
                        and isinstance(val, (ast.Tuple, ast.List))
                        and len(stmt.targets[0].elts) == len(val.elts)
                    ):
                        for t_elt, v_elt in zip(stmt.targets[0].elts, val.elts):
                            t_list = [t_elt.id] if isinstance(t_elt, ast.Name) else []
                            self._check_calls_in_expr(
                                v_elt, stmt.lineno, logit_loss_vars, activated_model_vars,
                                activated_tensor_vars, loss_tensor_vars, unsplit_fitted_vars,
                                split_done_vars, scaler_fitted_before_split, bad_mask_transforms,
                                has_patient_grouping_in_scope, is_eval_func, in_no_grad,
                                t_list, is_sam_logit_upsample_ctx
                            )
                    else:
                        self._check_calls_in_expr(
                            val, stmt.lineno, logit_loss_vars, activated_model_vars,
                            activated_tensor_vars, loss_tensor_vars, unsplit_fitted_vars,
                            split_done_vars, scaler_fitted_before_split, bad_mask_transforms,
                            has_patient_grouping_in_scope, is_eval_func, in_no_grad,
                            target_names + tuple_targets, is_sam_logit_upsample_ctx
                        )

                    # Propagate taint in 'full' mode
                    if self.mode == "full":
                        if isinstance(val, ast.Call):
                            dn = _dotted_name(val.func)
                            dn_low = dn.lower()
                            # 1. Logit-based loss constructor
                            if any(k in dn_low for k in ("bcewithlogitsloss", "crossentropyloss")):
                                for tn in target_names:
                                    logit_loss_vars.add(tn)
                                    if func_name == "<module>":
                                        self.module_logit_losses.add(tn)
                            # 2. Activated model instantiation
                            cls_base = dn.split(".")[-1]
                            if cls_base in self.activated_model_classes:
                                for tn in target_names:
                                    activated_model_vars.add(tn)
                                    if func_name == "<module>":
                                        self.module_activated_models.add(tn)
                            # 3. Tensor produced by sigmoid/softmax or activated model
                            if any(k in dn_low for k in ("sigmoid", "softmax")) or (
                                isinstance(val.func, ast.Name) and val.func.id in activated_model_vars
                            ):
                                for tn in target_names:
                                    activated_tensor_vars.add(tn)
                            else:
                                # Reassignment clears activation taint if overwritten cleanly
                                for tn in target_names:
                                    activated_tensor_vars.discard(tn)
                            # 4. Loss tensor created by criterion(...) or *_loss(...)
                            if (
                                (isinstance(val.func, ast.Name) and (val.func.id in logit_loss_vars or "loss" in val.func.id.lower() or "criterion" in val.func.id.lower()))
                                or any(k in dn_low for k in ("binary_cross_entropy", "cross_entropy", "dice_loss", "focal_loss", "mse_loss"))
                            ):
                                if not any(k in dn_low for k in (".item", ".detach")):
                                    for tn in target_names:
                                        loss_tensor_vars.add(tn)
                            # 5. Pre-split fit_transform tracking
                            if dn_low.endswith(".fit_transform") or dn_low == "fit_transform":
                                arg_names = _expr_names(val.args[0]) if val.args else set()
                                if not (arg_names & split_done_vars) and not any("train" in n.lower() for n in arg_names):
                                    for tn in target_names:
                                        unsplit_fitted_vars[tn] = stmt.lineno
                                    for an in arg_names:
                                        unsplit_fitted_vars[an] = stmt.lineno
                            if dn_low.endswith(".fit") and val.args:
                                arg_names = _expr_names(val.args[0])
                                if not (arg_names & split_done_vars) and not any("train" in n.lower() for n in arg_names):
                                    if isinstance(val.func, ast.Attribute) and isinstance(val.func.value, ast.Name):
                                        scaler_fitted_before_split[val.func.value.id] = stmt.lineno
                            # 6. Post-split outputs (check both direct call and nested calls like next(gkf.split(...)))
                            for sub_call in ast.walk(val):
                                if not isinstance(sub_call, ast.Call):
                                    continue
                                sdn = _dotted_name(sub_call.func).lower()
                                if any(k in sdn for k in ("train_test_split", "random_split", "groupkfold", "groupshufflesplit")) or sdn.endswith(".split"):
                                    for tn in target_names + tuple_targets:
                                        split_done_vars.add(tn)
                                    for arg in sub_call.args:
                                        for an in _expr_names(arg):
                                            if an in unsplit_fitted_vars:
                                                self._emit(
                                                    "MSG-02",
                                                    unsplit_fitted_vars[an],
                                                    f"Array '{an}' was normalized/fit_transformed on full data before split at line {stmt.lineno}.",
                                                )
                            # 7. Transform pipeline using bilinear Resize
                            if "resize" in dn_low or "compose" in dn_low:
                                src_seg = ast.unparse(val).lower()
                                if "resize(" in src_seg and "nearest" not in src_seg:
                                    for tn in target_names:
                                        bad_mask_transforms.add(tn)
                        # Global array normalization via `(X - X.mean()) / X.std()` before split
                        elif isinstance(val, ast.BinOp):
                            v_src = ast.unparse(val).lower()
                            if (".mean(" in v_src or "np.mean(" in v_src) and (".std(" in v_src or "np.std(" in v_src):
                                rnames = _expr_names(val)
                                if not (rnames & split_done_vars) and not any("train" in n.lower() for n in rnames):
                                    for tn in target_names:
                                        unsplit_fitted_vars[tn] = stmt.lineno
                                    for rn in rnames:
                                        unsplit_fitted_vars[rn] = stmt.lineno
                            # Track smoothed denominator variables (`den = o.sum() + t.sum() + eps`)
                            if any(h in v_src for h in SMOOTH_HINTS) or re.search(r"(\+\s*(1(\.0+)?|0\.0*1)|(1(\.0+)?|0\.0*1)\s*\+)", v_src):
                                for tn in target_names:
                                    smoothed_denom_vars.add(tn)

                        # Check Dice/IoU division without smoothing (MSG-06)
                        if isinstance(val, ast.BinOp) and isinstance(val.op, ast.Div):
                            self._check_dice_division(
                                val, stmt.lineno, target_names, func_name, has_zero_div_guard_in_fn, smoothed_denom_vars
                            )

                    elif self.mode == "ast_syntax":
                        # Syntax-only ablation checks local Div for MSG-06
                        if isinstance(val, ast.BinOp) and isinstance(val.op, ast.Div):
                            self._check_dice_division(val, stmt.lineno, target_names, func_name, False, set())

                    # Eval forward detection inside validation functions
                    if is_eval_func and isinstance(val, ast.Call):
                        if self._is_model_forward_call(val):
                            eval_func_has_model_call = True
                            if eval_forward_line is None:
                                eval_forward_line = stmt.lineno

                # --- Augmented Assignment (`total_loss += loss` / `summ += 1e-5`) -> MSG-11 & MSG-06 ---
                elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.op, ast.Add):
                    if self.mode == "full" and isinstance(stmt.target, ast.Name):
                        aug_rhs = ast.unparse(stmt.value).lower()
                        if any(h in aug_rhs for h in SMOOTH_HINTS) or re.search(r"^(1(\.0+)?|0\.0*1)$", aug_rhs.strip()):
                            smoothed_denom_vars.add(stmt.target.id)
                    self._check_loss_accumulation(
                        stmt, loss_tensor_vars, is_loss_module_forward, local_loop_assigned
                    )

                # --- Return statement checks (Dice + nested calls like return torch.load(...)) ---
                elif isinstance(stmt, ast.Return) and stmt.value is not None:
                    if isinstance(stmt.value, ast.BinOp) and isinstance(stmt.value.op, ast.Div):
                        self._check_dice_division(
                            stmt.value, stmt.lineno, [], func_name, has_zero_div_guard_in_fn, smoothed_denom_vars
                        )
                    self._check_calls_in_expr(
                        stmt.value, stmt.lineno, logit_loss_vars, activated_model_vars,
                        activated_tensor_vars, loss_tensor_vars, unsplit_fitted_vars,
                        split_done_vars, scaler_fitted_before_split, bad_mask_transforms,
                        has_patient_grouping_in_scope, is_eval_func, in_no_grad, [], is_sam_logit_upsample_ctx
                    )

                # --- Bare Expression Statements (`model.eval()`, `scaler.fit(X)`, `torch.load(...)`) ---
                elif isinstance(stmt, ast.Expr):
                    val = stmt.value
                    if isinstance(val, ast.Call):
                        dn_low = _dotted_name(val.func).lower()
                        if dn_low.endswith(".eval"):
                            saw_model_eval = True
                        if self.mode == "full" and dn_low.endswith(".fit") and val.args:
                            arg_names = _expr_names(val.args[0])
                            if not (arg_names & split_done_vars) and not any("train" in n.lower() for n in arg_names):
                                for an in arg_names:
                                    unsplit_fitted_vars[an] = stmt.lineno
                                if isinstance(val.func, ast.Attribute) and isinstance(val.func.value, ast.Name):
                                    scaler_fitted_before_split[val.func.value.id] = stmt.lineno
                        if is_eval_func and self._is_model_forward_call(val):
                            eval_func_has_model_call = True
                            if eval_forward_line is None:
                                eval_forward_line = stmt.lineno

                    self._check_calls_in_expr(
                        val, stmt.lineno, logit_loss_vars, activated_model_vars,
                        activated_tensor_vars, loss_tensor_vars, unsplit_fitted_vars,
                        split_done_vars, scaler_fitted_before_split, bad_mask_transforms,
                        has_patient_grouping_in_scope, is_eval_func, in_no_grad, [], is_sam_logit_upsample_ctx
                    )

        visit_stmt_list(stmts, in_no_grad=has_decorator_no_grad)

        # MSG-05: Validation/eval function ran model forward without model.eval() or torch.no_grad()
        if is_eval_func and eval_func_has_model_call:
            if not (saw_model_eval and saw_no_grad):
                missing = []
                if not saw_model_eval:
                    missing.append("model.eval()")
                if not saw_no_grad:
                    missing.append("torch.no_grad()")
                self._emit(
                    "MSG-05",
                    eval_forward_line or (func_node.lineno if func_node else 1),
                    f"Evaluation function '{func_name}' omits {' and '.join(missing)}.",
                )

    def _is_model_forward_call(self, call: ast.Call) -> bool:
        dn = _dotted_name(call.func).lower()
        base = dn.split(".")[-1]
        return base in ("model", "net", "network", "unet", "seg_model", "segmenter", "backbone")

    def _check_dice_division(
        self, div: ast.BinOp, lineno: int, target_names: List[str], func_name: str,
        has_zero_guard: bool = False, smoothed_denom_vars: Optional[Set[str]] = None
    ):
        expr_str = ast.unparse(div).lower()
        denom_str = ast.unparse(div.right).lower()
        # v1.1 wild hardening (FP-4): exclude epoch/batch averaging (/ len(...), / ntotal, / numel, / n_batches)
        if self.mode == "full":
            if re.search(r"\b(len\(|numel|ntotal|n_total|n_batches|num_batches|batch_size|n_samples|count)\b", denom_str):
                return
            if has_zero_guard:
                return
            if smoothed_denom_vars and (_expr_names(div.right) & smoothed_denom_vars):
                return
        is_dice_context = (
            any(k in func_name.lower() for k in ("dice", "iou", "jaccard", "f1"))
            or any(any(k in t.lower() for k in ("dice", "iou", "jaccard")) for t in target_names)
            or ("2 *" in expr_str and ".sum(" in expr_str)
        )
        if not is_dice_context:
            return
        has_smooth = any(h in denom_str for h in SMOOTH_HINTS)
        # Also detect `+ 1` / `+ 1.0` OR `1.0 +` smoothing on either side of addition
        if re.search(r"(\+\s*(1(\.0+)?|0\.0*1)|(1(\.0+)?|0\.0*1)\s*\+)", denom_str):
            has_smooth = True
        if not has_smooth:
            self._emit(
                "MSG-06",
                lineno,
                "Dice/IoU denominator lacks epsilon/smooth guard; produces NaN on empty clinical masks.",
            )

    def _check_loss_accumulation(
        self,
        stmt: ast.AugAssign,
        loss_tensor_vars: Set[str],
        is_loss_module_forward: bool = False,
        loop_assigned_vars: Optional[Set[str]] = None,
    ):
        tgt_name = _dotted_name(stmt.target)
        tgt_low = tgt_name.lower()
        val_str = ast.unparse(stmt.value).lower()
        # Safe if .item(), .detach(), or float() is applied
        if any(s in val_str for s in (".item()", ".detach()", "float(")):
            return
        if self.mode == "full":
            # v1.1 wild hardening (FP-2): skip differentiable loss aggregation inside Loss(nn.Module).forward()
            # and skip intra-iteration loss combination (e.g., `loss = l1(); loss += l2(); loss.backward()`)
            if is_loss_module_forward:
                return
            if loop_assigned_vars and tgt_name in loop_assigned_vars:
                return
            rhs_names = _expr_names(stmt.value)
            if (rhs_names & loss_tensor_vars) or (
                isinstance(stmt.value, ast.Name) and "loss" in stmt.value.id.lower() and "loss" in tgt_low
            ):
                self._emit(
                    "MSG-11",
                    stmt.lineno,
                    f"Attached loss tensor accumulated into '{tgt_name}' without .item()/.detach().",
                )
        elif self.mode == "ast_syntax":
            # Syntax-only checks exact `+= loss` variable name
            if isinstance(stmt.value, ast.Name) and stmt.value.id == "loss":
                self._emit("MSG-11", stmt.lineno)

    def _check_calls_in_expr(
        self,
        expr: ast.AST,
        lineno: int,
        logit_loss_vars: Set[str],
        activated_model_vars: Set[str],
        activated_tensor_vars: Set[str],
        loss_tensor_vars: Set[str],
        unsplit_fitted_vars: Dict[str, int],
        split_done_vars: Set[str],
        scaler_fitted_before_split: Dict[str, int],
        bad_mask_transforms: Set[str],
        has_patient_grouping_in_scope: bool,
        is_eval_func: bool,
        in_no_grad: bool,
        assigned_targets: List[str],
        is_sam_logit_upsample_ctx: bool = False,
    ):
        for node in ast.walk(expr):
            if not isinstance(node, ast.Call):
                continue
            dn = _dotted_name(node.func)
            dn_low = dn.lower()
            call_line = getattr(node, "lineno", lineno)
            call_src = ast.unparse(node).lower()

            # --- MSG-01: Patient-Level Slice Split Leakage ---
            if dn_low.endswith("train_test_split") or dn_low.endswith("random_split"):
                if not has_patient_grouping_in_scope:
                    # Check if arguments look like medical slices/images or if we are in medical pipeline
                    arg_names_low = " ".join(_expr_names(node)).lower()
                    is_med = any(h in arg_names_low or h in self.source.lower() for h in MEDICAL_SPLIT_HINTS)
                    if is_med:
                        self._emit(
                            "MSG-01",
                            call_line,
                            f"{dn}() splits samples randomly without patient-ID grouping (GroupKFold/patient_id).",
                        )

            # --- MSG-02 (Syntax-only fallback when dataflow disabled) ---
            if self.mode == "ast_syntax":
                if dn_low.endswith(".fit_transform"):
                    arg_low = " ".join(_expr_names(node.args[0])).lower() if node.args else ""
                    if "train" not in arg_low:
                        self._emit("MSG-02", call_line)

            # --- MSG-03: Validation/Test DataLoader with shuffle=True or train transforms ---
            if dn_low.endswith("dataloader"):
                tgt_low = " ".join(assigned_targets).lower()
                arg0_low = ast.unparse(node.args[0]).lower() if node.args else ""
                is_val_loader = any(k in tgt_low or k in arg0_low for k in ("val", "test", "eval"))
                if is_val_loader:
                    for kw in node.keywords:
                        if kw.arg == "shuffle" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                            self._emit(
                                "MSG-03",
                                call_line,
                                "Validation/test DataLoader sets shuffle=True, breaking deterministic slice ordering.",
                            )

            # Also catch random augmentations applied directly inside val/test dataset transforms
            if any(k in dn_low for k in ("randomhorizontalflip", "randomverticalflip", "randomrotation", "randomaffine", "colorjitter")):
                tgt_low = " ".join(assigned_targets).lower()
                if is_eval_func or any(k in tgt_low for k in ("val", "test", "eval")):
                    self._emit(
                        "MSG-03",
                        call_line,
                        f"Stochastic augmentation {dn}() applied in validation/test pipeline.",
                    )

            # --- MSG-04: Double-Sigmoid / Logit-Loss Mismatch ---
            is_logit_loss_call = (
                any(k in dn_low for k in ("binary_cross_entropy_with_logits", "f.cross_entropy", "functional.cross_entropy"))
                or (isinstance(node.func, ast.Name) and node.func.id in logit_loss_vars)
            )
            if is_logit_loss_call and node.args:
                pred_arg = node.args[0]
                if _expr_contains_call(pred_arg, ("sigmoid", "softmax")):
                    self._emit(
                        "MSG-04",
                        call_line,
                        f"Activated tensor passed directly into logit loss '{dn}'.",
                    )
                elif self.mode == "full":
                    # Intra-procedural dataflow: check tainted variable or activated model output
                    if isinstance(pred_arg, ast.Name) and pred_arg.id in activated_tensor_vars:
                        self._emit(
                            "MSG-04",
                            call_line,
                            f"Variable '{pred_arg.id}' carries sigmoid/softmax activation into logit loss '{dn}'.",
                        )
                    elif isinstance(pred_arg, ast.Call) and isinstance(pred_arg.func, ast.Name) and pred_arg.func.id in activated_model_vars:
                        self._emit(
                            "MSG-04",
                            call_line,
                            f"Model '{pred_arg.func.id}' returns activated probabilities into logit loss '{dn}'.",
                        )

            # --- MSG-07: Bilinear Interpolation on Segmentation Masks ---
            if dn_low.endswith(".interpolate") or dn_low == "interpolate":
                arg0_names = _expr_names(node.args[0]) if node.args else set()
                is_mask = any(any(m in n.lower() for m in MASK_VAR_HINTS) for n in arg0_names)
                if is_mask:
                    mode_val = None
                    for kw in node.keywords:
                        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
                            mode_val = str(kw.value.value).lower()
                    # v1.1 wild hardening (FP-3): exclude continuous logit upsampling in SAM/nn.Module
                    # and immediately re-binarized binary mask expressions (`F.interpolate(...) > 0.5`)
                    expr_src_low = ast.unparse(expr).lower()
                    is_rebinarized = bool(re.search(r"(>|>=)\s*0(\.\d+)?", expr_src_low))
                    is_logit_mask_var = any(
                        any(k in n.lower() for k in ("low_res", "high_res", "logit", "prob", "pred"))
                        for n in arg0_names
                    )
                    if mode_val in ("bilinear", "bicubic", "trilinear"):
                        if not (self.mode == "full" and (is_sam_logit_upsample_ctx or is_rebinarized or is_logit_mask_var)):
                            self._emit(
                                "MSG-07",
                                call_line,
                                f"F.interpolate(..., mode='{mode_val}') corrupts discrete segmentation mask labels.",
                            )
            # torchvision Resize transform applied to mask variable
            if self.mode == "full" and isinstance(node.func, ast.Name) and node.func.id in bad_mask_transforms:
                if node.args:
                    arg0_names = _expr_names(node.args[0])
                    if any(any(m in n.lower() for m in MASK_VAR_HINTS) for n in arg0_names):
                        self._emit(
                            "MSG-07",
                            call_line,
                            f"Transform '{node.func.id}' uses default bilinear Resize on mask '{ast.unparse(node.args[0])}'.",
                        )
            if dn_low.endswith("resize") and any(any(m in t.lower() for m in MASK_VAR_HINTS) for t in assigned_targets):
                if "nearest" not in call_src:
                    self._emit(
                        "MSG-07",
                        call_line,
                        "Mask Resize transform omits InterpolationMode.NEAREST.",
                    )

            # --- MSG-09: Unsafe Deserialization (torch.load / pickle / joblib) ---
            if dn_low == "torch.load":
                safe_wo = False
                for kw in node.keywords:
                    if kw.arg == "weights_only" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        safe_wo = True
                if not safe_wo:
                    self._emit(
                        "MSG-09",
                        call_line,
                        "torch.load() called without weights_only=True (CWE-502 pickle RCE risk).",
                    )
            elif dn_low in ("pickle.load", "pickle.loads", "joblib.load", "dill.load", "cloudpickle.load"):
                self._emit(
                    "MSG-09",
                    call_line,
                    f"Unsafe deserialization via {dn}() enables arbitrary code execution (CWE-502).",
                )

            # --- MSG-10: Unpinned Remote Weight Download ---
            # v1.1 wild hardening (FP-1): exclude local tensor init `nn.Embedding.from_pretrained(tensor)`
            if (dn_low.endswith(".from_pretrained") and "embedding." not in dn_low) or dn_low == "torch.hub.load":
                has_revision = any(
                    kw.arg in ("revision", "commit", "tag")
                    and isinstance(kw.value, ast.Constant)
                    and isinstance(kw.value.value, str)
                    and len(kw.value.value) >= 7
                    and kw.value.value.lower() not in ("main", "master", "latest")
                    for kw in node.keywords
                )
                # Also allow local directory paths (e.g., "./checkpoints/...")
                first_is_local = (
                    bool(node.args)
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                    and (node.args[0].value.startswith("./") or node.args[0].value.startswith("/") or node.args[0].value.endswith(".pt"))
                )
                if not has_revision and not first_is_local and not self.has_sha256_check:
                    self._emit(
                        "MSG-10",
                        call_line,
                        f"Remote model load via {dn}() lacks immutable commit revision pinning or SHA-256 verification.",
                    )


def analyze_source(source: str, file_path: str = "<memory>", mode: str = "full") -> List[Finding]:
    """Analyze Python source code in one of 4 modes: regex | security_only | ast_syntax | full."""
    if mode == "regex":
        return _analyze_regex(source, file_path)
    try:
        analyzer = MedSegASTAnalyzer(source, file_path, mode=mode)
        return analyzer.run()
    except SyntaxError:
        return []


def analyze_file(path: Path | str, mode: str = "full") -> List[Finding]:
    p = Path(path)
    src = p.read_text(encoding="utf-8", errors="ignore")
    return analyze_source(src, str(p), mode=mode)


def analyze_directory(root: Path | str, mode: str = "full") -> Dict[str, List[Finding]]:
    root_p = Path(root)
    results: Dict[str, List[Finding]] = {}
    for py_file in sorted(root_p.rglob("*.py")):
        if "__pycache__" in py_file.parts:
            continue
        results[str(py_file)] = analyze_file(py_file, mode=mode)
    return results
