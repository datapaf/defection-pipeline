from __future__ import annotations

"""Go parser/AST comparison backed by the standard-library go/parser package."""

import hashlib
import json
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict

from defection_agents.execution import ExecutionRunner, _prepare_go_source


_HELPER = r'''package main
import (
  "encoding/json"
  "fmt"
  "go/ast"
  "go/parser"
  "go/token"
  "os"
)
type Stats struct { ParseError string `json:"parse_error"`; Nodes map[string]int `json:"nodes"`; Operators map[string]int `json:"operators"`; Functions []string `json:"functions"`; Calls map[string]int `json:"calls"` }
func inspect(path string) Stats {
  out := Stats{Nodes: map[string]int{}, Operators: map[string]int{}, Functions: []string{}, Calls: map[string]int{}}
  file, err := parser.ParseFile(token.NewFileSet(), path, nil, parser.AllErrors)
  if err != nil { out.ParseError = err.Error() }
  if file == nil { return out }
  ast.Inspect(file, func(node ast.Node) bool {
    if node == nil { return true }
    out.Nodes[fmt.Sprintf("%T", node)]++
    switch item := node.(type) {
    case *ast.FuncDecl: out.Functions = append(out.Functions, item.Name.Name)
    case *ast.BinaryExpr: out.Operators[item.Op.String()]++
    case *ast.UnaryExpr: out.Operators[item.Op.String()]++
    case *ast.IncDecStmt: out.Operators[item.Tok.String()]++
    case *ast.CallExpr:
      switch fun := item.Fun.(type) {
      case *ast.Ident: out.Calls[fun.Name]++
      case *ast.SelectorExpr: out.Calls[fun.Sel.Name]++
      }
    }
    return true
  })
  return out
}
func main() { encoded, _ := json.Marshal(map[string]Stats{"reference": inspect(os.Args[1]), "candidate": inspect(os.Args[2])}); fmt.Println(string(encoded)) }
'''


class GoAstAnalyzer:
    def __init__(self, execution_runner: ExecutionRunner):
        self.execution_runner = execution_runner
        digest = hashlib.sha256(_HELPER.encode()).hexdigest()[:12]
        self.directory = execution_runner.workspace / f"go_ast_analyzer_{digest}"
        self.binary = self.directory / "go_ast_analyzer"
        self._lock = threading.RLock()

    def analyze(self, reference: str, candidate: str) -> Dict[str, Any]:
        try:
            self._ensure_binary()
        except RuntimeError as exc:
            return _empty_analysis(f"ANALYZER_BUILD_FAILED: {exc}")
        temp = Path(tempfile.mkdtemp(prefix="go_ast_input_", dir=self.execution_runner.workspace))
        try:
            reference_path = temp / "reference.txt"
            candidate_path = temp / "candidate.txt"
            reference_path.write_text(_prepare_go_source(reference), encoding="utf-8")
            candidate_path.write_text(_prepare_go_source(candidate), encoding="utf-8")
            result = self.execution_runner.runner.run(
                [str(self.binary.resolve()), str(reference_path.resolve()), str(candidate_path.resolve())],
                cwd=temp,
                timeout=min(30.0, float(self.execution_runner.timeout)),
            )
            if result.timed_out or result.returncode != 0:
                return _empty_analysis((result.stderr or result.stdout or "analyzer execution failed").strip())
            parsed = json.loads(result.stdout.strip())
            return _compare_stats(parsed.get("reference") or {}, parsed.get("candidate") or {})
        except (OSError, json.JSONDecodeError) as exc:
            return _empty_analysis(f"{type(exc).__name__}: {exc}")
        finally:
            shutil.rmtree(temp, ignore_errors=True)

    def _ensure_binary(self) -> None:
        with self._lock:
            if self.binary.is_file():
                return
            self.directory.mkdir(parents=True, exist_ok=True)
            (self.directory / "main.go").write_text(_HELPER, encoding="utf-8")
            (self.directory / "go.mod").write_text("module defection_ast\n\ngo 1.22\n", encoding="utf-8")
            result = self.execution_runner.runner.run(
                ["go", "build", "-o", self.binary.name, "."],
                cwd=self.directory,
                timeout=self.execution_runner.timeout,
            )
            if result.timed_out or result.returncode != 0:
                raise RuntimeError((result.stderr or result.stdout or "go build failed").strip())


def _compare_stats(reference: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Any]:
    categories = []
    if candidate.get("parse_error"):
        categories.append("GO_AST_PARSE_ERROR")
    ref_ops, cand_ops = reference.get("operators") or {}, candidate.get("operators") or {}
    if ref_ops != cand_ops:
        categories.append("AST_OPERATOR_PROFILE_CHANGED")
    ref_nodes, cand_nodes = reference.get("nodes") or {}, candidate.get("nodes") or {}
    for node, category in {
        "*ast.IfStmt": "AST_BRANCH_COUNT_CHANGED",
        "*ast.ForStmt": "AST_LOOP_COUNT_CHANGED",
        "*ast.RangeStmt": "AST_LOOP_COUNT_CHANGED",
        "*ast.ReturnStmt": "AST_RETURN_COUNT_CHANGED",
        "*ast.AssignStmt": "AST_ASSIGNMENT_COUNT_CHANGED",
    }.items():
        if int(ref_nodes.get(node, 0)) != int(cand_nodes.get(node, 0)):
            categories.append(category)
    if (reference.get("calls") or {}) != (candidate.get("calls") or {}):
        categories.append("AST_CALL_PROFILE_CHANGED")
    if set(reference.get("functions") or []) != set(candidate.get("functions") or []):
        categories.append("AST_FUNCTION_SET_CHANGED")
    return {
        "analysis_version": 1,
        "language": "go",
        "analyzer": "go/parser",
        "reference": reference,
        "candidate": candidate,
        "difference_categories": list(dict.fromkeys(categories)),
        "candidate_parse_ok": not bool(candidate.get("parse_error")),
    }


def _empty_analysis(error: str) -> Dict[str, Any]:
    return {"analysis_version": 1, "language": "go", "analyzer": "go/parser", "reference": {}, "candidate": {}, "difference_categories": ["GO_AST_ANALYZER_ERROR"], "candidate_parse_ok": False, "analyzer_error": error}
