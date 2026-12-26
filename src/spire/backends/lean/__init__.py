"""Export Spire IR as Lean source or a standalone Lake project."""
from .emitter import (InterfaceMismatch, LeanExportOptions, collect_signed_arith_shapes, has_no_reset,
                      interface_to_lean, ir_ports, ir_to_lean, ir_to_lean_file, is_sequential, registers,
                      validate_supported)
from .project import export_project, write_lean_project
from .structured import trace_step

__all__ = [
    "LeanExportOptions", "ir_to_lean", "ir_to_lean_file", "export_project", "write_lean_project",
    "interface_to_lean", "ir_ports", "InterfaceMismatch", "validate_supported", "trace_step",
    "collect_signed_arith_shapes", "registers", "is_sequential", "has_no_reset",
]
