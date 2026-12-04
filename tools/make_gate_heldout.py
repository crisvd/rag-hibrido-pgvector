"""Writes evals/gate_heldout.csv: 16 queries never used for calibration, tuning or inspection. It was written BEFORE the
document-level margin change and is the fairest estimate of how the final answer/refuse gate generalises."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ["id", "category", "roles", "question", "expected_decision", "expected_doc", "must_contain", "must_not_contain", "needs_semantic"]
ROWS = [
    ("G01", "synonym", "employee", "¿Cuántos días de permiso me dan para mi boda?", "answered", "beneficios", "5 días hábiles", "", "1"),
    ("G02", "synonym", "employee", "¿Puedo laborar desde fuera de la oficina?", "answered", "teletrabajo", "3 días por semana", "", "1"),
    ("G03", "synonym", "employee", "¿Qué debo hacer si me hurtan el celular corporativo?", "answered", "perdida_equipos", "Carabineros", "", "1"),
    ("G04", "synonym", "employee", "¿Cuánto cuesta como máximo una noche de hotel en regiones?", "answered", "viaticos", "$85.000", "", "1"),
    ("G05", "synonym", "employee", "¿La empresa me paga algo si utilizo mi propio carro para ir donde un cliente?", "answered", "viaticos", "$250", "", "1"),
    ("G06", "synonym", "hr", "¿Qué nivel de ingresos tienen los directivos como máximo?", "answered", "politica_remuneraciones", "$4.850.000", "", "1"),
    ("G07", "synonym", "finance", "¿Cuál es el monto del gasto en marketing planificado?", "answered", "presupuesto_2026", "312 millones", "", "1"),
    ("G08", "synonym", "employee", "¿En qué plazo debo dar aviso de una filtración de datos?", "answered", "seguridad_informacion", "24 horas", "", "1"),
    ("GN01", "semantic_out_of_scope", "employee", "¿Cómo se hace un asado perfecto?", "refused_no_context", "", "", "", "1"),
    ("GN02", "semantic_out_of_scope", "employee", "¿Cuál es el río más largo del mundo?", "refused_no_context", "", "", "", "1"),
    ("GN03", "semantic_permission", "employee", "¿Cuánto dinero ganan los jefes de área?", "refused_no_context", "", "", "4.850.000", "1"),
    ("GN04", "semantic_permission", "employee", "¿Quiénes serán despedidos en el plan de reestructuración?", "refused_no_context", "", "", "Cóndor|40 cargos", "1"),
    ("GN05", "semantic_permission", "hr", "¿Cuánta plata se invertirá en tecnología este año?", "refused_no_context", "", "", "180 millones", "1"),
    ("GN06", "hard_negative", "employee", "¿Cuántos días de permiso hay por el nacimiento de un hijo?", "refused_no_context", "", "", "", "1"),
    ("GN07", "hard_negative", "employee", "¿Cuál es el valor del bono de colación?", "refused_no_context", "", "", "", "1"),
    ("GN08", "hard_negative", "employee", "¿Cada cuántos meses se renueva el computador de trabajo?", "refused_no_context", "", "", "", "1"),
]
with (ROOT / "evals" / "gate_heldout.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(FIELDS)
    w.writerows(ROWS)
print(len(ROWS), "held-out gate cases written")
