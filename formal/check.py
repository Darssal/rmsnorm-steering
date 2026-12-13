"""Execute certificates.smt2 using the installed Z3 shared library or CLI."""
import ctypes
import ctypes.util
from pathlib import Path
import re
import shutil
import subprocess

spec = Path(__file__).with_name("certificates.smt2")
script = spec.read_text(encoding="utf-8")
claims = re.findall(r'^\(echo "([a-z_]+)"\)$', script, flags=re.MULTILINE)
if not claims or len(claims) != script.count("(check-sat)"):
    raise SystemExit("Each claim needs a name and a check-sat command")

cli = shutil.which("z3")
if cli:
    version = subprocess.check_output([cli, "-version"], text=True).strip()
    output = subprocess.check_output([cli, str(spec)], text=True)
else:
    soname = ctypes.util.find_library("z3")
    if not soname:
        raise SystemExit("Install Z3 and make its CLI or shared library available")
    z3 = ctypes.CDLL(soname)
    void, text = ctypes.c_void_p, ctypes.c_char_p

    def function(name, result, *args):
        bound = getattr(z3, name)
        bound.restype = result
        bound.argtypes = list(args)
        return bound

    version = function("Z3_get_full_version", text)().decode()
    config = function("Z3_mk_config", void)()
    context = function("Z3_mk_context", void, void)(config)
    try:
        output = function("Z3_eval_smtlib2_string", text, void, text)(context, script.encode()).decode()
    finally:
        function("Z3_del_context", None, void)(context)
        function("Z3_del_config", None, void)(config)

expected = [line for name in claims for line in (name, "unsat")]
observed = [line.strip().strip('"') for line in output.splitlines() if line.strip()]
print("Z3", version)
print(output.strip())
if observed != expected:
    raise SystemExit("Unexpected solver output: inspect sat, unknown, or missing claims")
print(f"Verified all {len(claims)} real-algebraic claims.")
