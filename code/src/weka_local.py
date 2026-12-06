"""Locate java, javac, weka.jar and the GSP package; compile and run the Weka Java sources under build/."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ROOT / "build/java"


def weka_paths() -> tuple[str, str, Path]:
    """Return (java, javac, weka.jar). Override with JAVA_EXE / JAVAC_EXE / WEKA_JAR."""
    jar = Path(os.environ.get("WEKA_JAR", Path.home() / "weka-3-8-6/weka.jar")).expanduser()
    java = os.environ.get("JAVA_EXE") or shutil.which("java")
    javac = os.environ.get("JAVAC_EXE") or shutil.which("javac")
    if not (java and javac and jar.is_file()):
        raise SystemExit(f"Need java, javac and the Weka jar (looked for {jar}). Set WEKA_JAR / JAVA_EXE / JAVAC_EXE.")
    return java, javac, jar


def gsp_jar() -> Path:
    """Weka's generalizedSequentialPatterns package jar (not in weka.jar since 3.8). Override with GSP_JAR."""
    default = Path.home() / "wekafiles/packages/generalizedSequentialPatterns/generalizedSequentialPatterns.jar"
    jar = Path(os.environ.get("GSP_JAR", default)).expanduser()
    if not jar.is_file():
        raise SystemExit(f"Need the Weka GSP package jar (looked for {jar}). Install it with\n"
                         "  java -cp weka.jar weka.core.WekaPackageManager -install-package generalizedSequentialPatterns\n"
                         "or set GSP_JAR.")
    return jar


def compile_java(*sources: str, extra_jars=()) -> Path:
    """Compile the given src/*.java files into build/java. Returns the Weka jar used."""
    _, javac, jar = weka_paths()
    CLASSES.mkdir(parents=True, exist_ok=True)
    classpath = os.pathsep.join([str(jar), *map(str, extra_jars)])
    subprocess.run([javac, "-encoding", "UTF-8", "-cp", classpath, "-d", str(CLASSES),
                    *(str(ROOT / "src" / name) for name in sources)], check=True)
    return jar


def java_command(main_class: str, *args, heap: str = "2g", jvm_options=(), extra_jars=()) -> list[str]:
    java, _, jar = weka_paths()
    classpath = os.pathsep.join([str(CLASSES), str(jar), *map(str, extra_jars)])
    return [java, f"-Xmx{heap}", *jvm_options, "--add-opens", "java.base/java.lang=ALL-UNNAMED",
            "-cp", classpath, main_class, *map(str, args)]
