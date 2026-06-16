#!/usr/bin/env python3
"""BanglaAI build-phase verification — run before training starts."""

from __future__ import annotations

import importlib
import importlib.util
import shutil
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

EVAL_SUITES = [
    "bangla_core_v001",
    "bangla_hallucination_v001",
    "bangla_math_v001",
    "bangla_news_style_v001",
    "bangla_safety_v001",
    "bangla_translation_v001",
    "bangla_tutor_v001",
]

SRC_PACKAGES = [
    "banglaai_core",
    "banglaai_registry",
    "banglaai_normalize",
    "banglaai_pipeline",
    "banglaai_tokenizer",
    "banglaai_eval",
    "banglaai_train",
    "banglaai_services",
]

REQUIRED_DIRS = [
    "configs",
    "configs/train",
    "configs/eval",
    "configs/serve",
    "data/raw",
    "data/staging",
    "data/curated",
    "data/rejected",
    "data/manifests",
    "data/audits",
    "src",
    "eval_suites",
    "services",
    "services/banglaai_api",
    "services/banglaai_eval_worker",
    "frontend",
    "frontend/web",
    "train",
    "tests",
    "docs",
    "scripts",
    "eval",
]

REQUIRED_PROJECT_KEYS = [
    "project_name",
    "primary_language",
    "storage",
    "training",
    "serving",
    "model_aliases",
    "release_gates",
]

REQUIRED_STORAGE_KEYS = [
    "raw_data_root",
    "curated_data_root",
    "manifests_root",
    "staging_root",
    "rejected_root",
    "audits_root",
]

SERVICE_MODULES = [
    "services.banglaai_api.app",
    "services.banglaai_eval_worker.run",
    "services.banglaai_dashboard.run",
]

TRAIN_SCRIPTS = [
    "train/train_cpt.py",
    "train/train_sft.py",
    "train/train_pref.py",
]


@dataclass
class BuildVerifier:
    root: Path = field(default_factory=lambda: ROOT)
    failures: list[str] = field(default_factory=list)
    passes: list[str] = field(default_factory=list)

    def ok(self, message: str) -> None:
        self.passes.append(message)

    def fail(self, message: str) -> None:
        self.failures.append(message)

    def check_directories(self) -> None:
        for rel in REQUIRED_DIRS:
            path = self.root / rel
            if path.is_dir():
                self.ok(f"directory exists: {rel}/")
            else:
                self.fail(f"missing directory: {rel}/")

        for package in SRC_PACKAGES:
            pkg_dir = self.root / "src" / package
            if pkg_dir.is_dir() and (pkg_dir / "__init__.py").exists():
                self.ok(f"src package present: {package}")
            else:
                self.fail(f"missing src package: {package}")

    def check_eval_suites(self) -> None:
        for suite_id in EVAL_SUITES:
            jsonl = self.root / "eval_suites" / f"{suite_id}.jsonl"
            yaml_path = self.root / "configs" / "eval" / f"{suite_id}.yaml"
            if jsonl.is_file() and jsonl.stat().st_size > 0:
                self.ok(f"eval suite JSONL: {suite_id}.jsonl")
            else:
                self.fail(f"missing or empty eval suite JSONL: {suite_id}.jsonl")

            if yaml_path.is_file():
                self.ok(f"eval suite config: configs/eval/{suite_id}.yaml")
            else:
                self.fail(f"missing eval config: configs/eval/{suite_id}.yaml")

    def check_project_config(self) -> None:
        config_path = self.root / "configs" / "project.yaml"
        if not config_path.is_file():
            self.fail("missing configs/project.yaml")
            return

        try:
            from banglaai_core.config import load_project_config

            load_project_config.cache_clear()
            config = load_project_config(config_path)
        except Exception as exc:  # noqa: BLE001
            self.fail(f"configs/project.yaml failed to load: {exc}")
            return

        self.ok("configs/project.yaml loads via banglaai_core.config")

        for key in REQUIRED_PROJECT_KEYS:
            if key in config:
                self.ok(f"project.yaml key present: {key}")
            else:
                self.fail(f"project.yaml missing key: {key}")

        storage = config.get("storage", {})
        for key in REQUIRED_STORAGE_KEYS:
            if storage.get(key):
                self.ok(f"project.yaml storage.{key} configured")
            else:
                self.fail(f"project.yaml missing storage.{key}")

    def check_pyproject_scripts(self) -> None:
        pyproject = self.root / "pyproject.toml"
        if not pyproject.is_file():
            self.fail("missing pyproject.toml")
            return

        data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
        scripts = data.get("project", {}).get("scripts", {})
        if not scripts:
            self.fail("pyproject.toml has no [project.scripts] entry points")
            return

        for name, target in scripts.items():
            if not isinstance(target, str) or ":" not in target:
                self.fail(f"invalid script entry point: {name} = {target!r}")
                continue

            module_name, attr = target.split(":", 1)
            bin_path = self.root / ".venv" / "bin" / name
            if bin_path.is_file() or shutil.which(name):
                self.ok(f"console script installed: {name}")
            else:
                self.fail(f"console script not found in PATH/.venv: {name}")

            try:
                module = importlib.import_module(module_name)
                if not hasattr(module, attr):
                    self.fail(f"entry point target missing attribute: {target}")
                else:
                    self.ok(f"entry point importable: {target}")
            except Exception as exc:  # noqa: BLE001
                self.fail(f"entry point import failed ({target}): {exc}")

    def check_src_imports(self) -> None:
        for package in SRC_PACKAGES:
            try:
                importlib.import_module(package)
                self.ok(f"import package: {package}")
            except Exception as exc:  # noqa: BLE001
                self.fail(f"import failed for package {package}: {exc}")
                continue

            pkg_dir = self.root / "src" / package
            for py_file in sorted(pkg_dir.rglob("*.py")):
                if py_file.name == "__init__.py":
                    continue
                rel = py_file.relative_to(self.root / "src").with_suffix("")
                module_name = ".".join(rel.parts)
                try:
                    importlib.import_module(module_name)
                    self.ok(f"import module: {module_name}")
                except Exception as exc:  # noqa: BLE001
                    self.fail(f"import failed for module {module_name}: {exc}")

    def check_orphan_modules(self) -> None:
        src_root = self.root / "src"
        discovered = sorted(
            p.name
            for p in src_root.iterdir()
            if p.is_dir() and p.name.startswith("banglaai_") and p.name != "banglaai.egg-info"
        )
        for package in discovered:
            init_file = src_root / package / "__init__.py"
            if package not in SRC_PACKAGES:
                self.fail(f"orphan src package not in canonical list: {package}")
            elif not init_file.is_file():
                self.fail(f"src package missing __init__.py: {package}")

        for package in SRC_PACKAGES:
            pkg_dir = src_root / package
            if not pkg_dir.is_dir():
                continue
            for py_file in pkg_dir.rglob("*.py"):
                rel = py_file.relative_to(src_root).with_suffix("")
                module_name = ".".join(rel.parts)
                spec = importlib.util.find_spec(module_name)
                if spec is None:
                    self.fail(f"broken module spec: {module_name}")

        egg_info = self.root / "src" / "banglaai.egg-info" / "top_level.txt"
        if egg_info.is_file():
            installed = [
                line.strip()
                for line in egg_info.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for name in installed:
                if name not in SRC_PACKAGES:
                    self.fail(f"stale egg-info top-level package: {name}")
                elif not (src_root / name).is_dir():
                    self.fail(f"stale egg-info top-level package without source dir: {name}")
                else:
                    self.ok(f"egg-info top-level matches source: {name}")

    def check_service_and_train_entrypoints(self) -> None:
        for rel in SERVICE_MODULES:
            module_name = rel.replace("/", ".")
            try:
                importlib.import_module(module_name)
                self.ok(f"import service module: {module_name}")
            except Exception as exc:  # noqa: BLE001
                self.fail(f"service module import failed ({module_name}): {exc}")

        for rel in TRAIN_SCRIPTS:
            path = self.root / rel
            if path.is_file():
                self.ok(f"training entrypoint exists: {rel}")
            else:
                self.fail(f"missing training entrypoint: {rel}")

        frontend_index = self.root / "frontend" / "web" / "index.html"
        if frontend_index.is_file():
            self.ok("frontend web UI present: frontend/web/index.html")
        else:
            self.fail("missing frontend/web/index.html")

    def run(self) -> int:
        self.check_directories()
        self.check_eval_suites()
        self.check_project_config()
        self.check_pyproject_scripts()
        self.check_src_imports()
        self.check_orphan_modules()
        self.check_service_and_train_entrypoints()

        print("BanglaAI build verification checklist")
        print("=" * 40)
        for item in self.passes:
            print(f"  [PASS] {item}")
        for item in self.failures:
            print(f"  [FAIL] {item}")

        print("-" * 40)
        print(f"Passed: {len(self.passes)} | Failed: {len(self.failures)}")
        if self.failures:
            print("BUILD VERIFICATION: FAILED")
            return 1

        print("BUILD VERIFICATION: PASSED")
        return 0


def main() -> None:
    raise SystemExit(BuildVerifier().run())


if __name__ == "__main__":
    main()
