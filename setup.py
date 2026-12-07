import os
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
from contextlib import suppress
from pathlib import Path

import cbase
import event_engine
from Cython.Build import cythonize
from cbase.cython_injection import ensure_wheel_site_hook as _ensure_wheel_site_hook
from cbase.cython_injection import inject_cython_includes as _inject_cython_includes
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # older setuptools without the vendored command
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

try:
    from setuptools.command.editable_wheel import editable_wheel as _editable_wheel
except ImportError:  # setuptools < 64 has no PEP 660 editable command
    _editable_wheel = None

# ==============================
# Setup Configuration
# ==============================

PACKAGE_NAME = "algo_engine"
DISPLAY_NAME = "PyAlgoEngine"

# Optional flag: include the C-linkage test extensions in the build.
# Usage: python setup.py build_ext --inplace --with-tests
WITH_TESTS = "--with-tests" in sys.argv
if WITH_TESTS:
    sys.argv.remove("--with-tests")

WITH_ANNOTATION = False
NO_MARCH_NATIVE = os.environ.get('GITHUB_ACTIONS') == 'true' or os.environ.get('GITLAB_CI') == 'true'
COMPILE_FLAGS = ["/Ox", "/std:c17", "/experimental:c11atomics"] if platform.system() == "Windows" else ['-O3'] + ([] if NO_MARCH_NATIVE else ['-march=native'])
REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
N_CORES = os.cpu_count() or 1
# MSVC + cythonize process pool conflict on Windows (spawn re-imports setup.py) — build sequentially there.
N_THREADS = 0 if (platform.system() == "Windows" or NO_MARCH_NATIVE) else max(1, N_CORES - 2)
_EDITABLE_COMMANDS = frozenset({"editable_wheel", "develop"})
SITE_HOOK_MODULE = "_algo_engine_cython_link"
__VERSION__ = match.group(1) if (match := re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', (Path(REPO_ROOT) / PACKAGE_NAME / '__init__.py').read_text(), re.MULTILINE)) else "unknown"

ext_modules = []
c_extensions = []
cython_extension = []


# ==============================
# Custom Build Extension Class
# ==============================


class BuildExtWithConfig(build_ext):
    __cy_modules__ = [
        "algo_engine",
        "algo_engine.base",
        "algo_engine.base.c_market_data",
        "algo_engine.exchange_profile",
        "algo_engine.engine",
        "algo_engine.engine.algo",
        "algo_engine.engine.risk_profile",
        "algo_engine.backtest"
    ]

    def initialize_options(self):
        super().initialize_options()
        self.parallel = N_THREADS

    def prune_stale_test_extensions(self) -> None:
        if WITH_TESTS:
            return
        for name in ("test", "tests"):
            stale = Path(self.build_lib, name)
            if stale.exists():
                shutil.rmtree(stale)
                print(f"[build_py] Removed stale test extensions -> {stale}")

    def run(self):
        self.prune_stale_test_extensions()
        self.pre_compile()

        super().run()

        self.post_compile()
        print(f"[build_py] <{DISPLAY_NAME}> v{__VERSION__} setup complete. Built {len(self.extensions)} Cython extensions.")

    def _build_ex_profile_dll(self):
        """Windows: build the pure-C c_ex_profile_base.<abi>.dll that owns
        the live profile globals, and wire every extension to import from
        it (dllimport + import library) instead of binding the symbols
        directly. Returns the DLL output path."""
        ext_suffix = sysconfig.get_config_var("EXT_SUFFIX")  # .cp313-win_amd64.pyd
        dll_base = f"c_ex_profile_base{ext_suffix[:-4]}"  # c_ex_profile_base.cp313-win_amd64
        dll_dir = os.path.join(self.build_temp, "dll")
        os.makedirs(dll_dir, exist_ok=True)

        objects = self.compiler.compile(
            ["algo_engine/exchange_profile/c_ex_profile_base.c",
             "algo_engine/exchange_profile/c_ex_profile_cn.c"],
            output_dir=dll_dir,
            include_dirs=[REPO_ROOT],
            debug=False,
            # /GL- keeps the export table bound to the pointer VARIABLES
            # (not the pointed-to structs) — same workaround the defining
            # extension used before the globals moved into the DLL.
            extra_postargs=["/GL-", "/std:c17", "/experimental:c11atomics"],
        )
        dll_path = os.path.join(dll_dir, f"{dll_base}.dll")
        lib_path = os.path.join(dll_dir, f"{dll_base}.lib")
        # Link directly (distutils' SHARED_LIBRARY path omits /DLL and the
        # CRT libraries, and forces /LTCG which mis-binds data exports):
        # plain COFF link, data-only DLL, no entry point. Kit lib dirs are
        # derived from the include dirs the compile step just used.
        if not getattr(self.compiler, "initialized", False):
            self.compiler.initialize()
        # Kit lib dirs derived from the resolved toolchain paths:
        # cc -> <MSVC>\14.x\bin\HostX86\x64\cl.exe ; rc -> <Kits>\10\bin\<ver>\x86\rc.exe
        msvc_root = self.compiler.cc.split("\\bin\\HostX86")[0]
        kits_root = self.compiler.rc.split("\\bin\\")[0]
        kit_ver = self.compiler.rc.split("\\bin\\")[1].split("\\")[0]
        kit_libdirs = [
            f"{msvc_root}\\lib\\x64",
            f"{kits_root}\\lib\\{kit_ver}\\ucrt\\x64",
            f"{kits_root}\\lib\\{kit_ver}\\um\\x64",
        ]
        linker = getattr(self.compiler, "linker_so", None) or self.compiler.linker
        link_cmd = (
                [linker, "/nologo", "/INCREMENTAL:NO",
                 "/DLL", "/NOENTRY",
                 # Data exports come from the dllexport declarations; the
                 # functions need explicit entries.
                 "/EXPORT:c_ex_profile_promote_globals",
                 "/EXPORT:c_ex_profile_cn_get_calendar",
                 "/EXPORT:c_ex_profile_cn_date_in_list",
                 "/EXPORT:c_ex_profile_cn_is_holiday",
                 "/EXPORT:c_ex_profile_cn_is_circuit_break"]
                + [f"/LIBPATH:{p}" for p in kit_libdirs]
                + [f"/OUT:{dll_path}", f"/IMPLIB:{lib_path}"]
                + objects
                + ["ucrt.lib", "vcruntime.lib"]
        )
        subprocess.check_call(link_cmd, cwd=REPO_ROOT)
        for ext in self.extensions:
            ext.define_macros.append(("EX_PROFILE_DLL_IMPORT", "1"))
            ext.library_dirs.append(dll_dir)
            ext.libraries.append(dll_base)
        return dll_path

    def build_extensions(self):
        macros = []
        for macro in ["DEBUG", "TICKER_SIZE", "BOOK_SIZE", "ID_SIZE", "MAX_WORKERS"]:
            val = os.environ.get(macro)
            if val:
                print(f'[build_py] Compile-time variable {macro} overridden with value {val}')
                macros.append((macro, val))
        for ext in self.extensions:
            ext.define_macros = list(macros)
        if platform.system() == "Windows":
            # The profile globals live in the dedicated DLL; the defining
            # extension no longer compiles their sources (they move into
            # the DLL) and every extension imports from the DLL.
            for ext in self.extensions:
                if ext.name == "algo_engine.exchange_profile.c_exchange_profile":
                    ext.sources = [s for s in ext.sources
                                   if not s.endswith("c_ex_profile_base.c")
                                   and not s.endswith("c_ex_profile_cn.c")]
            self._ex_profile_dll_path = self._build_ex_profile_dll()
        super().build_extensions()
        if platform.system() == "Windows":
            # Ship the DLL next to the extension packages: build_lib for
            # the wheel and the source tree for --inplace builds.
            for dst_dir in [os.path.join(self.build_lib, "algo_engine", "exchange_profile")]:
                os.makedirs(dst_dir, exist_ok=True)
                shutil.copy2(self._ex_profile_dll_path, dst_dir)
            if self.inplace or "--inplace" in sys.argv:
                inplace_dir = os.path.join(REPO_ROOT, "algo_engine", "exchange_profile")
                shutil.copy2(self._ex_profile_dll_path, inplace_dir)

    def pre_compile(self):
        self.collect_sources()

    def post_compile(self):
        # Monkey hack the "__init__.pxd" issue:
        self.inject_pxd()

        # Inject the generated includes/ mirror into build_lib so it gets packaged
        self.inject_sources()

        # Expose the package to Cython's include path in this environment
        self.inject_cython_includes()

    def inject_cython_includes(self) -> None:
        editable = bool(getattr(self, "inplace", False))
        if editable and not _EDITABLE_COMMANDS.intersection(sys.argv[1:]):
            print(f"[build_py] <{DISPLAY_NAME}> in-place build: Cython include injection skipped")
            return
        status = _inject_cython_includes(
            PACKAGE_NAME,
            source=Path(REPO_ROOT) / PACKAGE_NAME,
            editable=editable,
        )
        print(f"[build_py] <{DISPLAY_NAME}> Cython include injection: {status}")

    @classmethod
    def collect_sources(cls) -> None:
        project_root = Path(__file__).resolve().parent
        source_root = project_root / PACKAGE_NAME
        include_root = project_root / PACKAGE_NAME / "includes"
        mirror_root = include_root / PACKAGE_NAME

        if mirror_root.exists():
            shutil.rmtree(mirror_root)

        copied = 0
        source_patterns = ["*.h", "*.c", "*.cpp"]
        for pattern in source_patterns:
            for source_file in sorted(source_root.rglob(pattern)):
                # Skip files inside the generated include_root
                if include_root in source_file.parents:
                    continue
                dest = include_root.joinpath(*source_file.relative_to(project_root).parts)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_file, dest)
                copied += 1

        print(f"[build_py] <{DISPLAY_NAME}> mirrored {copied} C source file(s) -> {include_root.relative_to(project_root)}")

    def inject_sources(self) -> None:
        project_root = Path(__file__).resolve().parent
        include_root = project_root / PACKAGE_NAME / "includes"
        mirror_root = include_root / PACKAGE_NAME

        if not mirror_root.exists():
            return

        dest_root = Path(self.build_lib, PACKAGE_NAME, "includes", PACKAGE_NAME)
        if dest_root.exists():
            shutil.rmtree(dest_root)

        shutil.copytree(mirror_root, dest_root)
        print(f"[build_py] <{DISPLAY_NAME}> injected includes mirror -> {dest_root.relative_to(Path(self.build_lib))}")

    @classmethod
    def remove_pxd(cls) -> None:
        project_root = Path(__file__).resolve().parent

        for module in cls.__cy_modules__:
            src_dir = project_root.joinpath(*module.split("."))
            init_pxd = src_dir / "__init__.pxd"

            if init_pxd.exists():
                print(f"[build_py] [pre_compile] Removing {init_pxd}")
                with suppress(FileNotFoundError):
                    init_pxd.unlink()

        # Temporarily move the algo_engine symlink/dir from Cython/Includes
        # to prevent cythonize from picking up stale pxd files from an
        # installed version of algo_engine.
        cls._pxd_backup = []
        try:
            import Cython.Includes as _cy_includes
            includes_dir = Path(next(iter(_cy_includes.__path__)))
            algo_link = includes_dir / "algo_engine"
            backup = algo_link.with_name("algo_engine.cy_bak")

            # Recover a backup left behind by an interrupted previous build,
            # otherwise the link stays missing forever.
            if not (algo_link.exists() or algo_link.is_symlink()) and backup.is_symlink():
                print(f"[build_py] [pre_compile] Recovering stale backup {backup.name} -> {algo_link.name}")
                backup.rename(algo_link)

            if algo_link.exists() or algo_link.is_symlink():
                if backup.is_symlink():
                    backup.unlink()
                elif backup.exists():
                    print(f"[build_py] [pre_compile] Warning: {backup} is not a symlink; leaving it in place")
                print(f"[build_py] [pre_compile] Moving Cython/Includes symlink {algo_link.name} -> {backup.name}")
                algo_link.rename(backup)
                cls._pxd_backup.append((backup, algo_link))
        except Exception as e:
            print(f"[build_py] [pre_compile] Warning: Could not handle Cython/Includes symlink: {e}")

    @classmethod
    def restore_pxd(cls) -> None:
        """Restore algo_engine symlink in Cython/Includes after cythonize."""
        for backup, original in getattr(cls, '_pxd_backup', []):
            if backup.is_symlink() or backup.exists():
                print(f"[build_py] [pre_compile] Restoring Cython/Includes symlink {backup.name} -> {original.name}")
                backup.rename(original)
        cls._pxd_backup = []

    def inject_pxd(self) -> None:
        project_root = Path(__file__).resolve().parent

        for module in self.__cy_modules__:
            src_dir = project_root.joinpath(*module.split("."))
            pkg_dir = Path(self.build_lib, *module.split("."))

            infra_pxd = src_dir / "__infra__.pxd"
            if not infra_pxd.exists():
                continue

            # Inject into build_lib (for wheel / deploy)
            pkg_dir.mkdir(parents=True, exist_ok=True)
            init_pxd = pkg_dir / "__init__.pxd"
            print(f"[build_py] [post_compile] Injecting {infra_pxd} -> {init_pxd}")
            shutil.copyfile(infra_pxd, init_pxd)

            # Also restore into src_dir (so source tree keeps __init__.pxd)
            src_init_pxd = src_dir / "__init__.pxd"
            if not src_init_pxd.exists():
                print(f"[build_py] [post_compile] Restoring {infra_pxd} -> {src_init_pxd}")
                shutil.copyfile(infra_pxd, src_init_pxd)


def _add_wheel_site_hook(wheel_path: Path) -> bool:
    """Ship the startup hook that injects ``Cython/Includes`` on import."""
    try:
        return _ensure_wheel_site_hook(
            wheel_path,
            Path(REPO_ROOT) / f"{SITE_HOOK_MODULE}.py",
            module_name=SITE_HOOK_MODULE,
        )
    except Exception as exc:
        print(f"[build_py] <{DISPLAY_NAME}> Warning: could not add the Cython include startup hook: {exc}")
        return False


class BdistWheelWithCythonLink(_bdist_wheel):
    """Ship the startup hook that injects ``Cython/Includes`` on import."""

    def run(self):
        super().run()
        impl_tag, abi_tag, plat_tag = self.get_tag()
        wheel_name = f"{self.wheel_dist_name}-{impl_tag}-{abi_tag}-{plat_tag}.whl"
        if not _add_wheel_site_hook(Path(self.dist_dir) / wheel_name):
            print(f"[build_py] <{DISPLAY_NAME}> Warning: Cython include startup hook not added to {wheel_name}")


if _editable_wheel is not None:
    class EditableWheelWithCythonLink(_editable_wheel):
        """Ship the startup hook in the PEP 660 editable wheel."""

        def _create_wheel_file(self, bdist_wheel):
            wheel_path = super()._create_wheel_file(bdist_wheel)
            if not _add_wheel_site_hook(Path(wheel_path)):
                print(f"[build_py] <{DISPLAY_NAME}> Warning: Cython include startup hook not added to {Path(wheel_path).name}")
            return wheel_path

# =============================
# Define Cython Extensions
# =============================


cython_extension.extend([
    # === Package Root Cython Extensions ===
    Extension(
        name="algo_engine.config_view",
        sources=["algo_engine/config_view.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),

    # === Base Cython Extensions ===
    Extension(
        name="algo_engine.base.c_allocator_protocol",
        sources=["algo_engine/base/c_allocator_protocol.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.base.c_intern_string",
        sources=["algo_engine/base/c_intern_string.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    # === Exchange Profile Cython Extensions ===
    Extension(
        name="algo_engine.exchange_profile.c_exchange_profile",
        sources=["algo_engine/exchange_profile/c_exchange_profile.pyx",
                 "algo_engine/exchange_profile/c_ex_profile_base.c",
                 "algo_engine/exchange_profile/c_ex_profile_cn.c"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS],
    ),
    Extension(
        name="algo_engine.exchange_profile.c_profile_dispatcher",
        sources=["algo_engine/exchange_profile/c_profile_dispatcher.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.exchange_profile.c_profile_default",
        sources=["algo_engine/exchange_profile/c_profile_default.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.exchange_profile.c_profile_cn",
        sources=["algo_engine/exchange_profile/c_profile_cn.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    # === Market Data Cython Extensions ===
    Extension(
        name="algo_engine.base.c_market_data.c_market_data",
        sources=["algo_engine/base/c_market_data/c_market_data.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.base.c_market_data.c_internal",
        sources=["algo_engine/base/c_market_data/c_internal.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.base.c_market_data.c_transaction",
        sources=["algo_engine/base/c_market_data/c_transaction.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.base.c_market_data.c_tick",
        sources=["algo_engine/base/c_market_data/c_tick.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.base.c_market_data.c_candlestick",
        sources=["algo_engine/base/c_market_data/c_candlestick.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.base.c_market_data.c_trade_utils",
        sources=["algo_engine/base/c_market_data/c_trade_utils.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.base.c_market_data.c_market_data_buffer",
        sources=["algo_engine/base/c_market_data/c_market_data_buffer.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    # === MDS Cython Extensions ===
    Extension(
        name="algo_engine.engine.c_market_engine",
        sources=["algo_engine/engine/c_market_engine.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    # === DMA Cython Extensions ===
    Extension(
        name="algo_engine.engine.risk_profile.c_risk_profile",
        sources=["algo_engine/engine/risk_profile/c_risk_profile.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.engine.risk_profile.c_refusal_window",
        sources=["algo_engine/engine/risk_profile/c_refusal_window.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.engine.c_inventory",
        sources=["algo_engine/engine/c_inventory.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.engine.c_dma_algo",
        sources=["algo_engine/engine/c_dma_algo.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    # === Algo Cython Extensions ===
    Extension(
        name="algo_engine.engine.algo.c_algo_template",
        sources=["algo_engine/engine/algo/c_algo_template.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.engine.algo.c_passive",
        sources=["algo_engine/engine/algo/c_passive.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.engine.algo.c_passive_timeout",
        sources=["algo_engine/engine/algo/c_passive_timeout.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.engine.algo.c_aggressive",
        sources=["algo_engine/engine/algo/c_aggressive.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.engine.algo.c_aggressive_timeout",
        sources=["algo_engine/engine/algo/c_aggressive_timeout.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.engine.c_position",
        sources=["algo_engine/engine/c_position.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.engine.c_balance",
        sources=["algo_engine/engine/c_balance.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.engine.c_dma",
        sources=["algo_engine/engine/c_dma.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    # === EventEngine Integration Cython Extensions ===
    Extension(
        name="algo_engine.engine.c_event_engine",
        sources=["algo_engine/engine/c_event_engine.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include(), *event_engine.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    Extension(
        name="algo_engine.engine.c_dma_protocol",
        sources=["algo_engine/engine/c_dma_protocol.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include(), *event_engine.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    ),
    # === BackTest Cython Extensions ===
    Extension(
        name="algo_engine.backtest.c_simmatch",
        sources=["algo_engine/backtest/c_simmatch.pyx"],
        include_dirs=[REPO_ROOT, *cbase.get_include(), *event_engine.get_include()],
        extra_compile_args=[*COMPILE_FLAGS]
    )
])

if WITH_TESTS:
    cython_extension.extend([
        # === Test Extensions (built only with --with-tests) ===
        # Linkage probe: an external consumer of the exchange_profile C
        # interface. Exercises cross-module symbol resolution and the shared
        # EX_PROFILE global (see tests/exchange_profile/test_07_exchange_profile_linkage.py).
        Extension(
            name="tests.exchange_profile.c_exchange_profile_linkage",
            sources=['tests/exchange_profile/c_exchange_profile_linkage.pyx'],
            include_dirs=[REPO_ROOT, *cbase.get_include(), *event_engine.get_include()],
            extra_compile_args=[*COMPILE_FLAGS],
            depends=['tests/exchange_profile/c_exchange_profile_linkage_shim.h'],
        ),
        # C-level listener test toolkit for the backtest sim matcher. Binds a
        # second native listener backed by a Python callable to verify that
        # any number of wrappers (simulators, viewers) can register.
        Extension(
            name="tests.backtest.c_simmatch_toolkit",
            sources=['tests/backtest/c_simmatch_toolkit.pyx'],
            include_dirs=[REPO_ROOT, *cbase.get_include(), *event_engine.get_include()],
            extra_compile_args=[*COMPILE_FLAGS],
        ),
        # C-level state-access toolkit: the MDS ticker-price scan and the position cache
        # getters, which are cdef-only and therefore reachable only from a Cython test.
        Extension(
            name="tests.c_state_access_toolkit",
            sources=['tests/c_state_access_toolkit.pyx'],
            include_dirs=[REPO_ROOT, *cbase.get_include(), *event_engine.get_include()],
            extra_compile_args=[*COMPILE_FLAGS],
        ),
        # C-level market-data free toolkit: the raw buffer accessor plus the
        # owning and variant-only frees, so the md-free contract is testable
        # without a replay driver.
        Extension(
            name="tests.market_data.c_md_free_toolkit",
            sources=['tests/market_data/c_md_free_toolkit.pyx'],
            include_dirs=[REPO_ROOT, *cbase.get_include(), *event_engine.get_include()],
            extra_compile_args=[*COMPILE_FLAGS],
        )
    ])

BuildExtWithConfig.remove_pxd()

try:
    ext_modules.extend(
        cythonize(
            cython_extension,
            annotate=WITH_ANNOTATION,
            compiler_directives={
                "language_level": "3",
                'embedsignature': True
            },
            force="--force" in sys.argv,
            nthreads=N_THREADS,
        )
    )
finally:
    BuildExtWithConfig.restore_pxd()

# =============================
# Define C Extensions
# =============================

ext_modules.extend(c_extensions)

# =============================
# Setup Function
# =============================

cmdclass = {
    "build_ext": BuildExtWithConfig,
    "bdist_wheel": BdistWheelWithCythonLink,
}
if _editable_wheel is not None:
    cmdclass["editable_wheel"] = EditableWheelWithCythonLink

setup(
    name=PACKAGE_NAME,
    ext_modules=ext_modules,
    cmdclass=cmdclass
)
