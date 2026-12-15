# core/registry.py
from typing import Dict, Optional, List, Callable, Any
from dataclasses import dataclass, field
import gc
import importlib
import os
import sys
import threading
import time
from pathlib import Path
from raiki_sdk.core import _normalize_version_str, _normalize_category_str, _normalize_part_str
import logging
from pydantic import BaseModel
from raiki_sdk.base import AuthenticateBase, DetectorBase, ClassificatorBase
# from raiki_sdk.base.classificator_base import

_logger = logging.getLogger(__name__)

# Class attributes that P00 packages use as process-wide singletons/caches.
# They must be cleared when a package is evicted, otherwise its tensors stay on the GPU.
_PACKAGE_SINGLETON_ATTRS = ("_instance", "_embeddings_db", "_vector_index")


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_list(name: str) -> tuple:
    return tuple(x.strip().lower() for x in os.getenv(name, "").split(",") if x.strip())


@dataclass
class ModelInfo:
    """Metadata about a cached model"""
    category: str       # "rolex", "lv", "redframe"
    part: str          # "P01", "P02", etc.
    version: str       # "v1", "v2", etc.
    package_path: str  # Full import path like "raiki_sdk.model_packages.rolex.rolex_p01_v1"
    package_name: str  # "rolex_p01_v1_3", etc.
    detector_factory: Optional[Callable] = None  # Factory function
    model_main_factory: Optional[Callable] = None  # Factory function

    # Cache instances
    _detector: Optional[Any] = None
    _model_main: Optional[Any] = None

    # LRU bookkeeping (REVUE_AI-670 / No.9)
    last_used: float = 0.0
    size_mb: float = 0.0      # CUDA memory allocated by the last load of this package
    load_count: int = 0
    load_seconds: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def loaded(self) -> bool:
        return self._detector is not None or self._model_main is not None
@dataclass
class AuthFeature:
    category: str       # "rolex", "lv", "redframe"
    part: str          # "P01", "P02", etc.
    version: str       # "v1", "v2", etc.
    authenticator: Optional[AuthenticateBase] = None
    detector: Optional[DetectorBase] = None

@dataclass
class ClassificationFeature:
    category: str       # "rolex", "lv", "redframe"
    part: str          # "P00"
    version: str       # "v1", "v2", etc.
    classifier: Optional[ClassificatorBase] = None
    detector: Optional[DetectorBase] = None

class ModelRegistry:
    """
    Lazy model registry with an optional VRAM budget (LRU eviction).

    Without a budget (default) every package stays loaded forever, as before.
    With a budget, the least recently used packages are released when the CUDA
    memory allocated by this process goes above `vram_budget_mb` (or when more
    than `max_loaded` packages are loaded). A released package is loaded again
    from the local model cache on its next call, by the same factories, so its
    results do not change; only that call is slower. Packages whose name starts
    with one of the `pinned` prefixes are never released.

    A request that still holds a released model keeps using it until it returns:
    the memory is freed when the last reference goes away (no in-use tracking needed).

    Configure with `configure(...)` or env vars RAIKI_VRAM_BUDGET_MB,
    RAIKI_MAX_LOADED_PACKAGES, RAIKI_PINNED_PACKAGES (comma-separated prefixes).
    """

    def __init__(self):
        self._models: Dict[str, ModelInfo] = {}
        self._lock = threading.RLock()  # load/evict; held for seconds while a model loads
        # Per-package inference locks. Kept apart from `_lock` so that resolving a lock (done on the
        # event loop by the API) never waits for another package's load.
        self._pkg_locks: Dict[str, threading.Lock] = {}
        self._pkg_locks_guard = threading.Lock()
        self.vram_budget_mb: float = _env_float("RAIKI_VRAM_BUDGET_MB", 0)
        self.max_loaded: int = int(_env_float("RAIKI_MAX_LOADED_PACKAGES", 0))
        self.pinned: tuple = _env_list("RAIKI_PINNED_PACKAGES")
        # Never evict a package used in the last N seconds: under real load the budget becomes a soft
        # limit instead of reloading busy models on every request (no thrashing).
        self.min_idle_seconds: float = _env_float("RAIKI_MIN_IDLE_SECONDS", 30)
        self.evictions: int = 0
        self.over_budget_skips: int = 0

    # ------------------------------------------------------------------ configuration
    def configure(self, vram_budget_mb: Optional[float] = None, max_loaded: Optional[int] = None,
                  pinned: Optional[List[str]] = None, min_idle_seconds: Optional[float] = None) -> None:
        """Set the LRU limits. 0 disables a limit. Takes effect on the next model access."""
        with self._lock:
            if min_idle_seconds is not None:
                self.min_idle_seconds = float(min_idle_seconds)
            if vram_budget_mb is not None:
                self.vram_budget_mb = float(vram_budget_mb)
            if max_loaded is not None:
                self.max_loaded = int(max_loaded)
            if pinned is not None:
                self.pinned = tuple(p.strip().lower() for p in pinned if p and p.strip())
        _logger.info(f"[registry] vram_budget_mb={self.vram_budget_mb:g} max_loaded={self.max_loaded} "
                     f"pinned={list(self.pinned)}")

    def _is_pinned(self, key: str) -> bool:
        return any(key.startswith(p) for p in self.pinned)

    # ------------------------------------------------------------------ CUDA helpers
    @staticmethod
    def _cuda_device(device: str):
        if not device or "cuda" not in str(device):
            return None
        try:
            import torch
            if not torch.cuda.is_available():
                return None
            return torch.device(device)
        except Exception:
            return None

    @staticmethod
    def _allocated_mb(cuda_dev) -> float:
        if cuda_dev is None:
            return 0.0
        import torch
        return torch.cuda.memory_allocated(cuda_dev) / 2**20

    # ------------------------------------------------------------------ eviction
    def _over_limit(self, cuda_dev, allocated_mb: Optional[float] = None) -> bool:
        loaded = sum(1 for i in self._models.values() if i.loaded)
        if self.max_loaded > 0 and loaded > self.max_loaded:
            return True
        if self.vram_budget_mb > 0 and cuda_dev is not None:
            if allocated_mb is None:
                allocated_mb = self._allocated_mb(cuda_dev)
            if allocated_mb > self.vram_budget_mb:
                return True
        return False

    def _release(self, info: ModelInfo) -> None:
        """Drop every reference the SDK holds to the package's models."""
        info._model_main = None
        info._detector = None
        # Packages may keep class-level singletons (P00: _instance, _embeddings_db, _vector_index).
        prefix = info.package_path + "."
        for mod_name, mod in list(sys.modules.items()):
            if mod is None or not (mod_name == info.package_path or mod_name.startswith(prefix)):
                continue
            release_hook = getattr(mod, "release_models", None)
            if callable(release_hook):
                try:
                    release_hook()
                except Exception as e:  # never break the request because of a hook
                    _logger.warning(f"[registry] release_models() failed for {mod_name}: {e!r}")
            for obj in list(vars(mod).values()):
                if isinstance(obj, type) and obj.__module__ == mod_name:
                    for attr in _PACKAGE_SINGLETON_ATTRS:
                        if obj.__dict__.get(attr) is not None:
                            setattr(obj, attr, None)

    def _make_room(self, cuda_dev, keep: str) -> int:
        """Release LRU packages (never `keep` or pinned ones) until under the limits."""
        released = 0
        while self._over_limit(cuda_dev):
            now = time.time()
            candidates = sorted((i for k, i in self._models.items()
                                 if i.loaded and k != keep and not self._is_pinned(k)
                                 and now - i.last_used >= self.min_idle_seconds),
                                key=lambda i: i.last_used)
            if not candidates:
                self.over_budget_skips += 1
                if self.over_budget_skips in (1, 10, 100) or self.over_budget_skips % 1000 == 0:
                    _logger.warning(f"[registry] over limit but every loaded package is pinned or used in the last "
                                    f"{self.min_idle_seconds:g}s (allocated {self._allocated_mb(cuda_dev):.0f} MB, "
                                    f"budget {self.vram_budget_mb:g} MB) - raise the budget if this repeats")
                break
            # Release as many LRU packages as the recorded sizes say are needed, then free memory ONCE:
            # gc.collect() holds the GIL, so running it per victim stalled the API event loop.
            before = self._allocated_mb(cuda_dev)
            estimate, batch = before, []
            for victim in candidates:
                if batch and not self._over_limit(cuda_dev, estimate):
                    break
                self._release(victim)
                batch.append(victim)
                if victim.size_mb <= 0:  # unknown size: measure before releasing more
                    break
                estimate -= victim.size_mb
            if self._over_limit(cuda_dev):  # tensors still referenced by a cycle: collect them
                gc.collect()
            if cuda_dev is not None:
                import torch
                torch.cuda.empty_cache()
            released += len(batch)
            self.evictions += len(batch)
            _logger.info(f"[registry] evicted {', '.join(v.package_name for v in batch)} "
                         f"(~{sum(v.size_mb for v in batch):.0f} MB, allocated {before:.0f} -> "
                         f"{self._allocated_mb(cuda_dev):.0f} MB)")
        return released

    def _construct_package_path(self, category: str, part: str, version: str) -> tuple[str, str]:
        """Construct the import path for a model package"""
        version = _normalize_version_str(version)
        category = _normalize_category_str(category)
        part = _normalize_part_str(part)

        package_name = f"{category}_{part}_{version}".lower()
        _logger.debug(f"package_name: {package_name}")
        return f"raiki_sdk.model_packages.{category}.{package_name}", package_name

    def _load_model_package(self, category: str, part: str, version: str) -> ModelInfo:
        package_path, package_name = self._construct_package_path(category, part, version)
        key = package_name
        try:
            # Import the model package
            module = importlib.import_module(package_path)

            # Get factory functions from the module
            detector_factory = getattr(module, 'get_detector', None)
            model_main_factory = getattr(module, 'get_main_model', None)

            if not detector_factory or not model_main_factory:
                raise AttributeError(f"Model package {package_path} must provide 'get_detector' and 'get_main_model' functions")

            model_info = ModelInfo(
                category=category,
                part=part,
                version=version,
                package_path=package_path,
                package_name=package_name,
                detector_factory=detector_factory,
                model_main_factory=model_main_factory,
                lock=self._pkg_lock(key),
            )

            _logger.info(f"Loaded model package {package_path} for {category} - {part} - {version}")
            self._models[key] = model_info
            return model_info

        except ImportError as e:
            raise ImportError(f"Failed to import classifier package {package_path}: {e}")
        except AttributeError as e:
            raise AttributeError(f"Invalid classifier package {package_path}: {e}")
        except Exception as e:
            raise e

    def _get_load_model_info(self, category: str, part: str, version: str, device: str) -> ModelInfo:
        _, key = self._construct_package_path(category, part, version)
        _logger.debug(f"category: {category}, part: {part}, version: {version}, key: {key}")

        # if part.lower() != "p00":
        #     raise ValueError(f"Only P00 is supported for classifier models, got {part}")

        # One lock for load/evict: two threads never load the same package twice,
        # and eviction never races with a load. Inference itself runs outside the lock.
        with self._lock:
            # Load model package if not already cached
            if key not in self._models:
                model_info = self._load_model_package(category, part, version)
            else:
                model_info = self._models[key]
            model_info.last_used = time.time()

            if model_info._model_main is not None and model_info._detector is not None:
                return model_info

            cuda_dev = self._cuda_device(device)
            self._make_room(cuda_dev, keep=key)  # free space before loading
            t0, before = time.time(), self._allocated_mb(cuda_dev)

            if model_info._model_main is None:
                _logger.info(f"Loading classifier for {category} - {part} - {version}")
                model_info._model_main = model_info.model_main_factory(device)

            if model_info._detector is None:
                _logger.info(f"Loading detector for {category} - {part} - {version}")
                model_info._detector = model_info.detector_factory(device)

            model_info.load_count += 1
            model_info.load_seconds = time.time() - t0
            if cuda_dev is not None:
                model_info.size_mb = max(0.0, self._allocated_mb(cuda_dev) - before)
            _logger.info(f"[registry] loaded {key} in {model_info.load_seconds:.2f}s "
                         f"(load #{model_info.load_count}, ~{model_info.size_mb:.0f} MB, "
                         f"allocated {self._allocated_mb(cuda_dev):.0f} MB)")
            self._make_room(cuda_dev, keep=key)  # the new package may have pushed us over
            return model_info

    def _pkg_lock(self, key: str) -> threading.Lock:
        with self._pkg_locks_guard:
            lock = self._pkg_locks.get(key)
            if lock is None:
                lock = self._pkg_locks[key] = threading.Lock()
            return lock

    def package_lock(self, category: str, part: str, version: str) -> threading.Lock:
        """Per-package lock for callers that run inference from several threads.

        Never waits for a model load and imports nothing: safe to call from an event loop."""
        _, key = self._construct_package_path(category, part, version)
        return self._pkg_lock(key)

    def get_classification_feature(self, category: str, part: str, model_version: str, device: str) -> ClassificationFeature:
        """
        Get classifier model package - loads models lazily on first access

        Returns:
            dict with 'classifier' instance
        Args:
            category: Brand category ("rolex", "lv", etc.)
            part: Only P00 is supported for classifier models
            model_version: Version identifier ("v1_1", "v1_2", etc.)
        """
        model_info = self._get_load_model_info(category, part, model_version, device)

        return ClassificationFeature(
            category=model_info.category,
            part=model_info.part,
            version=model_info.version,
            classifier=model_info._model_main,
            detector=model_info._detector
        )

    def get_auth_feature(self, category: str, part: str, model_version: str, device: str) -> AuthFeature:
        """
        Get model package - loads models lazily on first access

        Args:
            category: Brand category ("rolex", "lv", etc.)
            part: Part identifier ("P01", "P02", etc.)
            model_version: Version identifier ("v1_1", "v1_2", etc.)

        Returns:
            dict with 'detector' and 'authenticator' instances
        """
        model_info = self._get_load_model_info(category, part, model_version, device)

        return AuthFeature(
            category=model_info.category,
            part=model_info.part,
            version=model_info.version,
            detector=model_info._detector,
            authenticator=model_info._model_main
        )

    def ensure_loaded(self, category: str, part: str, version: str, device: str) -> None:
        """Load one package if it is not loaded yet, without returning it.

        Used by lux-authen-api to load the models a request needs before it takes a
        GPU slot (core/gpu.py). Same lock and LRU rules as the getters; raises on
        failure so the caller can report it.
        """
        self._get_load_model_info(category, part, version, device)

    def preload(self, specs: List[tuple], device: str) -> None:
        """Load packages ahead of the first request. specs = [(category, part, version), ...]."""
        for category, part, version in specs:
            try:
                self._get_load_model_info(category, part, version, device)
            except Exception as e:
                _logger.warning(f"[registry] preload {category} {part} {version} failed: {e!r}")

    def stats(self) -> dict:
        """LRU state for monitoring (no model is loaded by this call, no wait for a load)."""
        models = dict(self._models)  # snapshot without `_lock`, which a load holds for seconds
        loaded = [i for i in models.values() if i.loaded]
        return {
            "vram_budget_mb": self.vram_budget_mb,
            "max_loaded": self.max_loaded,
            "pinned": list(self.pinned),
            "loaded_count": len(loaded),
            "loaded_size_mb": round(sum(i.size_mb for i in loaded), 1),
            "known_count": len(self._models),
            "evictions": self.evictions,
            "min_idle_seconds": self.min_idle_seconds,
            "over_budget_skips": self.over_budget_skips,
            "packages": {
                k: {
                    "loaded": i.loaded,
                    "pinned": self._is_pinned(k),
                    "size_mb": round(i.size_mb, 1),
                    "load_count": i.load_count,
                    "last_load_s": round(i.load_seconds, 2),
                    "idle_s": round(time.time() - i.last_used, 1) if i.last_used else None,
                }
                for k, i in sorted(models.items())
            },
        }

    def list_models(self) -> dict:
        """List all cached models (without loading them)"""
        return {
            key: {
                'category': info.category,
                'part': info.part,
                'version': info.version,
                'package_path': info.package_path,
                'loaded': info._detector is not None or info._model_main is not None
            }
            for key, info in self._models.items()
        }

    def list_available_models(self) -> List[dict]:
        """
        Scan and list all available model packages without loading them

        Returns:
            List of available models with their metadata
        """
        available_models = []
        model_packages_path = Path(__file__).parent.parent / "model_packages"

        if not model_packages_path.exists():
            return available_models

        # Scan for brand directories
        for brand_dir in model_packages_path.iterdir():
            if brand_dir.is_dir() and not brand_dir.name.startswith('_'):
                # Scan for model packages within brand
                for model_dir in brand_dir.iterdir():
                    if model_dir.is_dir() and not model_dir.name.startswith('_'):
                        # Parse model package name (e.g., "rolex_p01_v1")
                        try:
                            parts = model_dir.name.split('_')
                            if len(parts) >= 3:
                                category = parts[0]
                                part = parts[1].upper()
                                version = '_'.join(parts[2:])  # Handle versions like "v1_1"

                                available_models.append({
                                    'category': category,
                                    'part': part,
                                    'version': version,
                                    'package_name': model_dir.name,
                                    'package_path': f"raiki_sdk.model_packages.{brand_dir.name}.{model_dir.name}"
                                })
                        except Exception:
                            # Skip malformed package names
                            continue

        return available_models

# Global singleton
registry = ModelRegistry()