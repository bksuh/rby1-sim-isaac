"""Render only demanded stereo pairs after calibration; never alter physics.

All products remain enabled during calibration and initial multiview CNN capture.
Explicit scans temporarily wake their pair; cleanup/peg phase restore all six.
No camera frequency, head update cadence, or sensor geometry is changed.
"""
from contextlib import contextmanager

class RenderBudget:
    def __init__(self, bench, enabled=True, log=None):
        self.log = log if log is not None else []
        self.enabled = bool(enabled)
        self.products = {}
        self.active = set(bench.cameras)
        if self.enabled:
            try:
                self.products = {name:camera._render_product.hydra_texture
                                 for name,camera in bench.cameras.items()}
                if not all(callable(getattr(p,'set_updates_enabled',None)) for p in self.products.values()):
                    raise AttributeError('render product update API unavailable')
            except AttributeError as exc:
                self.enabled = False
                self.log.append(f'CAMERA RENDER: optimization unavailable; all cameras retained ({exc})')
        self.all_names = set(bench.cameras)

    def _set(self, names):
        names = set(names)
        if not names <= self.all_names:
            raise ValueError(f'Unknown camera products: {sorted(names-self.all_names)}')
        if not self.enabled:
            return
        try:
            for name in sorted(self.active ^ names):
                self.products[name].set_updates_enabled(name in names)
                if name in names:
                    self.active.add(name)
                else:
                    self.active.discard(name)
        except Exception as exc:
            # A display optimization must not leave a half-disabled stereo pair.
            for name, product in self.products.items():
                try:
                    product.set_updates_enabled(True)
                    self.active.add(name)
                except Exception:
                    pass
            self.enabled = False
            self.log.append(f'CAMERA RENDER: update failed; restored all cameras ({exc})')
            if self.active != self.all_names:
                raise RuntimeError('Could not restore disabled camera products') from exc

    def set_pairs(self, pairs):
        self._set(name for pair in pairs for name in (pair,pair+'_r'))
        if self.enabled:
            self.log.append('CAMERA RENDER: active '+', '.join(sorted(self.active)))

    @contextmanager
    def require(self, pair):
        previous = set(self.active)
        self._set(previous | {pair,pair+'_r'})
        try:
            yield
        finally:
            self._set(previous)

    def restore(self):
        self._set(self.all_names)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.restore()
