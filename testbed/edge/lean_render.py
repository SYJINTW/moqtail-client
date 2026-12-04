"""Low-memory loading and rendering of a 3DGS scene on one 24 GB GPU (Rubble 40 M, Campus 56 M Gaussians), used by
edge/eval_scene.py (through the helpers of edge/eval_quality.py). The colour coefficients sit on the GPU once, and only the Gaussians that can touch the image are
rendered (same image as rendering the whole scene).
"""
import ctypes
import hashlib
import importlib.util
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

WS = Path(__file__).resolve().parents[1] / 'third_party'
sys.path.insert(0, str(WS / 'LapisGS-object-based-renderer'))
# the camera loader resizes this image to the render size for every pose; only its existence matters (1x1: half the set-up time)
os.environ.setdefault('LAPISGS_DUMMY_IMAGE', str(Path(__file__).resolve().parents[1] / 'config' / 'camera_placeholder.png'))
from gaussian_renderer_lapisgs import GaussianModel, render  # noqa: E402
from scene.cameras import MiniCam  # noqa: E402
from utils.graphics_utils import focal2fov, fov2focal, getProjectionMatrix, getWorld2View2  # noqa: E402
from ply_io import ply_header  # noqa: E402,F401  (also imported from here by eval_quality)


def lean_camera(frame, width, height):
    """streaming_utils.camera_loader.load_camera_from_streaming_config without its placeholder image (made at the render
    size and moved to the GPU for every camera: 93 ms each, 105 s of a 1130-pose replay): the same pose, field of view
    and matrices as scene.cameras.Camera (znear 0.01, zfar 100), as a MiniCam."""
    c2w = np.array(frame['transform_matrix'])
    c2w[:3, 1:3] *= -1  # OpenGL/Blender camera axes to COLMAP
    w2c = np.linalg.inv(c2w)
    fovx = frame['camera_angle_x']
    fovy = frame['camera_angle_y'] if frame.get('camera_angle_y') is not None else focal2fov(fov2focal(fovx, width), height)
    wv = torch.tensor(getWorld2View2(np.transpose(w2c[:3, :3]), w2c[:3, 3], np.array([0.0, 0.0, 0.0]), 1.0)).transpose(0, 1).cuda()
    proj = getProjectionMatrix(znear=0.01, zfar=100.0, fovX=fovx, fovY=fovy).transpose(0, 1).cuda()
    return MiniCam(width, height, fovy, fovx, 0.01, 100.0, wv, wv.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0))


class Pipe:
    convert_SHs_python = False
    compute_cov3D_python = False
    debug = False
    antialiasing = False


def load_scene_lean(ply, chunk=1_000_000, feats_device='cuda', codes_device='cpu', cached=False, geom_device='cuda'):
    """Same tensors as load_scene (GaussianModel.load_ply + colour coefficients concatenated once), built chunk by
    chunk from the PLY into preallocated GPU tensors, so the colour coefficients exist on the GPU only once (load_scene
    briefly holds them twice). For scenes too big for load_scene on one 24 GB GPU (Campus, 56 M Gaussians).
    feats_device='cpu' keeps the colour coefficients in RAM (as CodedFeats when every coefficient has at most 256 values,
    as in an SPZ-decoded scene; codes_device='cuda': the 1 B codes on the GPU, 2.7 GB for Campus; cached: in pinned RAM with
    a GPU cache, CachedFeats); then render only through ViewSubset. geom_device='cpu': positions, opacities, scales and rotations in pinned RAM, read by the GPU only for the
    Gaussians a view uses (Campus decoded scene: 2.5 GB of GPU memory, which a client holding every visible Gaussian needs)."""
    names, n, off = ply_header(Path(ply))
    col = {k: i for i, k in enumerate(names)}
    nf = len(names)
    i_dc = [col[f'f_dc_{j}'] for j in range(3)]
    i_rest = [col[f'f_rest_{j}'] for j in range(45)]
    g = GaussianModel(3)
    dev = 'cuda'
    ram = []

    def geom(*shape):
        if geom_device == 'cuda':
            return torch.empty(*shape, device='cuda')
        ram.append(torch.empty(*shape))
        return mapped(ram[-1])
    xyz = geom(n, 3)
    if cached:  # colours in pinned RAM with a GPU cache (feats_device='cpu' only)
        feats = CachedFeats(n)
    else:
        feats = torch.empty(n, 16, 3, device='cuda')  # a coded scene is built from them on the GPU (10.8 GB on Campus, then freed)
    opa, sc, rot = geom(n, 1), geom(n, 3), geom(n, 4)
    cols = lambda *k: torch.tensor([col[x] for x in k], device=dev)  # noqa: E731
    c_xyz, c_dc, c_rest = cols('x', 'y', 'z'), torch.tensor(i_dc, device=dev), torch.tensor(i_rest, device=dev)
    c_sc, c_rot = cols(*[f'scale_{j}' for j in range(3)]), cols(*[f'rot_{j}' for j in range(4)])
    for s in range(0, n, chunk):
        m = min(chunk, n - s)
        # rows uploaded once, columns picked and reordered on the GPU (the same values; on the CPU this took most of the load)
        a = torch.from_numpy(np.fromfile(ply, np.float32, count=m * nf, offset=off + s * nf * 4).reshape(m, nf)).to(dev)
        xyz[s:s + m] = a[:, c_xyz]
        feats[s:s + m] = torch.cat([a[:, c_dc][:, None, :], a[:, c_rest].view(m, 3, 15).transpose(1, 2)], 1)
        opa[s:s + m, 0] = a[:, col['opacity']]
        sc[s:s + m] = a[:, c_sc]
        rot[s:s + m] = a[:, c_rot]
        del a
    if feats_device == 'cpu' and not cached:
        feats = CodedFeats.of(feats, codes_device=codes_device) or feats.to(feats_device)  # not codable: back to RAM
    g._xyz, g._opacity, g._scaling, g._rotation, g._ram = xyz, opa, sc, rot, ram  # _ram: keeps the pinned RAM alive
    g._features_dc = g._features_rest = None
    g.active_sh_degree = 3
    # colours per loaded scene: a subclass per call (a property set on GaussianModel itself would be shared by every scene)
    g.__class__ = type('LeanGaussianModel', (type(g),), {'get_features': property(lambda self: feats)})
    return g


GEOMETRY_BYTES = 44  # positions, opacity, scales, rotation of a Gaussian (float32)


def geometry_to_gpu(g):
    """Geometry of a scene loaded with geom_device='cpu' copied to the GPU, its pinned RAM unmapped and freed; returns the
    bytes now on the GPU."""
    for k in ('_xyz', '_opacity', '_scaling', '_rotation'):
        setattr(g, k, getattr(g, k).clone())
    torch.cuda.synchronize()  # copies done before the RAM goes
    for t in g._ram:
        unmap(t)
    g._ram = []
    return GEOMETRY_BYTES * g._xyz.shape[0]


def mapped(t):
    """t (a CPU tensor, kept alive by the caller) pinned in place, as a CUDA tensor the GPU reads over PCIe: indexing it
    with GPU indices gathers rows with no CPU work (Campus, 15 M of 54 M colour rows: 0.25 s, against 1.3-2.9 s for a
    16-thread CPU gather and copy)."""
    if not t.numel():
        return t.cuda()
    rt = torch.cuda.cudart()
    assert rt.cudaHostRegister(t.data_ptr(), t.numel() * t.element_size(), 2) == rt.cudaError.success  # 2: cudaHostRegisterMapped
    view = type('Mapped', (), {'__cuda_array_interface__': {
        'shape': tuple(t.shape), 'typestr': {torch.float32: '<f4', torch.float16: '<f2', torch.uint8: '|u1', torch.int16: '<i2', torch.int32: '<i4'}[t.dtype], 'data': (t.data_ptr(), False), 'version': 2}})
    return torch.as_tensor(view(), device='cuda')  # same address: unified addressing


def unmap(t):
    """Undo mapped(t) before t is freed (its RAM may be pinned again later)."""
    if t.numel():
        torch.cuda.cudart().cudaHostUnregister(t.data_ptr())


class CachedFeats:
    """Colour coefficients (n, 16, 3) in pinned RAM, read by the GPU, with a GPU cache of the rows recent views read (sized
    by use_gpu once the free GPU memory is known): consecutive poses of a path share most of their visible Gaussians (78 %
    on Campus, Setting C replay 0), so most rows of a view come from the cache, not over PCIe. Kept as float16 while every
    value loaded is exactly a float16 (all of Campus's are: half the bytes a row), else float32; read as float32, so the
    same values either way."""
    is_cuda = True

    def __init__(self, n):
        self.n, self.cpu, self.gpu, self.slot, self.view, self.gpu_rows = n, None, None, None, 0, 0

    def __setitem__(self, sl, v):
        exact = torch.equal(v.half().float(), v)
        if self.cpu is None or self.cpu.dtype == torch.float16 and not exact:
            cpu = torch.empty(self.n, 16, 3, dtype=torch.float16 if exact else torch.float32)
            if self.cpu is not None:  # the rows loaded so far (the load fills rows in order)
                cpu[:sl.start] = self.cpu[:sl.start]
                unmap(self.cpu)
            self.cpu, self.ram, self.dtype = cpu, mapped(cpu), cpu.dtype
        self.cpu[sl] = v.to(self.dtype).cpu()

    row_bytes = property(lambda self: 48 * torch.finfo(self.dtype).bits // 8)

    def use_gpu(self, nbytes):
        """Every row on the GPU if they fit in nbytes (the RAM copy freed), else a cache of as many rows as fit."""
        if nbytes >= self.n * self.row_bytes:
            self.gpu = self.ram.clone()
            torch.cuda.synchronize()  # copied before the RAM goes
            unmap(self.cpu)
            self.cpu, self.ram, self.gpu_rows = None, None, self.n
            return
        cap = int((nbytes - 4 * self.n) // (self.row_bytes + 12))
        if cap > 0:
            self.table = torch.empty(cap, 16, 3, dtype=self.dtype, device='cuda')
            self.slot = torch.full((self.n,), -1, dtype=torch.int32, device='cuda')  # row -> its slot, -1: not cached
            self.gid = torch.full((cap,), -1, dtype=torch.int64, device='cuda')  # slot -> its row
            self.last = torch.full((cap,), -1, dtype=torch.int32, device='cuda')  # slot -> last view that needed it
            self.gpu_rows = cap

    def new_view(self, rows):
        """The rows the next reads of a view will ask for: their slots are kept until the view is done."""
        if self.slot is not None:
            self.view += 1
            s = self.slot[rows].long()
            self.last[s[s >= 0]] = self.view
            self.free = None

    def __getitem__(self, ci):
        """ci: ascending row indices on the GPU."""
        if self.gpu is not None or self.slot is None:
            return (self.ram if self.gpu is None else self.gpu)[ci].float()
        s = self.slot[ci].long()
        hit = s >= 0
        out = torch.empty(len(ci), 16, 3, dtype=self.dtype, device='cuda')
        out[hit] = self.table[s[hit]]
        miss = torch.nonzero(~hit, as_tuple=True)[0]
        if len(miss):
            out[miss] = self.ram[ci[miss]]
            self._keep(ci[miss], out[miss])
        return out.float()

    def _keep(self, rows, vals):
        """Cache rows read from RAM in the slots this view does not need, least recently needed first."""
        if self.free is None:
            c = torch.nonzero(self.last < self.view, as_tuple=True)[0]
            self.free, self.used = c[torch.argsort(self.last[c])], 0
        v = self.free[self.used:self.used + len(rows)]
        self.used += len(v)
        rows = rows[:len(v)]
        old = self.gid[v]
        self.slot[old[old >= 0]] = -1
        self.table[v] = vals[:len(v)]
        self.slot[rows] = v.int()
        self.gid[v] = rows
        self.last[v] = self.view


class CodedFeats:
    """Colour coefficients in RAM as 1 B per value: an SPZ-decoded scene has at most 256 values per coefficient, so each
    is its index into that coefficient's sorted values (on the GPU). The GPU gathers rows from pinned RAM and decodes them to
    the same floats: a quarter of the bytes copied to the GPU per view (most of a Campus view's time)."""
    def __init__(self, codes, lut):
        self.ram = codes  # in RAM: kept alive for its pinned GPU view self.codes
        self.codes, self.lut, self.is_cuda = codes if codes.is_cuda else mapped(codes), lut, True
        self.off = torch.arange(lut.shape[0], device=lut.device) * lut.shape[1]

    @staticmethod
    def of(feats, chunk=1_000_000, codes_device='cpu'):
        """CodedFeats of (n, 16, 3) float colour coefficients in RAM, or None if a coefficient has more than 256 values."""
        n = feats.shape[0]
        vals = [torch.zeros(0, device='cuda') for _ in range(48)]
        for s in range(0, n, chunk):
            x = feats[s:s + chunk].view(-1, 48).cuda()
            vals = [torch.unique(torch.cat([v, x[:, c]])) for c, v in enumerate(vals)]
            if max(len(v) for v in vals) > 256:
                return None
        out = CodedFeats(torch.empty(n, 48, dtype=torch.uint8, device=codes_device), torch.stack([torch.cat([v, v[-1:].expand(256 - len(v))]) for v in vals]))
        for s in range(0, n, chunk):
            x = feats[s:s + chunk].view(-1, 48).cuda()
            c = torch.stack([torch.searchsorted(v, x[:, k].contiguous()) for k, v in enumerate(vals)], 1)
            assert torch.equal(out.lut.view(-1)[c + out.off], x), 'a colour coefficient is not in its table'
            out.codes[s:s + chunk] = c.to(torch.uint8)
        return out

    def __getitem__(self, ci):
        c = self.codes[ci].to(self.lut.device).long() + self.off
        return self.lut.view(-1)[c].view(-1, 16, 3)


class ViewSubset:
    """The Gaussians of g that can touch the image (touches_view), as a stand-in model for render(). Gaussians that
    touch no pixel are not in any screen tile's list, so the image is the same as rendering all of g (checked on
    bicycle and Building: identical). Used where the whole scene's render buffers do not fit (Campus)."""
    def __init__(self, g, mask, cam=None, chunk=1_000_000, pos=True, lazy_colors=False):
        """cam given: colours evaluated from the SH coefficients once for this view (3DGS utils.sh_utils.eval_sh,
        + 0.5, clamped at 0, as the renderer's Python path) and passed to the rasterizer instead of the coefficients;
        saves 180 B per Gaussian on the GPU; equal to the rasterizer's own SH evaluation up to float rounding.
        lazy_colors: none evaluated yet (zeros), fill_colors(members) does the ones a render will use; opacity does not depend on colour."""
        idx = torch.nonzero(mask, as_tuple=True)[0]
        self._xyz, self._scaling, self._rotation = g._xyz[idx], g._scaling[idx], g._rotation[idx]
        self._opacity = g._opacity[idx].clone()
        f = g.get_features
        self.colors = None
        if cam is None:
            self.feats = f[idx] if f.is_cuda else f[idx.cpu()].to(idx.device)
        else:
            self.feats = None
            self._src = (g, cam, idx)
            self.colors = torch.zeros(len(idx), 3, device=idx.device)
            if not lazy_colors:
                self.fill_colors(None, chunk)
        self.active_sh_degree, self.max_sh_degree = g.active_sh_degree, g.max_sh_degree
        self.pos = None
        if pos:  # member -> local position, for local(); a Gaussian count of longs on the GPU
            self.pos = torch.full((mask.shape[0],), -1, dtype=torch.long, device=mask.device)
            self.pos[idx] = torch.arange(len(idx), device=mask.device)
        self.n = len(idx)

    get_xyz = property(lambda self: self._xyz)
    get_opacity = property(lambda self: torch.sigmoid(self._opacity))
    get_scaling = property(lambda self: torch.exp(self._scaling))
    get_rotation = property(lambda self: torch.nn.functional.normalize(self._rotation))
    get_features = property(lambda self: self.feats)

    def fill_colors(self, sel, chunk=1_000_000):
        """Colours of the members at ascending local positions `sel` (all if None), as the constructor evaluates them."""
        from utils import sh_utils as U
        g, cam, idx = self._src
        f = g.get_features
        assert g.active_sh_degree == 3
        sel = torch.arange(len(idx), device=idx.device) if sel is None else sel.long()
        if isinstance(f, CachedFeats):
            f.new_view(idx[sel])
        prm = np.array([U.C0, U.C1, *U.C2, *U.C3], np.float32)  # alive until the last launch below
        for s in range(0, len(sel), chunk):
            p = sel[s:s + chunk]
            gid = idx[p]
            # the coefficient rows (m, 16, 3), or their codes (m, 48), gathered by the GPU as before; evaluated by sh_colors
            rows = f.codes[gid] if isinstance(f, CodedFeats) else (f[gid] if f.is_cuda else f[gid.cpu()]).to(idx.device)
            d = self._xyz[p] - cam.camera_center[None]
            d = d / d.norm(dim=1, keepdim=True)
            coded = isinstance(f, CodedFeats)
            rc = kernels().sh_colors(ctypes.c_int64(len(p)), _ptr(p), None if coded else _ptr(rows), _ptr(rows) if coded else None,
                                     _ptr(f.lut) if coded else None, _ptr(d), _ptr(self.colors), prm.ctypes.data_as(ctypes.c_void_p))
            assert rc == 0, f'sh_colors kernel: CUDA error {rc}'

    def only(self, keep):
        """A ViewSubset of just the members at local positions `keep`: renders (and times) only what was held."""
        o = object.__new__(ViewSubset)
        o._xyz, o._scaling, o._rotation, o._opacity = self._xyz[keep], self._scaling[keep], self._rotation[keep], self._opacity[keep]
        o.feats = None if self.feats is None else self.feats[keep]
        o.colors = None if self.colors is None else self.colors[keep]
        o.active_sh_degree, o.max_sh_degree = self.active_sh_degree, self.max_sh_degree
        o.n = len(keep)
        return o

    def local(self, members):
        p = self.pos[members]
        return p[p >= 0]


def render_img(g, cam, bg, ones):
    with torch.no_grad():
        out = render(cam, g, Pipe, bg, torch.zeros(1, cam.image_height, cam.image_width, device='cuda'), gs_res=ones,
                     override_color=getattr(g, 'colors', None))
    return out['render'].clamp(0.0, 1.0)


def render_img_opacity(g, cam, bg, ones):
    """render_img plus the accumulated opacity per pixel (1 - transmittance, shape (H, W); 0 where no Gaussian is drawn)."""
    with torch.no_grad():
        out = render(cam, g, Pipe, bg, torch.zeros(1, cam.image_height, cam.image_width, device='cuda'), gs_res=ones,
                     override_color=getattr(g, 'colors', None))
    return out['render'].clamp(0.0, 1.0), out['opacity'].reshape(cam.image_height, cam.image_width)


def drawn_mask(g, chunk=4_000_000):
    """View-independent part of touches_view, once per scene: whether each Gaussian is opaque enough to be drawn
    (opacity >= 1/255)."""
    n = g.get_xyz.shape[0]
    drawn = torch.empty(n, dtype=torch.bool, device='cuda')
    with torch.no_grad():
        for s in range(0, n, chunk):
            drawn[s:s + chunk] = g.get_opacity[s:s + chunk, 0] >= 1 / 255
    return drawn


_KERNELS = []


def kernels():
    """edge/scorer_kernels.cu as a library, built on the first use of each source version (CUDA 11.7 nvcc, no FMA
    contraction) into ~/.cache/gsmoqt."""
    if not _KERNELS:
        src = Path(__file__).with_name('scorer_kernels.cu')
        major, minor = torch.cuda.get_device_capability()
        so = Path.home() / '.cache' / 'gsmoqt' / f'scorer_kernels_{hashlib.sha1(src.read_bytes()).hexdigest()[:12]}_sm{major}{minor}.so'
        if not so.exists():
            so.parent.mkdir(parents=True, exist_ok=True)
            tmp = so.with_name(f'{so.stem}.{os.getpid()}.so')
            subprocess.run(['/usr/local/cuda-11.7/bin/nvcc', '-O3', '--fmad=false', f'-arch=sm_{major}{minor}', '-shared',
                            '-Xcompiler', '-fPIC', '-o', str(tmp), str(src)], check=True)
            os.replace(tmp, so)  # another scorer building the same version at once replaces it with the same library
        _KERNELS.append(ctypes.CDLL(str(so)))
    return _KERNELS[0]


RASTERIZER = WS / 'LapisGS-object-based-renderer' / 'submodules' / 'diff-gaussian-rasterization-lapisgs'
_FRESH = """  torch::Tensor geomBuffer = torch::empty({0}, options.device(device));
  torch::Tensor binningBuffer = torch::empty({0}, options.device(device));
  torch::Tensor imgBuffer = torch::empty({0}, options.device(device));"""
_KEPT = """  static torch::Tensor* kept = new torch::Tensor[3]{torch::empty({0}, options.device(device)),
    torch::empty({0}, options.device(device)), torch::empty({0}, options.device(device))};
  torch::Tensor& geomBuffer = kept[0];
  torch::Tensor& binningBuffer = kept[1];
  torch::Tensor& imgBuffer = kept[2];"""
_RESIZE = "        t.resize_({(long long)N});"
_GROW = """        if ((size_t)t.numel() < N) {  // the old buffer released first: old and new together did not fit (Campus)
            auto o = t.options();
            t = torch::Tensor();
            t = torch::empty({(long long)N}, o);
        }"""


def reuse_render_buffers():
    """Renders through the LapisGS rasterizer rebuilt with its three work buffers kept from render to render (grown when
    a render needs more, never shrunk); the rest of its source as installed, so the same images. It allocated them anew
    for every render: its sorting buffer differs in size from render to render, so the caching allocator, which keeps
    blocks above max_split_size_mb whole (against fragmentation), reused none, and a cudaMalloc of 0.5-5 GB on a busy GPU
    takes 25-225 ms (about 100 ms of a 500 ms Rubble pose). Built once per source version into ~/.cache/gsmoqt."""
    import diff_gaussian_rasterization_lapisgs as D
    srcs = sorted(p for p in RASTERIZER.rglob('*') if p.suffix in ('.cu', '.h', '.cpp', '.py') and 'third_party' not in p.parts)
    h = hashlib.sha1(b''.join(p.read_bytes() for p in srcs) + (_KEPT + _GROW).encode()).hexdigest()[:12]
    major, minor = torch.cuda.get_device_capability()
    out = Path.home() / '.cache' / 'gsmoqt' / f'raster_{h}_sm{major}{minor}'
    if not out.exists():
        tmp = out.with_name(f'{out.name}.{os.getpid()}')
        shutil.copytree(RASTERIZER, tmp, ignore=shutil.ignore_patterns('third_party', 'build', '*.egg-info', '*.so'))
        (tmp / 'third_party').symlink_to(RASTERIZER / 'third_party')
        f = tmp / 'rasterize_points.cu'
        s = f.read_text()
        assert _FRESH in s and _RESIZE in s, 'rasterize_points.cu changed: update reuse_render_buffers'
        f.write_text(s.replace(_FRESH, _KEPT).replace(_RESIZE, _GROW))
        subprocess.run([sys.executable, 'setup.py', 'build_ext', '--inplace'], cwd=tmp, check=True, stdout=subprocess.DEVNULL,
                       env=dict(os.environ, CUDA_HOME='/usr/local/cuda-11.7', TORCH_CUDA_ARCH_LIST=f'{major}.{minor}'))
        try:
            os.rename(tmp, out)
        except OSError:  # another scorer built the same version first
            shutil.rmtree(tmp)
    so = next(out.glob('diff_gaussian_rasterization_lapisgs/_C*.so'))
    spec = importlib.util.spec_from_file_location('gsmoqt_raster._C', so)
    D._C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D._C)


def _ptr(t):
    assert t.is_cuda and t.is_contiguous()
    return ctypes.c_void_p(t.data_ptr())


def touches_view(g, cam, W, H):
    """Per Gaussian: can it change any pixel? Same projection as the rasterizer (diff-gaussian-rasterization
    preprocess: z > 0.2 cull, cov2D with the 1.3 x tan(fov) clamp and +0.3 low-pass, radius 3 sqrt(lambda_max)), plus a
    16 px margin; one GPU thread per Gaussian (scorer_kernels.cu), its world covariance computed there from the rotation
    and scales instead of stored (24 B a Gaussian, 1.35 GB on Campus). The opacity test (drawn_mask) is computed on the
    first call and kept on g."""
    if getattr(g, 'drawn', None) is None:
        g.drawn = drawn_mask(g)
    drawn = g.drawn
    tx_, ty_ = math.tan(0.5 * cam.FoVx), math.tan(0.5 * cam.FoVy)
    lx, ly = 1.3 * tx_, 1.3 * ty_
    prm = np.concatenate([cam.world_view_transform.cpu().numpy().ravel(), cam.full_proj_transform.cpu().numpy().ravel(),
                          [W, H, W / (2 * tx_), H / (2 * ty_), lx, ly, -lx, -ly]]).astype(np.float32)
    out = torch.empty(len(drawn), dtype=torch.bool, device='cuda')
    rc = kernels().touches_view(ctypes.c_int64(len(drawn)), _ptr(g.get_xyz), _ptr(drawn), _ptr(g._rotation), _ptr(g._scaling), _ptr(out),
                                prm.ctypes.data_as(ctypes.c_void_p))
    assert rc == 0, f'touches_view kernel: CUDA error {rc}'
    return out
