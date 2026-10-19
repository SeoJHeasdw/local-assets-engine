"""xatlas UV unwrap as separately timed steps, with the same calls as the Python binding's generate().

xatlas-python 0.0.11 exposes only ``Atlas.generate``, which is ``xatlas::ComputeCharts`` followed by
``xatlas::PackCharts`` (jpcy/xatlas f700c779, the binding's submodule). Its extension module also exports
those C++ functions, so this calls them in the same order with the binding's options and copies the output
the way ``Atlas.get_mesh`` does. The struct layouts below are that commit's ``xatlas.h``; any other binding
version falls back to ``generate`` and records only the total.

``scripts/setup_xatlas.sh`` builds the same source with the chart merge fix into ``engines/xatlas``. Given
that library, the same calls go to it and the wheel is never imported in this process.
"""

from __future__ import annotations

import ctypes
import json
import resource
import time
from pathlib import Path

import numpy as np

STAGED_VERSION = "0.0.11"


class MeshDecl(ctypes.Structure):
    _fields_ = [("vertexPositionData", ctypes.c_void_p), ("vertexNormalData", ctypes.c_void_p),
                ("vertexUvData", ctypes.c_void_p), ("indexData", ctypes.c_void_p),
                ("faceIgnoreData", ctypes.c_void_p), ("faceMaterialData", ctypes.c_void_p),
                ("faceVertexCount", ctypes.c_void_p), ("vertexCount", ctypes.c_uint32),
                ("vertexPositionStride", ctypes.c_uint32), ("vertexNormalStride", ctypes.c_uint32),
                ("vertexUvStride", ctypes.c_uint32), ("indexCount", ctypes.c_uint32), ("indexOffset", ctypes.c_int32),
                ("faceCount", ctypes.c_uint32), ("indexFormat", ctypes.c_int32), ("epsilon", ctypes.c_float)]


class ChartOptions(ctypes.Structure):
    _fields_ = [("paramFunc", ctypes.c_void_p), ("maxChartArea", ctypes.c_float),
                ("maxBoundaryLength", ctypes.c_float), ("normalDeviationWeight", ctypes.c_float),
                ("roundnessWeight", ctypes.c_float), ("straightnessWeight", ctypes.c_float),
                ("normalSeamWeight", ctypes.c_float), ("textureSeamWeight", ctypes.c_float),
                ("maxCost", ctypes.c_float), ("maxIterations", ctypes.c_uint32),
                ("useInputMeshUvs", ctypes.c_bool), ("fixWinding", ctypes.c_bool)]


class PackOptions(ctypes.Structure):
    _fields_ = [("maxChartSize", ctypes.c_uint32), ("padding", ctypes.c_uint32), ("texelsPerUnit", ctypes.c_float),
                ("resolution", ctypes.c_uint32), ("bilinear", ctypes.c_bool), ("blockAlign", ctypes.c_bool),
                ("bruteForce", ctypes.c_bool), ("createImage", ctypes.c_bool),
                ("rotateChartsToAxis", ctypes.c_bool), ("rotateCharts", ctypes.c_bool)]


class Chart(ctypes.Structure):
    _fields_ = [("faceArray", ctypes.c_void_p), ("atlasIndex", ctypes.c_uint32), ("faceCount", ctypes.c_uint32),
                ("type", ctypes.c_int32), ("material", ctypes.c_uint32)]


class Mesh(ctypes.Structure):
    _fields_ = [("chartArray", ctypes.POINTER(Chart)), ("indexArray", ctypes.c_void_p),
                ("vertexArray", ctypes.c_void_p), ("chartCount", ctypes.c_uint32),
                ("indexCount", ctypes.c_uint32), ("vertexCount", ctypes.c_uint32)]


class Atlas(ctypes.Structure):
    _fields_ = [("image", ctypes.c_void_p), ("meshes", ctypes.POINTER(Mesh)),
                ("utilization", ctypes.POINTER(ctypes.c_float)), ("width", ctypes.c_uint32),
                ("height", ctypes.c_uint32), ("atlasCount", ctypes.c_uint32), ("chartCount", ctypes.c_uint32),
                ("meshCount", ctypes.c_uint32), ("texelsPerUnit", ctypes.c_float)]


# xatlas.h's defaults, which the binding's ChartOptions()/PackOptions() also hold.
CHART_DEFAULTS = {"maxChartArea": 0.0, "maxBoundaryLength": 0.0, "normalDeviationWeight": 2.0,
                  "roundnessWeight": 0.01, "straightnessWeight": 6.0, "normalSeamWeight": 4.0,
                  "textureSeamWeight": 0.5, "maxCost": 2.0, "maxIterations": 1, "useInputMeshUvs": False,
                  "fixWinding": False}
PACK_DEFAULTS = {"maxChartSize": 0, "padding": 0, "texelsPerUnit": 0.0, "resolution": 0, "bilinear": True,
                 "blockAlign": False, "bruteForce": False, "createImage": False, "rotateChartsToAxis": True,
                 "rotateCharts": True}
VERTEX = np.dtype([("atlasIndex", "<i4"), ("chartIndex", "<i4"), ("uv", "<f4", (2,)), ("xref", "<u4")])
CHART_OPTIONS = {"maxChartArea": "max_chart_area", "maxBoundaryLength": "max_boundary_length",
                 "normalDeviationWeight": "normal_deviation_weight", "roundnessWeight": "roundness_weight",
                 "straightnessWeight": "straightness_weight", "normalSeamWeight": "normal_seam_weight",
                 "textureSeamWeight": "texture_seam_weight", "maxCost": "max_cost",
                 "maxIterations": "max_iterations", "useInputMeshUvs": "use_input_mesh_uvs",
                 "fixWinding": "fix_winding"}
PACK_OPTIONS = {"maxChartSize": "max_chart_size", "padding": "padding", "texelsPerUnit": "texels_per_unit",
                "resolution": "resolution", "bilinear": "bilinear", "blockAlign": "blockAlign",
                "bruteForce": "bruteForce", "createImage": "create_image",
                "rotateChartsToAxis": "rotate_charts_to_axis", "rotateCharts": "rotate_charts"}


def pack_options(xatlas, **values):
    options = xatlas.PackOptions()
    for name, value in values.items():
        setattr(options, name, value)
    return options


def native(struct, options, names):
    """Copy a binding options object into its C layout; the binding's defaults are xatlas.h's."""
    return struct(**{field: getattr(options, attribute) for field, attribute in names.items()})


class Clock:
    def __init__(self):
        self.wall, self.cpu = time.perf_counter(), self.cpu_now()

    @staticmethod
    def cpu_now():
        usage = resource.getrusage(resource.RUSAGE_SELF)
        return usage.ru_utime + usage.ru_stime

    def lap(self):
        """Wall and process CPU seconds since the last lap; CPU above wall means worker threads ran."""
        wall, cpu = time.perf_counter(), self.cpu_now()
        lap = {"seconds": wall - self.wall, "cpuSeconds": cpu - self.cpu}
        self.wall, self.cpu = wall, cpu
        return lap


class StagedXatlas:
    def __init__(self, library, method):
        """``library`` exports f700c779's xatlas.h functions: the wheel's extension module or an engines build."""
        self.method = method
        lib = ctypes.CDLL(str(library))
        atlas = ctypes.POINTER(Atlas)
        self.create = self.function(lib, "_ZN6xatlas6CreateEv", atlas, [])
        self.destroy = self.function(lib, "_ZN6xatlas7DestroyEPNS_5AtlasE", None, [atlas])
        self.add_mesh = self.function(lib, "_ZN6xatlas7AddMeshEPNS_5AtlasERKNS_8MeshDeclEj", ctypes.c_int32,
                                      [atlas, ctypes.POINTER(MeshDecl), ctypes.c_uint32])
        self.join = self.function(lib, "_ZN6xatlas11AddMeshJoinEPNS_5AtlasE", None, [atlas])
        self.compute = self.function(lib, "_ZN6xatlas13ComputeChartsEPNS_5AtlasENS_12ChartOptionsE", None,
                                     [atlas, ChartOptions])
        self.pack = self.function(lib, "_ZN6xatlas10PackChartsEPNS_5AtlasENS_11PackOptionsE", None,
                                  [atlas, PackOptions])
        self.error = self.function(lib, "_ZN6xatlas13StringForEnumENS_12AddMeshErrorE", ctypes.c_char_p,
                                   [ctypes.c_int32])

    @staticmethod
    def function(lib, name, restype, argtypes):
        function = getattr(lib, name)
        function.restype, function.argtypes = restype, argtypes
        return function

    def unwrap(self, vertices, faces, normals, chart, pack):
        positions = np.ascontiguousarray(vertices, dtype=np.float32)
        indices = np.ascontiguousarray(faces, dtype=np.uint32)
        normals = np.ascontiguousarray(normals, dtype=np.float32)
        # The binding's Atlas.add_mesh: positions, normals, UInt32 indices, every other field default.
        decl = MeshDecl(vertexPositionData=positions.ctypes.data, vertexNormalData=normals.ctypes.data,
                        indexData=indices.ctypes.data, vertexCount=len(positions), vertexPositionStride=12,
                        vertexNormalStride=12, indexCount=indices.size, indexFormat=1,
                        epsilon=np.finfo(np.float32).eps)
        clock, steps = Clock(), {}
        handle = self.create()
        try:
            error = self.add_mesh(handle, ctypes.byref(decl), 0)
            if error:
                raise RuntimeError("Adding mesh failed: " + self.error(error).decode())
            self.join(handle)
            steps["addMesh"] = clock.lap()
            self.compute(handle, chart)
            steps["charts"] = clock.lap()
            self.pack(handle, pack)
            steps["pack"] = clock.lap()
            mapping, atlas_faces, uv, report = output(handle.contents)
            steps["output"] = clock.lap()
        finally:
            self.destroy(handle)
        return mapping, atlas_faces, uv, {"method": self.method, "steps": steps, **report}


def output(atlas):
    """Atlas.get_mesh(0): xref mapping, triangles and uv / (width, height) in float32, plus chart sizes."""
    if atlas.meshCount != 1 or not atlas.width or not atlas.height:
        raise RuntimeError("xatlas가 UV 메시를 만들지 못했습니다.")
    mesh = atlas.meshes[0]
    raw = ctypes.string_at(mesh.vertexArray, mesh.vertexCount * VERTEX.itemsize)
    vertex = np.frombuffer(raw, VERTEX)
    atlas_faces = np.frombuffer(ctypes.string_at(mesh.indexArray, mesh.indexCount * 4), np.uint32).reshape(-1, 3)
    uv = vertex["uv"] / np.array([atlas.width, atlas.height], dtype=np.float32)
    chart_faces = np.array([mesh.chartArray[i].faceCount for i in range(mesh.chartCount)], dtype=np.int64)
    return vertex["xref"].copy(), atlas_faces.copy(), uv, {
        "charts": int(atlas.chartCount), "atlases": int(atlas.atlasCount),
        "width": int(atlas.width), "height": int(atlas.height),
        "utilization": float(atlas.utilization[0]), "texelsPerUnit": float(atlas.texelsPerUnit),
        "chartFaces": chart_statistics(chart_faces)}


def chart_statistics(chart_faces):
    if not len(chart_faces):
        return None
    return {"median": float(np.median(chart_faces)), "p90": float(np.percentile(chart_faces, 90)),
            "max": int(chart_faces.max()), "under10": int((chart_faces < 10).sum())}


def unwrap(vertices, faces, normals, texture_size, padding=4, bilinear=True, library=None):
    """The production atlas (binding defaults, resolution = texture size), timed per xatlas step when possible.

    ``library`` is an ``engines/xatlas`` build; ``uv.method`` names it after the file. Without it the wheel runs.
    """
    if library is not None:
        library = Path(library)
        staged = StagedXatlas(library, library.stem.removeprefix("lib"))
        chart = ChartOptions(**CHART_DEFAULTS)
        pack = PackOptions(**{**PACK_DEFAULTS, "resolution": texture_size, "padding": padding, "bilinear": bilinear})
        *result, report = staged.unwrap(vertices, faces, normals, chart, pack)
        build = library.with_name("build.json")
        report["build"] = json.loads(build.read_text("utf-8")) if build.exists() else None
        return *result, report
    import xatlas

    chart = xatlas.ChartOptions()
    pack = pack_options(xatlas, resolution=texture_size, padding=padding, bilinear=bilinear)
    try:
        if getattr(xatlas, "__version__", None) != STAGED_VERSION:
            raise RuntimeError(f"xatlas {getattr(xatlas, '__version__', None)}: 구조체 배치를 확인하지 않은 판")
        staged = StagedXatlas(xatlas.__file__, f"xatlas-{STAGED_VERSION}-staged")
    except (AttributeError, OSError, RuntimeError) as reason:
        staged, fallback = None, str(reason)
    if staged is not None:
        return staged.unwrap(vertices, faces, normals, native(ChartOptions, chart, CHART_OPTIONS),
                             native(PackOptions, pack, PACK_OPTIONS))
    clock = Clock()
    atlas = xatlas.Atlas()
    atlas.add_mesh(vertices, faces, normals=normals)
    atlas.generate(chart_options=chart, pack_options=pack)
    mapping, atlas_faces, uv = atlas[0]
    return mapping, atlas_faces, uv, {
        "method": f"xatlas-{getattr(xatlas, '__version__', None)}-generate", "stagedUnavailable": fallback,
        "steps": {"generate": clock.lap()}, "charts": int(atlas.chart_count), "atlases": int(atlas.atlas_count),
        "width": int(atlas.width), "height": int(atlas.height), "utilization": float(atlas.utilization),
        "texelsPerUnit": float(atlas.texels_per_unit), "chartFaces": None}
