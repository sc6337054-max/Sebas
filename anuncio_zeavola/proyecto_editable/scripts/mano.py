"""Mano humana (derecha) en pose de pinza relajada + antebrazo con manga de punto.

Ejes locales: muñeca en el origen, +X hacia los dedos, +Y hacia el pulgar, +Z dorso de la mano.
"""
import math

import bpy
import numpy as np
from skimage import measure

from gato import _sd, _smin, _ell, _cone


def _rot(v, axis, ang):
    v = np.asarray(v, float)
    a = np.asarray(axis, float); a = a / np.linalg.norm(a)
    c, s = math.cos(ang), math.sin(ang)
    return v * c + np.cross(a, v) * s + a * (a @ v) * (1 - c)


def _finger(base, direction, lengths, radii, curls, side_axis=(0, 1, 0)):
    """Devuelve una lista de primitivas (conos) para un dedo que se curva hacia -Z."""
    prims = []
    p = np.asarray(base, float)
    d = np.asarray(direction, float); d /= np.linalg.norm(d)
    ang = 0
    for L, (ra, rb), c in zip(lengths, radii, curls):
        ang += c
        dd = _rot(d, side_axis, ang)
        q = p + dd * L
        prims.append(_cone(p, q, ra, rb))
        p = q
    return prims, p


def hand_prims(pose="pinza"):
    P = []
    # palma
    P.append(_ell((0.045, 0.0, -0.004), (0.05, 0.042, 0.0145)))
    P.append(_ell((0.07, 0.0, -0.006), (0.025, 0.044, 0.014)))
    P.append(_ell((0.03, 0.022, -0.012), (0.03, 0.022, 0.016)))    # eminencia tenar
    # antebrazo / muñeca
    P.append(_cone((0.0, 0, -0.004), (-0.26, 0, -0.004), 0.026, 0.034))
    P.append(_ell((0.008, 0, -0.004), (0.02, 0.031, 0.016)))
    curl = {"pinza": (0.35, 0.45, 0.35), "agarre": (0.55, 0.75, 0.45), "plana": (0.12, 0.15, 0.1)}[pose]
    fingers = [  # y, longitudes, radio
        (0.027, (0.042, 0.026, 0.021), 0.0088),
        (0.009, (0.046, 0.029, 0.022), 0.0092),
        (-0.009, (0.043, 0.027, 0.021), 0.0087),
        (-0.026, (0.034, 0.021, 0.019), 0.0078),
    ]
    tips = []
    for i, (y, ls, r) in enumerate(fingers):
        extra = 0.0 if i == 0 else 0.12 * i
        cs = [curl[0] + extra * 0.5, curl[1] + extra, curl[2] + extra * 0.5]
        if pose == "pinza" and i == 0:
            cs = [0.75, 0.8, 0.45]
        prims, tip = _finger((0.088 - 0.006 * abs(i - 1.2), y, -0.004), (1, 0, 0), ls,
                             [(r, r * 0.92), (r * 0.9, r * 0.84), (r * 0.82, r * 0.7)], cs)
        P += prims
        tips.append(tip)
    # pulgar: sale hacia delante, adentro y abajo
    tdir = np.array({"pinza": (1.0, 0.1, -0.65), "agarre": (0.78, 0.36, -0.50), "plana": (0.8, 0.55, -0.2)}[pose])
    side = np.cross(tdir, (0, 0, 1))
    # ángulos negativos: el pulgar se cierra hacia la palma / el índice
    tc = {"pinza": (0.0, -0.1, -0.1), "agarre": (-0.05, -0.2, -0.2), "plana": (0.0, -0.05, -0.05)}[pose]
    prims, ttip = _finger((0.022, 0.03, -0.014), tdir, (0.04, 0.032, 0.026),
                          [(0.0125, 0.011), (0.0105, 0.0098), (0.0095, 0.0085)], tc, side_axis=side)
    P += prims
    return P, tips, ttip


def build_hand_mesh(pose="pinza", voxel=0.0011):
    prims, tips, ttip = hand_prims(pose)
    x = np.arange(-0.27, 0.2, voxel)
    y = np.arange(-0.065, 0.11, voxel)
    z = np.arange(-0.10, 0.05, voxel)
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    D = np.empty(X.shape, np.float32)
    for i in range(X.shape[0]):
        p = np.stack([X[i], Y[i], Z[i]], -1)
        d = None
        for pr in prims:
            s = _sd(pr, p)
            d = s if d is None else _smin(d, s, 0.006)
        D[i] = d
    verts, faces, _, _ = measure.marching_cubes(D, 0.0, spacing=(voxel, voxel, voxel))
    verts += np.array([x[0], y[0], z[0]])
    return verts, faces, tips, ttip


def mat_piel_humana():
    m = bpy.data.materials.get("Piel_humana")
    if m:
        return m
    m = bpy.data.materials.new("Piel_humana")
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    b = n.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (0.70, 0.42, 0.31, 1)
    b.inputs["Roughness"].default_value = 0.48
    b.inputs["Subsurface Weight"].default_value = 0.35
    b.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.18)
    b.inputs["Subsurface Scale"].default_value = 0.004
    nz = n.new("ShaderNodeTexNoise"); nz.inputs["Scale"].default_value = 2500; nz.inputs["Detail"].default_value = 3
    bump = n.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.08
    l.new(nz.outputs["Fac"], bump.inputs["Height"]); l.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def mat_manga():
    m = bpy.data.materials.get("Manga_punto")
    if m:
        return m
    m = bpy.data.materials.new("Manga_punto")
    m.use_nodes = True
    n, l = m.node_tree.nodes, m.node_tree.links
    b = n.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (0.55, 0.50, 0.43, 1)
    b.inputs["Roughness"].default_value = 0.95
    b.inputs["Sheen Weight"].default_value = 1.0
    tc = n.new("ShaderNodeTexCoord")
    wave = n.new("ShaderNodeTexWave"); wave.wave_type = 'BANDS'; wave.bands_direction = 'Y'
    wave.inputs["Scale"].default_value = 30.0
    l.new(tc.outputs["Object"], wave.inputs["Vector"])
    bump = n.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = 0.5
    l.new(wave.outputs["Fac"], bump.inputs["Height"]); l.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def build_hand(name="Mano", pose="pinza", left=False):
    verts, faces, tips, ttip = build_hand_mesh(pose)
    me = bpy.data.meshes.new(name + "_malla")
    me.from_pydata(verts.tolist(), [], faces.tolist())
    me.update()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.data.materials.append(mat_piel_humana())
    dec = ob.modifiers.new("dec", 'DECIMATE'); dec.ratio = 0.35
    # manga de jersey
    bpy.ops.mesh.primitive_cylinder_add(radius=0.047, depth=0.24, vertices=48, location=(-0.17, 0, -0.004),
                                        rotation=(0, math.pi / 2, 0))
    sl = bpy.context.active_object
    sl.name = name + "_manga"
    sl.data.materials.append(mat_manga())
    bv = sl.modifiers.new("b", 'BEVEL'); bv.width = 0.01; bv.segments = 4
    sl.parent = ob
    for p in sl.data.polygons:
        p.use_smooth = True
    if left:
        ob.scale = (1, -1, 1)
    ob["punta_indice"] = list(tips[0])
    ob["punta_pulgar"] = list(ttip)
    return ob
